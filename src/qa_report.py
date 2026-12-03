"""Produce blinded review sheets, paired QA estimates, and an auditable report."""
import argparse
import csv
import fcntl
import io
from pathlib import Path
import random

import numpy as np

from qa_protocol import ARMS, active_inputs, atomic_write, read_json, read_lines, write_json

TRIAL = ("sent_2048", "turn_4096")
LABELS = {"yes", "no", "unsure"}
REVIEW_FIELDS = ("blind_id", "question", "reference_answer", "answer", "human_label", "note")


def keyed_rows(path):
    rows = read_lines(path)
    keyed = {row["id"]: row for row in rows}
    if len(rows) != len(keyed):
        raise RuntimeError(f"Duplicate results in {path}")
    return keyed


def write_table(path, rows, fields, delimiter=","):
    destination = io.StringIO(newline="")
    writer = csv.DictWriter(destination, fieldnames=fields, delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, destination.getvalue())


def review_targets(questions, predictions, judgment, seed):
    mandatory = set()
    same = []
    for qid, arms in questions.items():
        ids = [arms[arm]["id"] for arm in ARMS]
        labels = [judgment[arms[arm]["id"]]["verdict"] for arm in TRIAL]
        needs_review = (len(set(labels)) > 1
                        or any(judgment[key]["verdict"] == "unsure"
                               or predictions[key]["finish_reason"] == "length"
                               or not predictions[key]["text"] for key in ids))
        if needs_review:
            mandatory.update(ids)
        else:
            same.append(qid)
    sampled = random.Random(seed).sample(sorted(same), min(20, len(same)))
    for qid in sampled:
        mandatory.update(row["id"] for row in questions[qid].values())
    return mandatory


def plain_cell(value):
    value = " ".join(str(value).split())
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def read_reviews(path, valid_ids):
    grades = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != list(REVIEW_FIELDS):
            raise ValueError(f"Keep the TSV columns in {path} unchanged.")
        for row in reader:
            key = row["blind_id"]
            if key not in valid_ids or key in grades or not set(REVIEW_FIELDS) == row.keys():
                raise ValueError(f"Unexpected, duplicate, or malformed review row {key} in {path}.")
            grade = (row["human_label"] or "").strip().lower()
            if grade and grade not in LABELS:
                raise ValueError(f"Use yes, no or unsure for {key} in {path}.")
            grades[key] = grade
    if set(grades) != valid_ids:
        raise ValueError(f"Missing rows in {path}. Keep all rows even if their grades are blank.")
    return {key: value for key, value in grades.items() if value}


def review_files(out, seed, inputs, predictions, mandatory):
    queue = [
        {"blind_id": row["id"], "question": plain_cell(row["question"]),
         "reference_answer": plain_cell(row["gold"]), "answer": plain_cell(predictions[row["id"]]["text"]),
         "human_label": "", "note": ""}
        for row in inputs
    ]
    random.Random(seed+1).shuffle(queue)
    reviews = {}
    primary = {row["id"] for row in inputs if row["arm"] in TRIAL}
    for name, target in [("review_queue.tsv", mandatory), ("review_primary.tsv", primary),
                         ("review_all.tsv", set(predictions))]:
        path = out / name
        if not path.exists():
            write_table(path, [row for row in queue if row["blind_id"] in target], REVIEW_FIELDS,
                        delimiter="\t")
        for key, value in read_reviews(path, target).items():
            if key in reviews and reviews[key] != value:
                raise ValueError(f"Conflicting manual labels for {key} across review files.")
            reviews[key] = value
    return reviews


def estimate(qids, questions, labels, repetitions, seed):
    pairs = []
    for qid in qids:
        a, b = [labels[questions[qid][arm]["id"]] for arm in TRIAL]
        if "unsure" not in (a, b):
            pairs.append(int(a == "yes") - int(b == "yes"))
    if not pairs:
        return {"n": 0}
    diff = np.array(pairs)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repetitions, 1000):
        ix = rng.integers(0, len(diff), size=(min(1000, repetitions-start), len(diff)))
        means.append(diff[ix].mean(axis=1))
    low, high = np.percentile(np.concatenate(means), [2.5, 97.5])
    return {"n": len(diff), "difference_pp": 100*float(diff.mean()),
            "low_pp": 100*float(low), "high_pp": 100*float(high),
            "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum())}


def format_accuracy(score):
    count = f"{score['correct']} / {score['graded']}"
    return count if score["accuracy"] is None else f"{count} ({score['accuracy']:.1%})"


def report(out):
    config = read_json(out / "protocol.json")
    smoke = config["mode"] == "smoke"
    manifest, inputs = active_inputs(smoke)
    if config["context_sha256"] != manifest["contexts_sha256"]:
        raise RuntimeError("Run and frozen materials disagree.")
    predictions = keyed_rows(out / "reader.jsonl")
    judgment = keyed_rows(out / "judge.jsonl")
    if {row["id"] for row in inputs} != predictions.keys() or predictions.keys() != judgment.keys():
        raise ValueError("Reader and judge must cover every scheduled item.")
    questions = {}
    for row in inputs:
        questions.setdefault(row["qid"], {})[row["arm"]] = row
    seed = config["seed"]
    must_review = review_targets(questions, predictions, judgment, seed)
    manual = review_files(out, seed, inputs, predictions, must_review)
    auto = {key: row["verdict"] for key, row in judgment.items()}
    final = {**auto, **manual}
    validated = {key for key, label in manual.items() if label != "unsure"}
    qids = sorted(questions)
    n = len(questions)
    primary_ids = {row["id"] for row in inputs if row["arm"] in TRIAL}
    complete = all(final[key] != "unsure" for key in primary_ids)
    reviewed_all_primary = primary_ids <= validated
    queue_done = (must_review & primary_ids) <= validated
    margin = config["noninferiority_margin_pp"]
    paired = {
        name: estimate(qids, questions, labels, config["bootstrap_draws"], seed)
        for name, labels in (("automatic", auto), ("combined", final))
    }
    verified_decoded = {key: value if key in validated else "unsure" for key, value in final.items()}
    paired["human_only"] = estimate(qids, questions, verified_decoded, config["bootstrap_draws"], seed)
    by_arm = {}
    result_rows = []
    for arm in ARMS:
        sel = [row for row in inputs if row["arm"] == arm]
        summaries = []
        for name, grades in (("automatic", auto), ("combined", final), ("human", verified_decoded)):
            right = sum(grades[row["id"]] == "yes" for row in sel)
            known = sum(grades[row["id"]] != "unsure" for row in sel)
            summaries.append((name, right, known))
        coverage = {}
        for retrieved in (0, 1):
            group = [row for row in sel if row["rec_all"] == retrieved]
            if group:
                coverage[str(retrieved)] = {
                    label: sum(final[row["id"]] == label for row in group) for label in sorted(LABELS)
                }
        by_arm[arm] = {
            "questions": len(sel), "combined_by_rec_all": coverage,
            "scores": {name: {"correct": right, "graded": known,
                              "accuracy": right/known if known else None}
                       for name, right, known in summaries},
            "mean_context_tokens": float(np.mean([row["context_tokens"] for row in sel])),
            "mean_prompt_tokens": float(np.mean([predictions[row["id"]]["prompt_tokens"] for row in sel])),
            "reader_seconds": sum(predictions[row["id"]]["elapsed_s"] for row in sel),
            "truncated_answers": sum(predictions[row["id"]]["finish_reason"] == "length" for row in sel),
        }
        for row in sel:
            key = row["id"]
            result_rows.append({
                "qid": row["qid"], "arm": arm, "blind_id": key, "budget": row["budget"],
                "context_tokens": row["context_tokens"], "rec_all": row["rec_all"],
                "reader_prompt_tokens": predictions[key]["prompt_tokens"],
                "finish_reason": predictions[key]["finish_reason"], "automatic": auto[key],
                "human": manual.get(key, ""), "combined": final[key], "in_review_queue": key in must_review,
            })
    eligible = not smoke and complete and queue_done
    criterion = bool(eligible and paired["combined"]["low_pp"] > -margin)
    result = {
        "mode": config["mode"], "questions": n, "by_arm": by_arm, "paired": paired,
        "primary_margin_pp": margin, "criterion_met": criterion,
        "eligible_for_decision": eligible, "primary_human_complete": reviewed_all_primary,
        "mandatory_review": len(must_review), "mandatory_review_completed": len(must_review & validated),
        "mandatory_primary_review": len(must_review & primary_ids),
        "mandatory_primary_review_completed": len(must_review & primary_ids & validated),
        "manual_labels": len(validated), "manual_disagreements_with_automatic":
        sum(auto[key] != manual[key] for key in validated if auto[key] != "unsure"),
        "uncertain_automatic": sum(label == "unsure" for label in auto.values()),
        "reader_seconds": sum(row["elapsed_s"] for row in predictions.values()),
        "judge_seconds": sum(row["elapsed_s"] for row in judgment.values()),
        "reader_peak_mlx_gb": max(row["peak_mlx_gb"] for row in predictions.values()),
        "judge_peak_mlx_gb": max(row["peak_mlx_gb"] for row in judgment.values()),
    }
    write_table(out / "scores.csv", result_rows, list(result_rows[0].keys()))
    write_json(out / "metrics.json", result)
    scope = "технический прогон" if smoke else "полная выборка"
    text = [f"# Ответы на LongMemEval-M ({scope})", "",
            f"{n} вопросов multi-session. Читатель Qwen3-8B и судья Gemma 3 4B.",
            f"На ручной проверке заполнено {result['mandatory_review_completed']} из "
            f"{result['mandatory_review']} обязательных строк. Всего ручных меток {len(validated)}.",
            f"Неопределённых автоматических оценок {result['uncertain_automatic']}.",
            "", "| Условие | Автосудья, верно / оценено | С ручными поправками, верно / оценено | "
            "Средний контекст, токены | Средний промпт, токены |",
            "|---|---:|---:|---:|---:|"]
    for arm, row in by_arm.items():
        a, b = [row["scores"][label] for label in ("automatic", "combined")]
        text.append(f"| {arm} | {format_accuracy(a)} | {format_accuracy(b)} | "
                    f"{row['mean_context_tokens']:.0f} | {row['mean_prompt_tokens']:.0f} |")
    text += ["", "Парная разница точности (предложения 2048 минус реплики 4096). "
             "Интервал получен бутстрепом по вопросам. Строки без определённой метки в паре "
             "учтены отдельно в числе вопросов.", "", "| Оценки | Пар | Разница и 95% ДИ, п. п. | "
             "Выигрыши / ничьи / проигрыши |", "|---|---:|---:|---:|"]
    for label, row in paired.items():
        if row["n"]:
            text.append(f"| {label} | {row['n']} | {row['difference_pp']:+.1f} "
                        f"[{row['low_pp']:+.1f}, {row['high_pp']:+.1f}] | "
                        f"{row['wins']} / {row['ties']} / {row['losses']} |")
    text += ["", f"Допустимое снижение точности задано заранее и составляет {margin:g} п. п. "
             "Критерий выполнен, если нижняя граница интервала выше отрицательной границы допуска."]
    if smoke:
        text.append("Технический прогон предназначен для проверки пайплайна и времени.")
    elif not eligible:
        text.append("Оценка предварительная. Для вывода нужны все определённые парные метки и "
                    "завершённая ручная проверка основной пары.")
    elif criterion:
        text.append("В пределах заданного допуска парные результаты поддерживают сохранение точности.")
    else:
        text.append("Интервал не позволяет подтвердить сохранение точности в пределах заданного допуска.")
    if not reviewed_all_primary:
        text.append("Строка combined объединяет оценки автосудьи и ручные поправки. "
                    "Строка human_only описывает проверенную подвыборку до полной ручной оценки.")
    text += ["", f"Время генерации ответов {result['reader_seconds']/60:.1f} мин. "
             f"Время судьи {result['judge_seconds']/60:.1f} мин. "
             f"Пик MLX у читателя {result['reader_peak_mlx_gb']:.2f} ГБ."]
    atomic_write(out / "summary.md", "\n".join(text)+"\n")
    print(f"Saved {n} paired questions and {len(must_review)} blind review rows in {out}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report(args.out)
