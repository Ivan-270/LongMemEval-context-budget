"""Write reproducible LongMemEval retrieval tables, confidence intervals, and plots."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import json
from pathlib import Path

import numpy as np

CORE = ("dense_t", "dense_s", "ours")
METRICS = ("rec_all", "rec_latest", "rec_any", "rec_frac")


def json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_run(path):
    config, index, selection = (
        json.loads((path / name).read_text(encoding="utf-8"))
        for name in ("config.json", "dataset.json", "selection.json")
    )
    rows = json_lines(path / "retrieval_rows.jsonl")
    expected = {(qid, method, budget) for qid in selection["qids"]
                for method in config["methods"] for budget in config["budgets"]}
    actual = {(row["qid"], row["method"], row["budget"]) for row in rows}
    if expected != actual or len(actual) != len(rows):
        raise ValueError("Results differ from the last completed selection.")
    return config, index["questions"], selection, rows


def bootstrap(values, repeats, seed):
    xs = np.asarray(values, dtype=float)
    if not len(xs):
        return dict(n=0, mean=None, low=None, high=None)
    rng = np.random.default_rng(seed)
    means = []
    for offset in range(0, repeats, 1000):
        indices = rng.integers(0, len(xs), size=(min(repeats-offset, 1000), len(xs)))
        means.append(xs[indices].mean(axis=1))
    low, high = np.percentile(np.concatenate(means), (2.5, 97.5))
    return dict(n=len(xs), mean=float(xs.mean()), low=float(low), high=float(high))


def strata(rows):
    yield "all", rows
    groups = defaultdict(list)
    for row in rows:
        groups[row["qtype"]].append(row)
    yield from sorted(groups.items())


def summaries(rows, stats):
    for qtype, members in strata(rows):
        groups = defaultdict(list)
        for row in members:
            groups[row["method"], row["budget"]].append(row)
        for (method, budget), group in sorted(groups.items()):
            for metric in METRICS:
                values = [r[metric] for r in group if r[metric] is not None]
                yield dict(type=qtype, method=method, budget=budget, metric=metric,
                           mean_tokens=float(np.mean([r["tokens"] for r in group])),
                           **stats(values))


def by_method(rows):
    groups = defaultdict(dict)
    for row in rows:
        if row["rec_all"] is not None:
            groups[row["method"], row["budget"]][row["qid"]] = row["rec_all"]
    return groups


def paired_table(rows, stats):
    for qtype, members in strata(rows):
        groups = by_method(members)
        for method, budget in sorted(groups):
            comparisons = [("ours", method)] if method != "ours" else []
            if method == "dense_t":
                comparisons.append(("dense_s", "dense_t"))
            for treatment, control in comparisons:
                left, right = groups[treatment, budget], groups[control, budget]
                diff = [left[qid] - right[qid] for qid in sorted(left.keys() & right.keys())]
                if diff:
                    yield dict(type=qtype, method=treatment, control=control, budget=budget,
                               wins=sum(d > 0 for d in diff), ties=diff.count(0),
                               losses=sum(d < 0 for d in diff), **stats(diff))


def paired_split(main, reference, stats):
    m_config, m_index, _, m_rows = main
    s_config, s_index, _, s_rows = reference
    fields = ("pipeline", "code_sha256", "embedding", "tokenizer_sha256", "context_budget", "versions", "batch_size")
    if any(m_config[field] != s_config[field] for field in fields):
        raise ValueError("Use the same pipeline, backend, precision, libraries, and tokenizer for S and M.")
    shared = {row["qid"] for row in m_rows} & {row["qid"] for row in s_rows}
    if not shared:
        raise ValueError("No question IDs match between M and S.")
    if any(m_index[q]["type"] != s_index[q]["type"]
           or m_index[q]["question_sha256"] != s_index[q]["question_sha256"] for q in shared):
        raise ValueError("Question text or type differs for a shared question ID.")
    same_gold = {q for q in shared if m_index[q]["gold_sha256"] == s_index[q]["gold_sha256"]}
    budgets = sorted(set(m_config["budgets"]) & set(s_config["budgets"]))
    result = []
    s_groups = by_method(s_rows)
    for qtype, rows in strata(m_rows):
        m_groups = by_method(rows)
        for method in ("dense_s", "ours"):
            for budget in budgets:
                values = [m_groups[method, budget], m_groups["dense_t", budget],
                          s_groups[method, budget], s_groups["dense_t", budget]]
                common = set.intersection(shared, *(set(group) for group in values))
                for cohort, qids in (("all_matched", common), ("identical_gold_text", common & same_gold)):
                    if qids:
                        m_gap = np.array([values[0][q] - values[1][q] for q in sorted(qids)])
                        s_gap = np.array([values[2][q] - values[3][q] for q in sorted(qids)])
                        result.append(dict(type=qtype, method=method, control="dense_t", budget=budget,
                                           cohort=cohort, gap_m=float(m_gap.mean()),
                                           gap_s=float(s_gap.mean()), **stats(m_gap-s_gap)))
    return result, len(shared), len(same_gold)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def performance(path):
    rows = json_lines(path / "timings.jsonl")
    dt = [r["seconds"] for r in rows]
    return {
        "questions": len(rows), "processing_seconds": sum(dt),
        "embedding_seconds": sum(r["model_seconds"] for r in rows),
        "median_seconds_per_question": float(np.median(dt)),
        "p95_seconds_per_question": float(np.percentile(dt, 95)),
        "unique_texts_per_history_sum": sum(r["unique_texts"] for r in rows),
        "new_embeddings": sum(r["new_texts"] for r in rows),
        "peak_python_rss_mib": max(r["peak_rss_mib"] for r in rows),
    }


def difference(row):
    return f"{100 * row['mean']:+.1f} [{100 * row['low']:+.1f}, {100 * row['high']:+.1f}]"


def plot(path, summary, metric, config, types):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"dense_t": ("#465675", "-", "o"), "dense_s": ("#28796e", "-", "s"),
              "ours": ("#bb4d2c", "--", "D")}
    methods = [m for m in CORE if m in config["methods"]] or config["methods"]
    fig, axes = plt.subplots(1, len(types), figsize=(4.6 * len(types), 4.1), squeeze=False,
                             sharey=True)
    for ax, qtype in zip(axes[0], types):
        for method in methods:
            rows = [r for r in summary if r["type"] == qtype and r["method"] == method
                    and r["metric"] == metric and r["n"]]
            if not rows:
                continue
            color, style, marker = styles.get(method, (None, "-", "o"))
            budgets = [r["budget"] for r in rows]
            line, = ax.plot(budgets, [r["mean"] for r in rows], color=color, ls=style,
                            marker=marker, markersize=4.5, label=method)
            ax.fill_between(budgets, [r["low"] for r in rows], [r["high"] for r in rows],
                            color=line.get_color(), alpha=0.13)
        ax.set_title(qtype)
        ax.set_xlabel("Context budget (tokens)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(config["budgets"], [str(b) for b in config["budgets"]])
        ax.set_ylim(0, 1.025)
        ax.grid(alpha=0.22)
    axes[0, 0].set_ylabel({"rec_all": "All annotated source turns covered",
                          "rec_latest": "Latest annotated source turn covered"}[metric])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncols=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(path, reference, repeats, seed):
    main = load_run(path)
    config, index, selection, rows = main
    stats = lambda values: bootstrap(values, repeats, seed)
    summary = list(summaries(rows, stats))
    paired = list(paired_table(rows, stats))
    perf = performance(path)
    (path / "performance.json").write_text(json.dumps(perf, indent=2) + "\n")
    write_csv(path / "recall_by_budget.csv", summary,
              ("type", "method", "budget", "metric", "n", "mean", "low", "high", "mean_tokens"))
    pair_keys = ("type", "method", "control", "budget", "n", "mean", "low", "high")
    write_csv(path / "paired_rec_all.csv", paired, (*pair_keys, "wins", "ties", "losses"))

    qids = selection["qids"]
    types = Counter(index[q]["type"] for q in qids)
    counts = ", ".join(f"{label}={n}" for label, n in sorted(types.items()))
    scope = "выборочный" if selection["sample_per_type"] else "все вопросы выбранных типов"
    model = config["embedding"]
    model_info = (f"{model['model']}, {model['device']}, {model['precision']}" if model
                  else "использованы лексические методы")
    text = [
        f"# LongMemEval {config['split'].upper()}", "",
        f"Прогон: {scope}. Вопросов: **{len(qids)}** ({counts}). "
        f"Медиана числа сессий: {np.median([index[q]['sessions'] for q in qids]):.0f}.",
        f"Эмбеддер: {model_info}. Бутстреп: {repeats:,} повторов, seed {seed}.",
        f"Суммарное время обработки вопросов: {perf['processing_seconds']:.1f} с. "
        f"Из них вычисление эмбеддингов: {perf['embedding_seconds']:.1f} с. "
        f"Медиана: {perf['median_seconds_per_question']:.2f} с на вопрос.",
        "", "Разницы приведены в процентных пунктах с точечными парными 95%-ными интервалами.",
    ]
    primary = next((r for r in paired if r["type"] == "multi-session" and r["method"] == "dense_s"
                    and r["control"] == "dense_t" and r["budget"] == 4096), None)
    if primary:
        text += ["", f"**Основное сравнение при 4096 токенах, multi-session**. "
                 f"dense_s − dense_t = {difference(primary)} п. п. (n={primary['n']})."]
    text += ["", "| Тип | Метод | Бюджет | Δ rec_all к dense_t, п. п. [95% ДИ] | n | +/=/− |",
             "|---|---|---:|---:|---:|---:|"]
    for row in paired:
        if row["control"] == "dense_t":
            text.append(f"| {row['type']} | {row['method']} | {row['budget']} | {difference(row)} | "
                        f"{row['n']} | {row['wins']}/{row['ties']}/{row['losses']} |")
    if reference:
        split, shared, same_gold = paired_split(main, load_run(reference), stats)
        write_csv(path / "paired_m_minus_s.csv", split, (*pair_keys, "cohort", "gap_m", "gap_s"))
        text += ["", "## Изменение преимущества от S к M", "",
                 f"Совпало вопросов {shared}, в том числе {same_gold} с одинаковым текстом свидетельств.",
                 "", "| Тип | Метод | Бюджет | Пары | ΔM − ΔS, п. п. [95% ДИ] | n |",
                 "|---|---|---:|---|---:|---:|"]
        for row in split:
            text.append(f"| {row['type']} | {row['method']} | {row['budget']} | {row['cohort']} | "
                        f"{difference(row)} | {row['n']} |")
    for metric in ("rec_all", "rec_latest"):
        plot(path / f"fig_{metric}_vs_budget.png", summary, metric, config, sorted(types))
    (path / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Saved tables, plots and performance stats for {len(qids)} questions in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--compare-s", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    main = args.run.resolve()
    reference = args.compare_s.resolve() if args.compare_s else None
    paths = sorted({main, reference}) if reference else [main]
    with ExitStack() as stack:
        for path in paths:
            file = stack.enter_context((path / ".lock").open("a"))
            fcntl.flock(file, fcntl.LOCK_EX if path == main else fcntl.LOCK_SH)
        report(main, reference, args.bootstrap, args.seed)
