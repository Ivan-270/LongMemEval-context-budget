"""Turn- and sentence-level retrieval methods for the LongMemEval experiments."""
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np

RET_METHODS = ["recent", "bm25_t", "dense_t", "dense_t_hard", "dense_s",
               "ours", "ours_noT", "ours_noV", "ours_turn", "ours_hard"]
SOFT_TIME_BONUS = 0.10      # прибавка к косинусной близости, если дата в диапазоне
VERSION_TOP_M = 10          # для скольких лучших единиц ищем «другие версии»
VERSION_SIM = 0.85          # порог косинусной близости между единицами
VERSION_FLOOR_RANK = 100    # сосед должен быть не менее релевантен вопросу, чем единица на этой позиции
MIN_SENT_CHARS = 25         # короткие куски приклеиваются к предыдущему предложению
QUERY_PREFIX_BGE = "Represent this sentence for searching relevant passages: "

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMW = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "couple of": 2, "a couple of": 2, "few": 3, "a few": 3}
NUM_RE = r"(\d+|a couple of|couple of|a few|few|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
UNIT_SLACK = {"day": 1, "week": 3, "month": 10, "year": 45}


def parse_date(s):
    s = re.sub(r"\s*\([A-Za-z]+\)", "", s).strip()
    for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError("bad date: " + s)


def _num(tok):
    tok = tok.strip()
    return int(tok) if tok.isdigit() else NUMW.get(tok, 1)


def month_range(year, month):
    start = date(year, month, 1)
    end = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return start, end


def extract_time_range(question, qdate):
    """Диапазон дат [start, end], о котором спрашивает вопрос, или None, если явной отсылки нет.
    Намеренно консервативно: без отсылки диапазон не выдумывается (ошибка слабой LLM из статьи)."""
    q = question.lower()
    spans = []
    for m in re.finditer(NUM_RE + r" (day|week|month|year)s? ago", q):
        n, unit = _num(m.group(1)), m.group(2)
        c = qdate - timedelta(days=n * UNIT_DAYS[unit])
        spans.append((c - timedelta(days=UNIT_SLACK[unit]), c + timedelta(days=UNIT_SLACK[unit])))
    for m in re.finditer(r"(?:past|last|previous) " + NUM_RE + r" (day|week|month|year)s", q):
        n, unit = _num(m.group(1)), m.group(2)
        spans.append((qdate - timedelta(days=n * UNIT_DAYS[unit] + UNIT_SLACK[unit]), qdate))
    if "yesterday" in q:
        spans.append((qdate - timedelta(days=1), qdate - timedelta(days=1)))
    if re.search(r"\b(last|past|previous) weekend\b", q) or "this weekend" in q:
        spans.append((qdate - timedelta(days=9), qdate))
    if re.search(r"\b(last|past|previous) week\b", q):
        spans.append((qdate - timedelta(days=14), qdate))
    if re.search(r"\bthis week\b", q):
        spans.append((qdate - timedelta(days=7), qdate))
    if re.search(r"\blast month\b|\bprevious month\b", q):
        y, mth = (qdate.year, qdate.month - 1) if qdate.month > 1 else (qdate.year - 1, 12)
        s, e = month_range(y, mth)
        spans.append((s - timedelta(days=3), e + timedelta(days=3)))
    if re.search(r"\bpast month\b", q):
        spans.append((qdate - timedelta(days=31), qdate))
    if re.search(r"\bthis month\b", q):
        spans.append((date(qdate.year, qdate.month, 1), qdate))
    for m in re.finditer(r"\blast (" + "|".join(WEEKDAYS) + r")\b", q):
        wd = WEEKDAYS.index(m.group(1))
        back = (qdate.weekday() - wd) % 7 or 7
        c = qdate - timedelta(days=back)
        spans.append((c - timedelta(days=1), c + timedelta(days=1)))
    for i, mn in enumerate(MONTHS, start=1):
        pat = r"\b(in|during|of|since) " + mn + r"\b" if mn == "may" else r"\b" + mn + r"\b"
        if re.search(pat, q) or (mn != "may" and re.search(r"\b" + mn + r" and\b", q)):
            year = qdate.year if i <= qdate.month else qdate.year - 1
            spans.append(month_range(year, i))
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


STOP = set("""a an the and or but if of to in on at for with from by about as is are was were be been being
i me my mine we our you your it its this that these those do did does have has had can could will would
should what which who whom when where how many much so than then there here not no yes just very
""".split())


def bm25_scores(query, docs, k1=1.5, b=0.75):
    tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
    dt = [tok(d) for d in docs]
    qt = tok(query)
    N = len(dt)
    avgdl = max(1e-9, sum(len(d) for d in dt) / max(1, N))
    df = defaultdict(int)
    for d in dt:
        for w in set(d):
            df[w] += 1
    scores = np.zeros(N, dtype=np.float32)
    for i, d in enumerate(dt):
        if not d:
            continue
        tf = defaultdict(int)
        for w in d:
            tf[w] += 1
        s = 0.0
        for w in qt:
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avgdl))
        scores[i] = s
    return scores


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and len(p) < MIN_SENT_CHARS:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out or [text.strip()]


def build_units(entry):
    """Возвращает (turn_units, sent_units, evidence_keys). Ключ реплики = (session_pos, turn_idx)."""
    turns, sents, ev = [], [], []
    for spos, (sid, dstr, sess) in enumerate(zip(entry["haystack_session_ids"], entry["haystack_dates"],
                                                 entry["haystack_sessions"])):
        d = parse_date(dstr)
        for ti, t in enumerate(sess):
            if t.get("role") != "user" or not t.get("content", "").strip():
                continue
            key = (spos, ti)
            if t.get("has_answer") is True:
                ev.append((key, d))
            base = dict(key=key, date=d, dstr=dstr)
            turns.append(dict(base, text=t["content"].strip(), sent=0))
            for si, s in enumerate(split_sentences(t["content"])):
                sents.append(dict(base, text=s, sent=si))
    return turns, sents, ev


def render_line(u):
    return "[{}] user: {}".format(u["dstr"], u["text"])


def in_range_mask(units, rng):
    if rng is None:
        return np.zeros(len(units), dtype=bool)
    s, e = rng
    return np.array([s <= u["date"] <= e for u in units], dtype=bool)


def rank_units(units, scores, emb=None, time_mode="none", rng=None, version=False):
    scores = scores.astype(np.float32).copy()
    mask = in_range_mask(units, rng)
    candidates = np.arange(len(units))
    if time_mode == "soft" and mask.any():
        scores = scores + SOFT_TIME_BONUS * mask
    if time_mode == "hard" and mask.any():
        candidates = np.where(mask)[0]
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    if not version or emb is None or len(order) == 0:
        return order.tolist()
    floor = scores[order[min(len(order) - 1, VERSION_FLOOR_RANK - 1)]]
    top = order[:VERSION_TOP_M]
    sims = emb[top] @ emb[candidates].T
    placed, final = set(), []
    for row, u in enumerate(top):
        if u not in placed:
            final.append(int(u)); placed.add(int(u))
        for pos in np.argsort(-sims[row]):
            if sims[row][pos] < VERSION_SIM:
                break
            v = int(candidates[pos])
            if v in placed or units[v]["key"][0] == units[u]["key"][0]:
                continue
            if scores[v] >= floor and len(units[v]["text"].split()) >= 6:
                final.append(v); placed.add(v)
    for u in order[VERSION_TOP_M:]:
        if int(u) not in placed:
            final.append(int(u)); placed.add(int(u))
    return final


def pack(order, units, costs, budget):
    used, chosen = 0, []
    min_cost = min(costs) if costs else 1
    for i in order:
        c = costs[i]
        if used + c <= budget:
            chosen.append(i); used += c
            if budget - used < min_cost:
                break
    chosen.sort(key=lambda i: (units[i]["date"], units[i]["key"], units[i]["sent"]))
    return chosen, used


def render_context(chosen, units):
    return "\n".join(render_line(units[i]) for i in chosen)


def retrieval_metrics(chosen, units, ev):
    hit_keys = {units[i]["key"] for i in chosen}
    ev_keys = [k for k, _ in ev]
    if not ev_keys:
        return None
    latest_d = max(d for _, d in ev)
    latest = [k for k, d in ev if d == latest_d]
    return dict(rec_any=float(any(k in hit_keys for k in ev_keys)),
                rec_all=float(all(k in hit_keys for k in ev_keys)),
                rec_frac=float(np.mean([k in hit_keys for k in ev_keys])),
                rec_latest=float(any(k in hit_keys for k in latest)))


def method_spec(m):
    return {
        "recent": ("turn", "recent", "none", False),
        "bm25_t": ("turn", "bm25", "none", False),
        "dense_t": ("turn", "dense", "none", False),
        "dense_t_hard": ("turn", "dense", "hard", False),
        "dense_s": ("sent", "dense", "none", False),
        "ours": ("sent", "dense", "soft", True),
        "ours_noT": ("sent", "dense", "none", True),
        "ours_noV": ("sent", "dense", "soft", False),
        "ours_turn": ("turn", "dense", "soft", True),
        "ours_hard": ("sent", "dense", "hard", True),
    }[m]
