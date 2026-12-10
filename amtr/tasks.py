"""Evaluation tasks for the unified harness (scripts/eval_suite.py).

Every example is a single token sequence with a prefill boundary P (`prefill_end`):
  * positions < P are the prompt, computed with exact attention (a real prefill); KV compression happens at P;
  * positions ≥ P are answers / continuation tokens, which see the method's compressed past.
Scoring is teacher-forced (base models): an answer span counts as correct only if every token is the argmax.

RULER-style synthetic tasks (Hsieh et al. 2024, 2404.06654), re-generated here with WikiText / PG-19 filler:
  niah_single, niah_multikey, niah_multivalue, vartrack, cwe (common-word extraction);
plus pg19 continuation perplexity and a multi-turn shared-context task (SCBench-like, 2412.10319).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from .data import KEYS, _WORDS, _filler_ids, long_docs


@dataclass
class Example:
    task: str
    input_ids: torch.Tensor  # (N,)
    prefill_end: int  # P: first position after the prompt
    spans: list[tuple[int, int]] = field(default_factory=list)  # scored answer spans (start, length), all ≥ P
    meta: dict = field(default_factory=dict)


def _ids(tok, text: str) -> list[int]:
    """Token ids of a text PIECE, without special tokens (Llama's tokenizer would otherwise put a BOS before every piece;
    Qwen adds none, so its ids are unchanged)."""
    return tok(text, add_special_tokens=False).input_ids


def _bos(tok) -> list[int]:
    """One BOS at the start of each example, for tokenizers that add it by default (Llama); [] for Qwen."""
    b = tok.bos_token_id
    return [b] if b is not None and tok("a").input_ids[:1] == [b] else []


def _haystack(tok, n_tokens: int, rng: random.Random, inserts: list[list[int]], depths: list[float],
              split: str) -> tuple[list[int], list[int]]:
    """Filler of exactly n_tokens + inserted snippets at the given relative depths; returns ids, insert starts."""
    filler = _filler_ids(tok, split, n_tokens - sum(len(x) for x in inserts), rng)
    order = sorted(range(len(inserts)), key=lambda i: depths[i])
    ids, starts, prev = [], [], 0
    for i in order:
        pos = int(depths[i] * len(filler))
        ids += filler[prev:pos]
        starts.append(len(ids))
        ids += inserts[i]
        prev = pos
    ids += filler[prev:]
    return ids, starts


def _value_piece(tok, v: str) -> tuple[list[int], list[int]]:
    """(unscored prefix, scored tokens) for an answer value. Qwen tokenizes " 4031959" as [" ", digits...]; the bare
    space is teacher-forced context so base-model formatting preferences (e.g. " **" markdown bold) can't decide EM."""
    piece = _ids(tok, f" {v}")
    if len(piece) > 1 and tok.decode(piece[:1]).strip() == "":
        return piece[:1], piece[1:]
    return [], piece


def _finish(task, tok, ctx: list[int], question: str, values: list[str], length: int, meta: dict,
            joiner: str = ",", final: str = ".") -> Example:
    """ctx + question (which must PRIME the answer, e.g. "... Answer: The special magic number for X is") form the
    prompt. The answer is appended teacher-forced as `v1<joiner> v2<joiner> ... vn<final>`; only the value pieces
    (" v_i", with their leading space) are scored, so formatting/punctuation never decides exact match."""
    ids = _bos(tok) + ctx + _ids(tok, question)
    P = len(ids)
    spans = []
    for i, v in enumerate(values):
        if i > 0 and joiner:
            ids = ids + _ids(tok, joiner)
        pre, piece = _value_piece(tok, v)
        ids = ids + pre
        spans.append((len(ids), len(piece)))
        ids = ids + piece
    if final:
        ids = ids + _ids(tok, final)
    return Example(task, torch.tensor(ids), P, spans, {**meta, "length": len(ids), "target_length": length})


def niah(tok, length: int, seed: int, n_keys: int = 1, n_values: int = 1, split: str = "train") -> Example:
    """single (n_keys=1), multi-key (n_keys>1, ask one) and multi-value (n_values>1, ask all values of one key)."""
    rng = random.Random(seed)
    keys = rng.sample(KEYS, n_keys)
    target = keys[0]
    needles = []  # (key, value, depth)
    for i, k in enumerate(keys):
        for _ in range(n_values if i == 0 else 1):
            needles.append((k, str(rng.randint(1_000_000, 9_999_999)), rng.uniform(0.05, 0.95)))
    inserts = [_ids(tok, f" One of the special magic numbers for {k} is: {v}. ") for k, v, _ in needles]
    ctx, _ = _haystack(tok, length - 60 - 9 * n_values, rng, inserts, [d for *_, d in needles], split)
    ordered = [v for k, v, d in sorted(needles, key=lambda x: x[2]) if k == target]  # order of appearance
    task = "niah_single" if (n_keys == 1 and n_values == 1) else ("niah_multivalue" if n_values > 1 else "niah_multikey")
    if n_values == 1:
        q = (f"\nQuestion: What is the special magic number for {target} mentioned in the text above?\n"
             f"Answer: The special magic number for {target} mentioned in the text is")
    else:
        q = (f"\nQuestion: What are all the special magic numbers for {target} mentioned in the text above?\n"
             f"Answer: The special magic numbers for {target} mentioned in the text are")
    return _finish(task, tok, ctx, q, ordered, length, {"key": target, "values": ordered})


def vartrack(tok, length: int, seed: int, n_hops: int = 4, split: str = "train") -> Example:
    rng = random.Random(seed)
    names = ["".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) for _ in range(n_hops)]
    value = rng.randint(10000, 99999)
    inserts = [_ids(tok, f" VAR {names[0]} = {value}. ")] + [_ids(tok, f" VAR {names[i]} = {names[i - 1]}. ") for i in range(1, n_hops)]
    depths = sorted(rng.uniform(0.05, 0.9) for _ in range(n_hops))
    ctx, _ = _haystack(tok, length - 60 - 4 * n_hops, rng, inserts, depths, split)
    q = (f"\nQuestion: Find all variables that are assigned the value {value}, in order of assignment.\n"
         f"Answer: The variables assigned the value {value}, in order, are")
    return _finish("vartrack", tok, ctx, q, names, length, {"value": value, "chain": names})


def cwe(tok, length: int, seed: int, n_common: int = 3) -> Example:
    """Common-word extraction: a numbered list where n_common words have clearly different, high frequencies."""
    rng = random.Random(seed)
    common = rng.sample(_WORDS, n_common)
    rare = [w for w in _WORDS if w not in common]
    weights = [0.12, 0.08, 0.05][:n_common]  # distinct frequencies -> answer order is well defined
    ids, i = _ids(tok, "Below is a numbered list of words.\n"), 1
    q = (f"\nQuestion: What are the {n_common} most common words in the list above, from most to least frequent?\n"
         f"Answer: The {n_common} most common words, from most to least frequent, are")
    while len(ids) < length - 60:
        r = rng.random()
        acc, w = 0.0, None
        for c, p in zip(common, weights):
            acc += p
            if r < acc:
                w = c
                break
        ids += _ids(tok, f"{i}. {w or rng.choice(rare)}\n")
        i += 1
    return _finish("cwe", tok, ids, q, common, length, {"common": common})


def pg19_continuation(tok, length: int, idx: int, cont: int = 1024, split: str = "test") -> Example:
    """PG-19 book: prompt = first length−cont tokens; score the next cont tokens (all of them; key tokens are
    selected later by the harness, LongPPL-style)."""
    doc = long_docs(tok, split, length=length, source="pg19")[idx]
    P = length - cont
    return Example("pg19", doc, P, [(P, cont)], {"doc_idx": idx})


_OOD = {"govreport": ("ccdv/govreport-summarization", ("report", "document", "text")),
        "arxiv": ("ccdv/arxiv-summarization", ("article", "document", "text"))}
_OOD_CACHE: dict = {}


def _ood_texts(corpus: str) -> list[str]:
    """Out-of-domain long documents (pre-registered in PLAN.md Phase 2b, OOD check). wiki: WikiText-2 test + validation
    pages (in that order). govreport / arxiv: test split parquet at data/ood/<corpus>_test.parquet (download command in
    docs/SETUP_*.md); the text column is detected."""
    if corpus == "wiki":
        from .data import wikitext_pages
        return wikitext_pages("test") + wikitext_pages("validation")
    import os
    import pandas as pd
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ood", f"{corpus}_test.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: download the test parquet of {_OOD[corpus][0]} to that path")
    df = pd.read_parquet(path)
    col = next(c for c in _OOD[corpus][1] if c in df.columns)
    return df[col].tolist()


def ood_continuation(tok, length: int, idx: int, corpus: str, cont: int = 1024) -> Example:
    """idx-th document (file order) of the OOD corpus with ≥ `length` tokens, truncated to `length`; the prompt is the
    first length − cont tokens and the last `cont` tokens are scored (same protocol as pg19_continuation)."""
    key = (corpus, length)
    if key not in _OOD_CACHE:
        docs = []
        for t in _ood_texts(corpus):
            ids = tok(t[: length * 8]).input_ids
            if len(ids) >= length:
                docs.append(torch.tensor(ids[:length]))
            if len(docs) >= 40:
                break
        _OOD_CACHE[key] = docs
    doc = _OOD_CACHE[key][idx]
    P = length - cont
    return Example(f"ood_{corpus}", doc, P, [(P, cont)], {"doc_idx": idx, "corpus": corpus,
                                                          "n_available": len(_OOD_CACHE[key])})


def multiturn(tok, length: int, seed: int, n_turns: int = 4, split: str = "train") -> Example:
    """One long shared context with n_turns needles; turn k asks about needle k. The prompt (and the KV
    compression point P) ends after the FIRST question, so later turns test what survived compression."""
    rng = random.Random(seed)
    keys = rng.sample(KEYS, n_turns)
    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    inserts = [_ids(tok, f" The secret number for {k} is {v}. ") for k, v in zip(keys, vals)]
    depths = [rng.uniform(0.05, 0.9) for _ in keys]
    ctx, _ = _haystack(tok, length - 40 * n_turns, rng, inserts, depths, split)
    ids, spans, P = _bos(tok) + list(ctx), [], None
    for t, (k, v) in enumerate(zip(keys, vals)):
        ids += _ids(tok, f"\nUser: What is the secret number for {k}?\nAssistant: The secret number for {k} is")
        if P is None:
            P = len(ids)
        pre, a = _value_piece(tok, v)
        ids += pre
        spans.append((len(ids), len(a)))
        ids += a + _ids(tok, ".")
    return Example("multiturn", torch.tensor(ids), P, spans, {"keys": keys, "values": vals, "target_length": length})


def multiturn_q(tok, length: int, seed: int, n_turns: int = 4, agnostic: bool = False, split: str = "train") -> Example:
    """v2 D (query-shift benchmark, VALIDATION seeds): "compress once, ask many". One context with n_turns facts, one
    per depth quarter (uniform within [0.05 + 0.225 i, 0.05 + 0.225 (i + 1))), asked in a random order. Query-aware:
    the compression point P is right after the FIRST question (a selector sees only it); turns 2..n target the other
    quarters. agnostic=True: identical example, but P = end of the context, before any question (query-agnostic
    control). Per-turn EM via eval_suite rows["span_em"]."""
    rng = random.Random(seed)
    keys = rng.sample(KEYS, n_turns)
    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    inserts = [_ids(tok, f" The secret number for {k} is {v}. ") for k, v in zip(keys, vals)]
    depths = [rng.uniform(0.05 + 0.225 * i, 0.05 + 0.225 * (i + 1)) for i in range(n_turns)]
    order = list(range(n_turns))
    rng.shuffle(order)
    ctx, _ = _haystack(tok, length - 40 * n_turns, rng, inserts, depths, split)
    ids, spans = _bos(tok) + list(ctx), []
    P = len(ids) if agnostic else None
    for t in order:
        k, v = keys[t], vals[t]
        ids += _ids(tok, f"\nUser: What is the secret number for {k}?\nAssistant: The secret number for {k} is")
        if P is None:
            P = len(ids)
        pre, a = _value_piece(tok, v)
        ids += pre
        spans.append((len(ids), len(a)))
        ids += a + _ids(tok, ".")
    return Example("multiturn_q", torch.tensor(ids), P, spans,
                   {"keys": keys, "values": vals, "depths": depths, "order": order, "agnostic": agnostic,
                    "target_length": length})


SUITE = {
    # seeds are offset per task so that tasks do not share needles / values
    "niah_single": lambda tok, L, s: niah(tok, L, 1000 + s),
    "niah_multikey": lambda tok, L, s: niah(tok, L, 2000 + s, n_keys=4),
    "niah_multivalue": lambda tok, L, s: niah(tok, L, 3000 + s, n_values=4),
    "vartrack": lambda tok, L, s: vartrack(tok, L, 4000 + s),
    "cwe": lambda tok, L, s: cwe(tok, L, 5000 + s),
    "multiturn": lambda tok, L, s: multiturn(tok, L, 6000 + s),
    # v2 D: same examples, query-aware vs query-agnostic compression point (paired by seed)
    "mtq": lambda tok, L, s: multiturn_q(tok, L, 7000 + s),
    "mtq_agnostic": lambda tok, L, s: multiturn_q(tok, L, 7000 + s, agnostic=True),
    "pg19": lambda tok, L, s: pg19_continuation(tok, L, s),
    "pg19_val": lambda tok, L, s: pg19_continuation(tok, L, s, split="validation"),  # selection split only
    "pg19_holdout": lambda tok, L, s: pg19_continuation(tok, L, s, split="holdout"),  # registration-2 fresh holdout
    # out-of-domain key-token checks (secondary; PLAN.md Phase 2b)
    "ood_wiki": lambda tok, L, s: ood_continuation(tok, L, s, "wiki"),
    "ood_govreport": lambda tok, L, s: ood_continuation(tok, L, s, "govreport"),
    "ood_arxiv": lambda tok, L, s: ood_continuation(tok, L, s, "arxiv"),
}


@torch.no_grad()
def score(logits_at: torch.Tensor, ex: Example) -> dict:
    """logits_at: (N−P, V) logits for positions P−1 .. N−2 (i.e. predicting tokens P .. N−1).
    Returns per-span exact match and mean log-prob, and per-token log-probs over the continuation."""
    lp = torch.log_softmax(logits_at.float(), -1)
    tgt = ex.input_ids[ex.prefill_end:].to(lp.device)
    tok_lp = lp.gather(-1, tgt[:, None])[:, 0]
    hit = lp.argmax(-1) == tgt
    spans = []
    for s, n in ex.spans:
        a, b = s - ex.prefill_end, s - ex.prefill_end + n
        spans.append({"em": bool(hit[a:b].all()), "logp": float(tok_lp[a:b].mean())})
    return {"spans": spans, "tok_logp": tok_lp.cpu()}


def far_repeat_mask(ids: torch.Tensor, P: int, min_dist: int) -> torch.Tensor:
    """Distance-based far-context token set (appendix companion to LongPPL key tokens): continuation token t ≥ P
    is selected if the bigram (x_{t−1}, x_t) occurred earlier and its most recent earlier occurrence is more than
    `min_dist` tokens back (e.g. 4W), i.e. it is copyable only from far context. Returns bool mask over [P, N)."""
    last: dict[tuple[int, int], int] = {}
    x = ids.tolist()
    out = torch.zeros(len(x) - P, dtype=torch.bool)
    for t in range(1, len(x)):
        bg = (x[t - 1], x[t])
        if t >= P and bg in last and t - last[bg] > min_dist:
            out[t - P] = True
        last[bg] = t
    return out
