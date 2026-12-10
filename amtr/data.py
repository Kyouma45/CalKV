"""Data: WikiText-2 long documents (natural long-range text) and synthetic retrieval tasks."""
from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass

import pandas as pd
import torch

MODEL_ID = os.environ.get("AMTR_MODEL", "Qwen/Qwen3-0.6B-Base")  # e.g. Qwen/Qwen3-8B-Base on the M4 Pro


def default_device() -> str:
    if os.environ.get("AMTR_DEVICE"):
        return os.environ["AMTR_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def default_dtype() -> torch.dtype:
    """fp32 for small models (measurement convention); bf16 weights for large ones (stats math stays fp32)."""
    name = os.environ.get("AMTR_DTYPE")
    if name:
        return getattr(torch, name)
    return torch.bfloat16 if any(s in MODEL_ID for s in ("4B", "8B", "14B")) else torch.float32
_WIKI_GLOB = "~/.cache/huggingface/hub/datasets--EleutherAI--wikitext_document_level/snapshots/*/wikitext-2-raw-v1"


def load_model(dtype=None, device: str | None = None, model_id: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or default_device()
    model_id = model_id or MODEL_ID
    dtype = dtype or default_dtype()
    rev = os.environ.get("AMTR_MODEL_REVISION") or None  # registration 6: Qwen/Qwen3-8B pinned to reg 3's revision
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    extra = {}
    yarn = float(os.environ.get("AMTR_ROPE_YARN", "0") or 0)
    if yarn > 1:  # Qwen-recommended YaRN context extension beyond the native window (e.g. 4.0: 32K -> 128K)
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_id)
        orig = cfg.max_position_embeddings
        theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", getattr(cfg, "rope_theta", 1e6))
        cfg.rope_parameters = {"rope_type": "yarn", "factor": yarn, "original_max_position_embeddings": orig,
                               "rope_theta": theta}
        cfg.max_position_embeddings = int(orig * yarn)
        extra["config"] = cfg
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, revision=rev, **extra, attn_implementation="sdpa").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def wikitext_pages(split: str) -> list[str]:
    snap = glob.glob(os.path.expanduser(_WIKI_GLOB))
    if snap:
        return pd.read_parquet(f"{snap[0]}/wikitext-2-raw-v1-{split}.parquet")["page"].tolist()
    from datasets import load_dataset  # portable fallback (downloads ~7 MB once)

    return load_dataset("EleutherAI/wikitext_document_level", "wikitext-2-raw-v1", split=split)["page"]


_PG19 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pg19")


def pg19_books(split: str) -> list[str]:
    """PG-19 books (data/pg19/*.parquet, from emozilla/pg19). Disjoint splits: train = train shard 0;
    validation = test books 0-49; test = test books 50-99; holdout = PG-19's OFFICIAL validation split (50 books,
    first downloaded 2026-12-01 for the registration-2 fresh holdout; no title overlap with the other files).
    The Gutenberg header (first 3000 chars) is skipped."""
    f = {"train": "train0.parquet", "holdout": "validation.parquet"}.get(split, "test.parquet")
    texts = pd.read_parquet(os.path.join(_PG19, f))["text"].tolist()
    if split == "validation":
        texts = texts[:50]
    elif split == "test":
        texts = texts[50:]
    return [t[3000:] for t in texts]


def long_docs(tok, split: str = "test", length: int = 4096, n: int | None = None,
              source: str = "wikitext") -> list[torch.Tensor]:
    """Documents with at least `length` tokens, truncated to exactly `length` (BOS-free, as Qwen uses none).
    source: "wikitext" (WikiText-2, docs up to ~21K tokens) or "pg19" (books, ~65K tokens median)."""
    out = []
    pages = pg19_books(split) if source == "pg19" else wikitext_pages(split)
    for page in pages:
        if source == "pg19":
            page = page[: length * 8]  # enough characters for `length` tokens; avoids tokenizing whole books
        ids = tok(page, return_tensors="pt").input_ids[0]
        if len(ids) >= length:
            out.append(ids[:length])
            if n is not None and len(out) >= n:
                break
    return out


# ---------------------------------------------------------------------------------------------------
# Synthetic retrieval (teacher-forced scoring: one forward pass, check argmax on the answer tokens)
# ---------------------------------------------------------------------------------------------------
KEYS = ["amber", "falcon", "granite", "harbor", "lantern", "meadow", "nickel", "orchid", "pepper", "quartz",
        "raven", "saffron", "thistle", "umber", "velvet", "willow", "yarrow", "zephyr", "cobalt", "juniper"]


@dataclass
class RetrievalExample:
    input_ids: torch.Tensor  # (N,)
    answer_start: int  # index of first answer token in input_ids
    answer_len: int
    needle_positions: list[int]  # token offsets where needles start
    query_key: str


def _filler_ids(tok, split: str, n_tokens: int, rng: random.Random) -> list[int]:
    pages = [p for p in wikitext_pages(split) if len(p) > 2000]
    rng.shuffle(pages)
    ids: list[int] = []
    for p in pages:
        ids.extend(tok(p, add_special_tokens=False).input_ids)  # filler pieces: no BOS (see tasks._ids)
        if len(ids) >= n_tokens:
            break
    return ids[:n_tokens]


def make_niah(tok, length: int, n_keys: int = 1, seed: int = 0, split: str = "train",
              depths: list[float] | None = None) -> RetrievalExample:
    """Single-/multi-key needle-in-a-haystack. Needles: 'The secret number for <key> is <7 digits>.'
    The query asks for one key (the others are distractors). Total length == `length` tokens."""
    rng = random.Random(seed)
    keys = rng.sample(KEYS, n_keys)
    values = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    target = rng.randrange(n_keys)
    needles = [tok(f" The secret number for {k} is {v}. ").input_ids for k, v in zip(keys, values)]
    q_text = f"\n\nQuestion: What is the secret number for {keys[target]}?\nAnswer: The secret number for {keys[target]} is"
    question = tok(q_text).input_ids
    answer = tok(f" {values[target]}").input_ids
    n_fill = length - len(question) - len(answer) - sum(len(x) for x in needles)
    filler = _filler_ids(tok, split, n_fill, rng)
    depths = depths or sorted(rng.uniform(0.05, 0.9) for _ in range(n_keys))
    # insert from the back so earlier offsets stay valid
    ids = list(filler)
    order = sorted(range(n_keys), key=lambda i: depths[i], reverse=True)
    pos_map = {}
    for i in order:
        pos = int(depths[i] * len(filler))
        ids[pos:pos] = needles[i]
        pos_map[i] = pos
    # recompute needle start positions after all insertions
    positions, shift = [], 0
    for i in sorted(range(n_keys), key=lambda i: depths[i]):
        positions.append(pos_map[i] + shift)
        shift += len(needles[i])
    ids = ids + question + answer
    assert len(ids) == length, (len(ids), length)
    return RetrievalExample(torch.tensor(ids), length - len(answer), len(answer), positions, keys[target])


@torch.no_grad()
def score_retrieval(model, examples: list[RetrievalExample], device) -> dict:
    """Exact-match (all answer tokens argmax-correct) and mean answer log-prob under teacher forcing."""
    hits, logps = [], []
    for ex in examples:
        ids = ex.input_ids[None].to(device)
        s, L = ex.answer_start, ex.answer_len
        logits = model(ids, use_cache=False, logits_to_keep=L + 1).logits[0, :-1].float()
        target = ids[0, s : s + L]
        hits.append(bool((logits.argmax(-1) == target).all()))
        logps.append(torch.log_softmax(logits, -1).gather(-1, target[:, None]).mean().item())
    return {"acc": sum(hits) / len(hits), "logp": sum(logps) / len(logps), "n": len(hits)}


@torch.no_grad()
def doc_nll(model, docs: list[torch.Tensor], device, start: int = 0) -> float:
    """Mean next-token NLL over positions >= start (so short-range-only positions can be excluded)."""
    tot, cnt = 0.0, 0
    for ids in docs:
        ids = ids[None].to(device)
        logits = model(ids, use_cache=False).logits[0, start:-1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, start + 1 :], reduction="sum")
        tot += nll.item()
        cnt += logits.shape[0]
    return tot / cnt


# ---------------------------------------------------------------------------------------------------
# More task types for H3 (layer-score stability across tasks). Only attention patterns are profiled,
# so the base model does not need to solve them; they just need the right long-range structure.
# ---------------------------------------------------------------------------------------------------
_WORDS = ["apple", "river", "candle", "mirror", "garden", "silver", "ladder", "pocket", "window", "rocket",
          "button", "carpet", "dragon", "feather", "glacier", "hammer", "island", "jacket", "kettle", "lemon",
          "magnet", "needle", "oyster", "parrot", "quilt", "saddle", "tunnel", "violin", "walnut", "zipper"]


def make_aggregation(tok, length: int, seed: int = 0) -> torch.Tensor:
    """RULER CWE-style: a long numbered word list in which 3 words are frequent; ask for the most common."""
    rng = random.Random(seed)
    common = rng.sample(_WORDS, 3)
    rare = [w for w in _WORDS if w not in common]
    q = tok("\nQuestion: What are the 3 most common words in the list above?\nAnswer:").input_ids
    ids, i = tok("Below is a numbered list of words.\n").input_ids, 1
    while len(ids) < length - len(q):
        w = rng.choice(common) if rng.random() < 0.3 else rng.choice(rare)
        ids += tok(f"{i}. {w}\n").input_ids
        i += 1
    return torch.tensor(ids[: length - len(q)] + q)


def make_vartrack(tok, length: int, seed: int = 0, n_hops: int = 5, split: str = "train") -> torch.Tensor:
    """RULER VT-style: a chain of variable assignments spread through natural filler; ask for all aliases."""
    rng = random.Random(seed)
    names = ["".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) for _ in range(n_hops)]
    value = rng.randint(10000, 99999)
    stmts = [tok(f" VAR {names[0]} = {value}. ").input_ids] + [
        tok(f" VAR {names[i]} = {names[i - 1]}. ").input_ids for i in range(1, n_hops)]
    q = tok(f"\nQuestion: Find all variables that are assigned the value {value}.\nAnswer:").input_ids
    filler = _filler_ids(tok, split, length - len(q) - sum(len(s) for s in stmts), rng)
    pos = sorted(rng.sample(range(len(filler)), n_hops))
    ids = list(filler)
    for p, s in sorted(zip(pos, stmts), key=lambda x: -x[0]):
        ids[p:p] = s
    return torch.tensor(ids + q)
