# CPU test of scripts/gu/resume_gu.py with a stand-in pipeline (no model, no GPU)
import json, pathlib, sys, tempfile, types
sys.path.insert(0, "scripts/gu")
import resume_gu as R
import pandas as pd, torch, tqdm as tq

def expand_rollouts(frame, count):
    assert count == 1
    return frame.copy()

ime = types.SimpleNamespace(torch=torch, tqdm=tq.tqdm, json=json, expand_rollouts=expand_rollouts)
rows = [dict(context=f"ctx{c}", question=f"q{c}-{q}", answer_prefix="A:", max_new_tokens=5) for c in range(6) for q in range(3)]
df = pd.DataFrame(rows)
df.index = df.index * 7 + 3
df = df.sample(frac=1, random_state=0)
calls = []

class Pipe:
    sampling = None
    def __call__(self, context, questions, **kw):
        calls.extend(questions)
        return {"answers": [f"ans({context},{q})" for q in questions]}

cfg = types.SimpleNamespace(do_sample=False, rollouts=1, temperature=0, top_p=1, top_k=0, decode_batch=1, inference_mode="mask",
                            shard_index=0, max_new_tokens=None, max_context_length=None, enable_thinking=False, seed=42)

def run(prev):
    r = types.SimpleNamespace(config=cfg, df=df.copy(), pipeline=Pipe())
    calls.clear(); st = {}
    d = pathlib.Path(tempfile.mkdtemp())
    R.make_run_inference(ime, prev, st)(r, d)
    return r.df, list(calls), st, [json.loads(l) for l in open(d / "progress_shard0.jsonl")]

full, c_full, st_full, lines_full = run({})
assert len(c_full) == 18 and st_full == {"reused": 0, "generated": 18}, st_full
p = pathlib.Path(tempfile.mkdtemp()) / "prev.jsonl"
p.write_text("".join(json.dumps(x) + "\n" for x in lines_full[:11]) + '{"i": 99, "a": "tor')
prev = R.load_prev(str(p))
assert len(prev) == 11
res, c_res, st_res, lines_res = run(prev)
assert st_res == {"reused": 11, "generated": 7}, st_res
assert len(c_res) == 7 and not set(c_res) & {full.loc[i, "question"] for i in prev}
assert res["predicted_answer"].equals(full["predicted_answer"])
assert sorted((x["i"], x["a"]) for x in lines_res) == sorted((x["i"], x["a"]) for x in lines_full)
try:
    run({123456: "x"})
    raise SystemExit("FAIL: unknown saved row not rejected")
except AssertionError:
    pass
print("RESUME TEST OK: 11 reused + 7 generated == full run of 18; only missing rows sent to the pipeline")
