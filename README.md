# CalKV: What Learned KV-Cache Compensation Actually Repairs

Code, result files and pre-registrations for the paper

> Satyam Rai. *What Learned KV-Cache Compensation Actually Repairs.* 2026.
> arXiv: [2612.11620](https://arxiv.org/abs/2612.11620). Also on Zenodo: [doi:10.5281/zenodo.24869368](https://doi.org/10.5281/zenodo.24869368) (all versions).

KV-cache eviction methods (RazorAttention, CAKE, KVzip, …) discard most of a long context's keys and values.
CalKV adds a small learned correction built from the discarded tokens' mean key and value, and calibrates the corrections of all compressed layers **jointly**, by KL divergence to the full model.
The paper's main findings:

- Learned compensations help only if all compressed layers are calibrated jointly; fitting them layer by layer fails.
- What joint calibration repairs depends little on the discarded content, yet it is not a fixed shift.
- The gain is largest for methods that keep the evidence a token needs (RazorAttention, KVzip) and smallest for CAKE.

Every number in the paper comes from a result file in this repository.
The paper's LaTeX source names the file for each number (see [Finding the file behind a number](#finding-the-file-behind-a-number)).

## Contents

| Path | What it is |
|---|---|
| `amtr/` | The library: eviction policies and reimplemented baselines (`policies.py`, `competitors.py`, `less.py`), the CalKV compensation (`nostate.py`) and the recurrent-state variant (`bank.py`), patched attention (`patching.py`), data loading (`data.py`), evaluation tasks (`tasks.py`). `amtr` is the project's internal name. |
| `scripts/` | Calibration (`phase2_joint.py`, `phase2_layer.py`), evaluation (`eval_suite.py`, `ruler_eval.py`, `longbench_eval.py`), the pre-registered decision and report scripts (`*_decide.py`, `reg*_report.py`, `holdout*_report.py`), and the exact command lists that produced each result (`queue_*.sh`, `run_v2_*.sh`, `cpu_*.sh`). The `modal_*.py` scripts ran the Qwen3-8B jobs on Modal. |
| `tests/` | Unit tests (`pytest tests/`). |
| `results/` | Every result file the paper cites: evaluation outputs (`eval/`, `ruler/`, `lc32/`), calibration records (`phase2/`, `modal8b/records/`), pre-registered decisions and reports (`v2/`, `decision_*.json`), speed measurements (`speed/`). |
| `results/phase2/params/`, `results/modal8b/vol/params/` | Calibrated CalKV parameters: Qwen3-0.6B-Base with RazorAttention at 15% (`v2nostate_razor15_L*_B3.pt`), and Qwen3-8B-Base with RazorAttention at 25% (`8b_calkv25_L*_B3.pt`, 36 files of 4.37 MB, fp32). |
| `registrations/` | The eight OSF pre-registrations, and the research record (`PLAN.md`) as it was at each registration's anchor commit (see [Verifying the pre-registrations](#verifying-the-pre-registrations)). |
| `docs/PLAN.md` | The final research record: every test, amendment and decision, in the order they were made. |
| `docs/paper_appendix_inputs.md` | Implementation notes for the baseline reimplementations and the recurrent-state variant. |
| `paper/` | LaTeX source of the arXiv version, the figure script and its inputs, and the compiled PDF (`calkv.pdf`). |

## Install

Python 3.13. The pinned versions are those the code and tests were developed against.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS / CPU / Apple MPS
pip install -r requirements-cuda.txt     # CUDA machines
pytest tests/
```

Models are downloaded from the Hugging Face Hub on first use (Qwen3-0.6B-Base by default; Qwen3-8B-Base and the Llama models need a Hugging Face login with access to them).

Environment variables read by `amtr/data.py`:

| Variable | Default | Meaning |
|---|---|---|
| `AMTR_MODEL` | `Qwen/Qwen3-0.6B-Base` | Hugging Face model ID |
| `AMTR_MODEL_REVISION` | latest | pinned model revision |
| `AMTR_DEVICE` | auto (`cuda` / `mps` / `cpu`) | device |
| `AMTR_DTYPE` | per device | `float32` / `bfloat16` |
| `AMTR_RESULTS_DIR` | `results` | output directory |

## Data

**PG-19** (from the Hugging Face dataset `emozilla/pg19`), placed in `data/pg19/`:

```bash
mkdir -p data/pg19 && cd data/pg19
curl -L -o test.parquet   "https://huggingface.co/datasets/emozilla/pg19/resolve/main/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
curl -L -o train0.parquet "https://huggingface.co/datasets/emozilla/pg19/resolve/main/data/train-00000-of-00023-5263dc4323e881d2.parquet"
# validation.parquet: the single validation shard (data/validation-*.parquet) of the same dataset
```

The splits are fixed in `amtr/data.py`: calibration uses `train0.parquet`; validation is test books 0–49; test is test books 50–99; the fresh holdout is PG-19's official validation split.
SHA-256 of the files used:

```
9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc  test.parquet
589252c8a3e870278db2b5d3f0da73e4845085e852cb024056c37b76d088ba41  train0.parquet
81680529564d4ead1c0e3859509a62d86c7126c32afc95dce6bd98e729e491ef  validation.parquet
```

**Synthetic tasks** (multi-turn recall, variable tracking, needle retrieval) are generated by `amtr/tasks.py` from fixed seeds.
**WikiText-2** is downloaded through `datasets` on first use.
**RULER** tasks are generated with the official generators (NVIDIA/RULER at commit `92663ff`): clone it to `../third_party/RULER-92663ff` (or set `THIRD_PARTY`) and run `scripts/ruler_prepare.sh <max_seq_length> <num_samples> <out_dir>`.
**LongBench** is downloaded through `datasets` by `scripts/longbench_eval.py`.

## Reproducing results

Each evaluation is one call of `scripts/eval_suite.py`, which writes one JSON with its full configuration to `results/eval/<model>_<name>.json`.
For example, RazorAttention at 15% on the 20 PG-19 validation books, with CalKV (using the calibrated parameters in `results/phase2/params/v2nostate_razor15_*`) and without:

```bash
A="--method razor --razor_frac 0.1 --frac 0.15 --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 --tasks pg19_val --seed 0"
python3 scripts/eval_suite.py $A --plugin nostate --params_tag v2nostate_razor15 --name example_calkv_razor_f15
python3 scripts/eval_suite.py $A --name example_razor_f15
```

These are the arguments recorded in `results/eval/Qwen3-0.6B-Base_v2nostate_razor_f15_pg19_val.json`; the RazorAttention heads are read from `results/eval/razor_heads_*.json`.
In the code, CalKV is the `nostate` plug-in (`amtr/nostate.py`); calibration is `scripts/phase2_joint.py`.

The exact commands behind every result file are in the shell scripts in `scripts/` (`queue_*.sh`, `run_v2_*.sh`, `cpu_*.sh`); search them for the file's `--name`.
Each result JSON also records its own arguments.
The pre-registered decisions are recomputed from the result files by the decision and report scripts, for example:

```bash
python3 scripts/holdout_kvzip_report.py       # App. B, test 30
python3 scripts/reg6_samemodel_report.py      # registration 6
```

The figures are drawn by `paper/figures/src/make_figures.py` from the values listed in `paper/figures/*.sources.json`, which name the result file of each value.

### Finding the file behind a number

In `paper/sections/*.tex`, every paragraph, table and figure that reports a result is followed by a LaTeX comment `% src: …` naming the result files (and, where relevant, the commits) it was taken from.
For example, the main-text results:

| Paper | Source files |
|---|---|
| §5.2, joint vs. layer-local vs. sequential calibration | `results/v2/reg2_seq_report.json` |
| §5.3, what joint calibration repairs (Fig. 2) | `results/v2/reg2_m1m2a_report.json`, `reg2_m1m2a_8b_report.json`, `reg2_m3a_*report.json`, `reg2_shuf_report.json`, `reg6_*` |
| §5.4, CalKV on eviction methods, 0.6B (Fig. 3) | `results/v2/decision_v2ctl_test_f*.json`, `decision_v2cakectl_test_f*.json`, `decision_v2kvzipctl_test_f15.json`, `decision_holdout06b_*.json` |
| §5.5, unknown later questions | `results/v2/reg4_report.json`, `results/v2/testD_report.json` |
| §5.6, Qwen3-8B, Llama, 16K/32K contexts, LongBench, RULER (Table 1) | `results/v2/decision_8b_*.json`, `decision_holdout8b_*.json`, `decision_llama*.json`, `decision_lc16_*.json`, `decision_lc32_razor25.json`, `decision_lb_*.json`, `decision_ruler{8k,16k}_*.json`, `results/ruler/` |
| App. B, the experimental record (tests 1–30) | the `% src:` line after each test |

A few comments cite `docs/PLAN.md`; it is included. Some evaluations were blinded: the comparator result was produced only after CalKV's result was committed. The `% src:` comments give the commit order, which refers to the private development repository; the registered checksums below let you check the record itself.

## Verifying the pre-registrations

Each OSF registration contains the SHA-256 of the research record (`docs/PLAN.md`) at an anchor commit.
`registrations/plan_snapshots/` holds the record exactly as it was at each anchor commit (listed in `ANCHORS.txt`):

```bash
cd registrations/plan_snapshots && shasum -a 256 -c SHA256SUMS
```

Compare each hash with the one in the corresponding OSF registration:

1. https://osf.io/kexav/overview?view_only=afbdd4ecdd2b4a9baad3eb2b75380b6e
2. https://osf.io/b5ewd/overview?view_only=920e18117fef4c42af0bcd5750a66236
3. https://osf.io/f2v9e/overview?view_only=628f2d86c0e54d2f9042d81b63305f11
4. https://osf.io/xkef2/overview?view_only=05eb062ff329445db8d706c835c6c0e6
5. https://osf.io/zcb89/overview?view_only=3bd23771a7ee403d933ca5aa6b0a2c8d
6. https://osf.io/w6q72/overview?view_only=869998b4446a4415991c1722b8ef92d2
7. https://osf.io/3ukep/overview?view_only=487cdc4067134dd4a39a35be8ce546e5
8. https://osf.io/5hjav/overview?view_only=8cac66e56ccb442d9b5386e4a77b698b

The snapshots are kept verbatim, so that their hashes match; they are working notes and include operational details (machines, schedules, compute budgets).
`registrations/registration_*.md` are the texts submitted to OSF.

## Citation

See `CITATION.cff`, or:

```bibtex
@misc{rai2026calkv,
  title         = {What Learned {KV}-Cache Compensation Actually Repairs},
  author        = {Rai, Satyam},
  year          = {2026},
  eprint        = {2612.11620},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11620}
}
```

## License

- Code (`amtr/`, `scripts/`, `tests/`, `paper/figures/src/`): Apache License 2.0, see `LICENSE`.
- Paper, result files, calibrated parameters and documentation (`paper/` except `paper/figures/src/` and the style files, `results/`, `registrations/`, `docs/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-CC-BY-4.0.md`.
- `paper/icml2027.sty` and `paper/icml2027.bst` are third-party LaTeX style files, included only so that the paper compiles; they keep their own terms.
- The models and datasets used are under their own licences.
