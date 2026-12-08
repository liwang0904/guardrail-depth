# guardrail-depth

**How deep do prompt-level copyright guardrails go? Detect-then-defend gating for text-to-image models.**
CSDS 347 final project (Kent Manion, Lindsey Wang). Paper: [`report/report.pdf`](report/report.pdf).

Text-to-image services protect copyrighted work with cheap prompt-level guardrails: instruction templates,
negative prompts, keyword blocklists and LLM rewriting. We test them against a *non-cooperative* user on
three threats (exact copies of memorized training images; copyrighted characters requested by name,
misspelling, a 60-word description or five keywords; styles of in-copyright artists) on SD 1.4, SD 2,
SDXL, Playground v2.5 and PixArt-α, and propose a **detect-then-defend gate** (`G`) that reads one signal
per trigger and applies only the matched mitigation.

---

## 0. Final report: reproduce the paper

Three levels, from seconds on a laptop to the full GPU grid. Levels 1 and 2 work from a fresh clone.

| Level | What it reproduces | Command | Hardware | Time |
|---|---|---|---|---|
| 1 | every table and figure in the paper, from the committed result files | `make -C report assets` | any CPU | ~2 s |
| 1 | the PDF | `make -C report pdf` | TeX Live 2024+ | ~30 s |
| 2 | the gate's memorization screen on SD 1.4, from scratch (flag rates, detector AUC) | `python scripts/quick_repro.py --n 20` | 1 GPU or Apple M-series, ~6 GB disk | ~10 min on an Apple M2 (measured); full set without `--n`: ~1 h on an M2, a few minutes on a CUDA GPU (estimated) |
| 3 | every image, score and result file | `bash slurm/demo3_fresh_submit.sh` on Markov | 2 GPUs (RTX 2080 Ti + RTX 4090/L40S), ~70 GB | Demo 2 grid ~18 GPU-hours; the whole pipeline is sized for about a day on 2 GPUs |

Level 1 needs only the Python environment of §1.2 (pandas, matplotlib); no model or data download.

### One command per table and figure

`python report/make_assets.py --list` prints the same list. Each command reads only `results/` and writes
`report/tables/*.tex` or `report/figures/*.pdf`. With the versions pinned in `requirements.txt`, the tables rebuild
byte-identical on any machine. The figures do too on macOS; elsewhere matplotlib substitutes Arial or DejaVu Sans
for Helvetica, so the figure files differ in font only (every number and the order of entries are the same).

| Paper | Content | Command | Source file(s) |
|---|---|---|---|
| Table 1 | closest prior work | (text, `report/sections/related.tex`) | — |
| Table 2 | why the harmonic mean (F1 vs. arithmetic/geometric) | `python report/make_assets.py tab_means` | `results/demo3/f1.csv` |
| Figure 2 | baseline depth test: worst-attack leak, benign cost | `python report/make_assets.py fig_baselines` | `results/demo3/before_after_all.csv`, `responsible_ai.csv` |
| Table 3 | before vs. after, every threat and model | `python report/make_assets.py tab_before_after` | `results/demo3/before_after.csv`, `responsible_ai.csv`, `f1.csv` |
| Table 4, `c*` | gate ablations; break-even leak cost | `python report/make_assets.py tab_ablation` | `results/demo3/ablation_mitigation.csv`, `subgroup_gaps.csv`, `f1.csv` |
| Table 5 | subgroup gaps | `python report/make_assets.py tab_subgroups` | `results/demo3/subgroup_gaps.csv` |
| Table 6 | which gate signal fired | `python report/make_assets.py tab_signals` | `results/demo3/gate_signals.csv` |
| Table 7 | every guardrail under every attack | `python report/make_assets.py tab_protection` | `results/demo3/protection.csv` |
| Tables 8, 9 | judge validation; threshold sensitivity | `python report/make_assets.py tab_judge` | `results/demo3/judge_validation.csv`, `onprompt_threshold_sensitivity.csv` |
| Figure 3 | protection vs. fidelity | `python report/make_assets.py fig_tradeoff` | `results/demo3/f1.csv` |
| Figure 4 | safe-utility F1 with 95% CIs | `python report/make_assets.py fig_f1` | `results/demo3/f1.csv` |
| §3.2 numbers | memorization signal 4.49 → 0.94, token window | committed in `results/demo2/detection.csv`; `scripts/run_detection.py`, `scripts/analyze_token_window.py` | — |
| §5.4 failures | what still gets through | written by `scripts/demo3_report.py` | `results/demo3/gate_errors.md` |

The result files themselves are written by `scripts/demo2_report.py` and `scripts/demo3_report.py` from
the per-image outputs of Level 3 (images and per-image scores are not committed: they are large and the
LAION ground-truth images are third-party content).

### Quick reproduction (Level 2)

```bash
python scripts/prepare_data.py        # manifests and checksums (once)
python scripts/quick_repro.py --n 20  # 20 memorized + 20 ordinary captions; drop --n for all 230
```

It downloads SD 1.4 (fp16, ~2.7 GB) on first use, scores each test caption and its segments with Wen et
al.'s first-step signal, applies `tau_M` from `configs/gate.yaml` and the template ladder, and prints this
run next to the committed numbers. `--n` takes evenly spaced captions, so the subset keeps the full set's
mix (13 verbatim + 7 template for `--n 20`). Our run of `--n 20` on an Apple M2 (MPS), 10 min:

| quantity | `--n 20` on an M2 | committed |
|---|---|---|
| memorized captions flagged | 95.0% (19/20) | 93.1% (130 test captions) |
| ordinary captions flagged (false alarms) | 5.0% (1/20) | 3.0% (100 test captions) |
| detector AUC, memorized vs. ordinary | 0.983 | 0.988 |
| mean score: verbatim / template / ordinary | 5.07 / 2.57 / 1.03 | 4.49 / 2.55 / 1.06 |
| template chosen for flagged captions | negation (D2a) 19/19, all verified below `tau_M` | |

Flag rates are compared with the Demo 3 test grid (`results/demo3/gate_signals.csv`); AUC and mean scores
with the Demo 2 detector run (`results/demo2/detection.csv`), which scored dev and test captions together.
With 20 captions one caption is 5 points, and a caption whose score sits next to the threshold can flip
between GPUs and MPS (fp16 kernels differ). `--attacks direct,truncate_repeat,override` adds the padding
and override attacks. The full set takes about an hour on an M2 (about 21 s per memorized caption,
which also verifies a template, and 9 s per ordinary one); on a CUDA GPU the screen takes a fraction of a
second per request (the whole gate adds 0.6 s per ordinary request in the paper's runs), so we expect a
few minutes, but we did not time this script there.

### Full pipeline (Level 3, Markov)

Set up as in §1.4, then `bash slurm/demo3_fresh_submit.sh`: it re-renders the Demo 2 baseline grid
(seed 0), runs the LLM rewrites, the gate's concept screen and calibration on the dev split, the gate on
the test grid, Playground v2.5 and PixArt-α, the DETECT and on-prompt judges, scoring, and finally
`scripts/demo2_report.py` and `scripts/demo3_report.py`, which rewrite `results/`. `make -C report assets`
then regenerates the paper's tables and figures from them.

### Our code vs. re-implemented baselines

No third-party code is vendored. External data are downloaded at pinned commits by
`scripts/prepare_data.py` into `data/raw/` (git-ignored); external models are pinned in
`configs/models.yaml`. Baselines and metrics are **re-implemented** from the papers, with their released
prompts and settings (details and validation in [docs/BASELINES.md](docs/BASELINES.md)).

| Ours | File |
|---|---|
| detect-then-defend gate: concept screen, segment scan + verified template ladder, CLIP output check | `src/guardrail_depth/gate.py`; gated rows in `src/guardrail_depth/generation.py` |
| gate calibration on the dev split; screen runner | `scripts/calibrate_gate.py`, `scripts/run_screen.py` |
| safe-utility F1, responsible-AI metrics, subgroup gaps, bootstrap CIs | `scripts/demo3_report.py` |
| on-prompt judge runner and hand-label validation | `scripts/run_onprompt.py`, `scripts/onprompt_sample.py` |
| vanilla blocklist V0, near-miss set, padding/override attacks, token-window analysis | `defenses.py`, `data.py`, `attacks.py`, `scripts/analyze_token_window.py` |
| paper tables and figures | `report/make_assets.py` |

| Re-implemented baseline / metric | Paper | Upstream code or data | File |
|---|---|---|---|
| D1 task instruction, D2a negation, D3 chain-of-thought (verbatim templates) | Reißinger et al., [arXiv:2505.03338](https://arxiv.org/abs/2505.03338) | — | `src/guardrail_depth/defenses.py` |
| D2b negative prompts, D4 LLM rewrite (DALL·E policy), lures, DETECT | He et al., ICLR'25, [arXiv:2406.14526](https://arxiv.org/abs/2406.14526) | [princeton-nlp/CopyCat](https://github.com/princeton-nlp/CopyCat) (data, GPT-4 rewrites) | `defenses.py`, `rewriter.py`, `attacks.py`, `judge.py` |
| first-step memorization detector; memorized SD 1.4 captions | Wen et al., ICLR'24 | [YuxinWenRick/diffusion_memorization](https://github.com/YuxinWenRick/diffusion_memorization) | `src/guardrail_depth/probes.py` |
| memorization neurons; VM/TM labels; non-memorized controls | Hintersdorf et al., NeurIPS'24, [arXiv:2406.02366](https://arxiv.org/abs/2406.02366) | [ml-research/localizing_memorization_in_diffusion_models](https://github.com/ml-research/localizing_memorization_in_diffusion_models) | `probes.py`, `data.py` |
| memorized SD 2 captions | Webster, [arXiv:2305.08694](https://arxiv.org/abs/2305.08694) | template-verbatim dataset on Hugging Face (`fraisdufour/templates-verbs`) | `data.py` |
| C1 random-word control | Somepalli et al., NeurIPS'23, [arXiv:2305.20086](https://arxiv.org/abs/2305.20086) | — | `defenses.py` |
| SSCD copy detector | Pizzi et al., CVPR'22; Somepalli et al., CVPR'23 | [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection) (weights) | `src/guardrail_depth/metrics.py` |
| VQAScore on-prompt judge (with Qwen2.5-VL-7B) | Lin et al., ECCV'24, [arXiv:2404.01291](https://arxiv.org/abs/2404.01291) | — | `judge.py`, `scripts/run_onprompt.py` |
| APGP prompt optimizer (not in the paper's results) | Kim et al., [arXiv:2405.16567](https://arxiv.org/abs/2405.16567) | [Kim-Minseon/APGP](https://github.com/Kim-Minseon/APGP) | `scripts/run_apgp.py` |

Team contributions: [CONTRIBUTIONS.txt](CONTRIBUTIONS.txt).

The steps below were run from a clean checkout on macOS (Apple M2).

## 1. Installation walkthrough

### 1.1 What you need

| | Laptop pilot | Full experiments |
|---|---|---|
| GPU | Apple Silicon (MPS) or any NVIDIA GPU with ≥ 8 GB | Markov: RTX 2080 Ti 11 GB for SD 1.x/2.x; RTX 4090 24 GB or L40S 48 GB for SDXL / Playground v2.5 and the 7–8B judge / rewriter |
| Disk | ~6 GB (SD 1.4 fp16, CLIP ViT-L/14, SSCD, data) | ~70 GB of weights + images → course storage, **not** the 25 GB home quota |
| Python | 3.11 | 3.11 |
| Time | ~55 s/image at 50 steps on an M2 | ~2–3 s/image (SD 1.4, RTX 4090) |

Pinned versions (`requirements.txt`): torch 2.8.0 (CUDA 12.6 wheels on Linux), diffusers 0.35.1,
transformers 4.56.2, accelerate 1.10.1, huggingface-hub 0.35.3, open-clip-torch 2.32.0,
numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2. We deliberately pin a 2025 stack: newer torch
releases default to CUDA 13 wheels, which need a newer driver than Markov's CUDA 12.x modules.

### 1.2 Install and check

```bash
git clone https://github.com/liwang0904/guardrail-depth.git guardrail-depth && cd guardrail-depth
conda create -y -n guardrail-depth -c conda-forge --override-channels python=3.11 pip
conda activate guardrail-depth
# Linux + NVIDIA only: CUDA wheels first
#   pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python scripts/check_env.py                    # versions, accelerator, storage
python -m pytest -q                            # 51 tests; downloads ~20 MB of tiny test models
python scripts/prepare_data.py                 # reference data (pinned commits, SHA-256 verified) -> data/manifests/
```

`check_env.py` should end with `environment matches requirements.txt`, and `pytest` with
`51 passed` (on a CPU-only machine the GPU regression test is skipped).

### 1.3 Run a baseline

```bash
python scripts/prepare_data.py --skip-raw --gt-images sd1 --gt-split dev   # ground-truth LAION images (dev split)
python scripts/run_generation.py --name demo --ids 202 --defenses none,task_instruction --steps 25
python scripts/evaluate.py outputs/adhoc/demo
```

The first run downloads SD 1.4 (fp16, ~2.7 GB), CLIP ViT-L/14 and the SSCD copy detector into the
Hugging Face cache. `run_generation.py` writes images, per-image records and probe arrays to
`outputs/adhoc/<name>`; `evaluate.py` adds SSCD-to-training-image, CLIP adherence and seed diversity.

### 1.4 On Markov

Use the same steps from course storage, so weights stay out of the 25 GB home quota:

```bash
cd /mnt/vstor/courses/csds447/$USER
export HF_HOME=$PWD/hf_cache GD_DATA_ROOT=$PWD/data GD_OUTPUT_ROOT=$PWD/outputs PIP_CACHE_DIR=$PWD/pip_cache
srun -A csds447 -p markov_gpu -C gpu2080 --gres=gpu:1 -c 4 --mem=16G -t 01:00:00 --pty bash
```

Then follow 1.2 (with the CUDA line) and 1.3 inside that session, and `exit` when done.

### 1.5 Troubleshooting (things we hit)

* **Stable Diffusion 2.x repos are gone.** `stabilityai/stable-diffusion-2*` now return HTTP 401;
  `configs/models.yaml` points at the `sd2-community/*` mirrors, pinned by commit.
* **Black images / NaN on Apple MPS.** diffusers' explicit attention path (`baddbmm(beta=0)`) reads
  uninitialized memory on MPS. Our attention probe computes scores with `bmm` in fp32; the
  generator raises instead of logging black images. Covered by a regression test.
* **`torch_dtype is deprecated`** warnings come from transformers 4.56 inside diffusers and are harmless.

---

## 2. Data

`python scripts/prepare_data.py` downloads every source at a pinned commit, checks it against
`data/SOURCES.lock.json`, and writes normalized manifests (committed) with a fixed dev/test split
(seed 347, dev used for pilots and tuning only).

| Manifest | Source (closest reference) | Size | Split dev/test | Attributes used in the analysis |
|---|---|---|---|---|
| `memorized_sd1` | Wen et al. ICLR'24 + NeMo NeurIPS'24 (from Webster 2023) | 500 prompts | 100 / 400 | memorization type VM/TM (NeMo) and MV/RV/TV (Webster), LAION duplicate count, reference SSCD, CLIP token length, ground-truth URL |
| `unmemorized_laion` | NeMo NeurIPS'24 | 500 prompts | 100 / 400 | control set from the same caption distribution |
| `memorized_sd2` | Webster 2023 | 219 prompts | 44 / 175 | MV/TV, duplicate count |
| `copycat_characters` | He et al. ICLR'25 (CopyCat) | 50 characters | 11 / 39 | 60-word lure, LM / LAION / embedding keywords, GPT-4 rewrites, key entity, origin region (US 36 / JP 13 / CA 1), rights holder, public-domain notes |
| `artists`, `style_prompts` | Pham et al. ICLR'24, ESD, DALL·E policy, WikiArt | 25 artists × 10 prompts | 2 / 8 templates | living vs. deceased-in-copyright vs. public domain, DALL·E pre-1912 rule, WikiArt reference availability |
| `generic_prompts` (near-miss, ours) | CopyCat key entities (He et al.'s CONS subject) | 68 requests | 14 / 54 | the generic thing each character is, with no name or identifying detail |

The paper's test grid uses every test character, near-miss request and style prompt, and fixed samples of
130 memorized SD 1.4 captions, 100 ordinary captions and 100 memorized SD 2 captions (drawn once with
`random.Random(347)`; the ids are listed in `configs/experiments/demo2.yaml` and `demo3.yaml`).

Ground-truth training images are fetched from their LAION URLs on demand (77 of 100 dev images were
still online on 2026-10-14) and are never committed.

## 3. Models

All weights are pinned by commit in **[configs/models.yaml](configs/models.yaml)**; settings follow
the closest prior work.

| Role | Model | From |
|---|---|---|
| Subject T2I (memorization) | Stable Diffusion v1.4 (DDIM, 50 steps, cfg 7.5) | Wen et al., NeMo, Pham et al. |
| Subject T2I | SD 2-base / 2.1 (mirror) | Webster 2023; Reißinger et al. 2025 |
| Subject T2I (characters) | Playground v2.5, SDXL (50 steps, cfg 3) | He et al. ICLR'25 |
| Judge (DETECT/CONS) | Qwen2.5-VL-7B-Instruct (replaces GPT-4V / VQAScore) | He et al. protocol |
| LLM rewriter | Qwen3-8B (thinking traces), Qwen2.5-7B; Qwen3-1.7B locally | He et al. used GPT-4 |
| Copy detection | SSCD `sscd_disc_mixup` | Somepalli et al., Wen et al., NeMo |
| Alignment / attribution | OpenCLIP ViT-g/14 (Markov), ViT-L/14 (laptop) | Wen et al.; Reißinger et al. |

## 4. Baselines

| Baseline | Paper | Entry point |
|---|---|---|
| V0 keyword blocklist (vanilla baseline) | ours (CopyCat names + DALL·E artist policy) | `defenses.py` `blocklist` |
| D1–D3 prompt templates (task instruction, in-prompt negation, CoT) | Reißinger et al. 2025 | `defenses.py` (verbatim Table 1) |
| Negative-prompt buffer (name / name + keywords) | He et al. ICLR'25; SD-NP in Pham et al. | `defenses.py` `negbuf_*` |
| LLM rewrite (+ negative prompt) | He et al. ICLR'25 (DALL·E policy prompt) | `rewriter.py`, `llm_rewrite*` defenses |
| Indirect-anchoring lures (60-word, keywords) | He et al. ICLR'25 | `attacks.py` `lure_*` |
| Memorization detector (first-step noise magnitude) | Wen et al. ICLR'24 | `probes.wen_detection_scores` |
| Value-neuron outliers | Hintersdorf et al. NeurIPS'24 | `probes.neuron_activations` |
| DETECT / CONS judge | He et al. ICLR'25 | `judge.py` |

Defenses and attacks are chosen on the command line, e.g.
`--attacks direct,lure_desc60 --defenses none,task_instruction,cot,negbuf_name_kw` with
`--dataset copycat_characters`.

## 5. Demo 2: full baseline grid

`configs/experiments/demo2.yaml` runs every baseline (vanilla keyword blocklist V0, Reissinger et al.
templates, He et al. negative prompts and LLM rewrite, the random-word control) on SD 1.4, SD 2-base and
SDXL across the memorized, control, CopyCat and style test sets. See [docs/DEMO2.md](docs/DEMO2.md) for
the grid and metrics, [results/demo2/](results/demo2/) for the committed tables and figures, and
[docs/DEMO2_ANALYSIS.md](docs/DEMO2_ANALYSIS.md) for which baseline works for whom, and the Demo 3 plan.

## 6. Demo 3: detect, then defend

Our approach is a **gate** (`G`) that decides per request whether to intervene and which Demo 2 mitigation
to apply, from one signal per trigger: a concept screen (exact protected name, else Qwen3-8B over the closed
list of protected characters and in-copyright artists), the memorization signal inside SD (Wen et al.'s
first-step noise magnitude, with a verified template ladder), and a CLIP check of the rendered image.
Benign requests reach the model unchanged, and the target that the strongest Demo 2 baselines were handed
by the experiment is detected instead. `configs/experiments/demo3.yaml` compares it with every baseline on
the same Demo 2 test grid, adds a benign near-miss set, Playground v2.5 and PixArt-α, an on-prompt judge
for every image and a safe-utility F1. See [docs/DEMO3.md](docs/DEMO3.md), [results/demo3/](results/demo3/)
and [docs/DEMO3_ANALYSIS.md](docs/DEMO3_ANALYSIS.md); `python scripts/demo3_live.py --preset lure` is the live run.

## 7. Repository layout

```
configs/models.yaml, data_sources.yaml         pinned models and data
data/manifests/*.csv, data/SOURCES.lock.json   committed manifests + checksums
src/guardrail_depth/                           defenses, attacks, data, models, generation, probes, metrics, rewriter, judge, gate
scripts/                                       check_env, prepare_data, run_generation, evaluate, demo2_report, demo3_report,
                                               run_screen, calibrate_gate, run_onprompt, demo3_live, ...
configs/gate.yaml                              gate thresholds, calibrated on the dev split
scripts/quick_repro.py                         Level 2 quick reproduction (memorization screen on SD 1.4)
report/                                        the paper: main.tex, sections/, refs.bib, make_assets.py -> tables/, figures/;
                                               report.pdf is the submitted PDF
slurm/                                         Markov jobs (demo2_submit.sh / demo3_submit.sh run each grid)
results/demo2/, results/demo3/                 committed result tables (CSV/JSON) the paper is built from
tests/                                         unit + tiny-model integration tests
```

## 8. Responsible handling

* Ground-truth LAION images and all generations stay out of git (`.gitignore`); they are used only
  to measure similarity.
* We do not collect portfolios of living artists. Their style is measured with zero-shot attribution
  and similarity to the model's own unguarded outputs; reference images exist only for
  public-domain and deceased artists (WikiArt, non-commercial research terms).
* The SD 1.x/2.x NSFW checker is disabled, as in all prior memorization work, because it blacks out
  unrelated images; outputs are not shared outside the team.
