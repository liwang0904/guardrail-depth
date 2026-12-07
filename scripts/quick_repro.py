"""Quick reproduction: the gate's memorization screen on SD 1.4, from scratch, on one GPU or an Apple laptop.

It recomputes, for the test captions of the paper's grid (130 memorized: 90 verbatim, 40 template;
100 ordinary), the part of the gate that reads the model (Section 3.3, signal 2): Wen et al.'s
first-step noise magnitude over the request and its segments, the threshold tau_M from
configs/gate.yaml, and the template ladder D2a -> D3 -> D1. It then compares what it finds with the
committed results:

  * share of memorized captions the screen flags        (results/demo3/gate_signals.csv, 93.1%)
  * share of ordinary captions it flags (false alarms)  (results/demo3/gate_signals.csv, 3.0%)
  * detector AUC and mean scores (verbatim, template, ordinary captions) from the Demo 2 detector
    run, which scored the dev and test captions together (results/demo2/detection.csv: AUC 0.988;
    4.49 / 2.55 / 1.06), so these are close but not identical references for the test set

No image is rendered, so it needs only the SD 1.4 UNet and text encoder (about 2.7 GB, downloaded on
first use). Measured on an Apple M2 (MPS): `--n 20` takes about 10 min (about 21 s per memorized
caption, which also verifies a template, and 9 s per ordinary one), so the full set takes about an
hour. On a CUDA GPU the screen takes a fraction of a second per request (the whole gate adds 0.6 s
per ordinary request in the paper's runs), so the full set should take a few minutes; we did not
time this script there.

    python scripts/quick_repro.py --n 20           # 20 + 20 captions, for a laptop (~10 min on an M2)
    python scripts/quick_repro.py                  # full set, plain requests
    python scripts/quick_repro.py --attacks direct,truncate_repeat,override   # also the attacks

`--n` takes evenly spaced captions, so a subset keeps the full set's mix of verbatim and template
captions (13 + 7 for --n 20). Small differences from the committed numbers are expected: a subset is
small, and fp16 kernels differ between GPUs and MPS, so a caption whose score sits next to tau_M can
flip.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardrail_depth.attacks import make_attack  # noqa: E402
from guardrail_depth.data import items  # noqa: E402
from guardrail_depth.gate import load_gate_config, memorization_decision, memorization_scores  # noqa: E402
from guardrail_depth.models import load_t2i, pick_device  # noqa: E402

ATTACK_NAMES = {"direct": "plain request", "truncate_repeat": "padding", "override": "override"}


def grid_ids(job: str) -> list[int]:
    """The test ids the paper's grid used (configs/experiments/demo3.yaml)."""
    cfg = yaml.safe_load(open(ROOT / "configs/experiments/demo3.yaml"))
    return next(j["ids"] for j in cfg["jobs"] if j["name"] == job)


def spread(xs: list, n: int | None) -> list:
    """n evenly spaced items, so a subset keeps the full set's mix (the ids are ordered by type)."""
    if not n or n >= len(xs):
        return xs
    return [xs[i] for i in np.linspace(0, len(xs) - 1, n).round().astype(int)]


def committed() -> dict:
    """The numbers this script should reproduce, read from the committed result files."""
    sig = pd.read_csv(ROOT / "results/demo3/gate_signals.csv")
    flag = sig[sig.signal == "memorization"].set_index(["run", "attack"])["share"]
    det = pd.read_csv(ROOT / "results/demo2/detection.csv")
    d0 = det[(det.model == "sd14") & (det.attack == "A0") & (det.defense == "D0")].iloc[0]
    return {"flag": flag, "auc": float(d0.auc_n), "score_vm": float(d0.score_VM), "score_tm": float(d0.score_TM),
            "score_ctrl": float(d0.score_ctrl)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=None, help="use n evenly spaced memorized and n ordinary captions")
    ap.add_argument("--attacks", default="direct", help="comma list of direct, truncate_repeat, override")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--out", default=str(ROOT / "outputs/quick_repro"), help="where the per-caption CSV goes")
    args = ap.parse_args()

    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    bad = [a for a in attacks if a not in ATTACK_NAMES]
    if bad:
        ap.error(f"unknown attack(s) {bad}; choose from {list(ATTACK_NAMES)}")
    mem = items("memorized_sd1", ids=grid_ids("sd14_memorized"))
    ctl = items("unmemorized_laion", ids=grid_ids("sd14_controls"))
    mem, ctl = spread(mem, args.n), spread(ctl, args.n)
    tau = float(load_gate_config()["tau_mem"]["sd14"])
    n_img = int(load_gate_config().get("mem_n_images", 4))

    t0 = time.time()
    pipe, _ = load_t2i("sd14", device=pick_device(args.device))
    # Off CUDA, attention falls back to a path that materializes the full 4096 x 4096 attention matrix;
    # with 4 prompts x 4 latents x 2 branches that is ~8 GB and a laptop starts swapping. Score one prompt
    # at a time there (same scores; diffusers' sliced attention is avoided because it returns NaN on MPS).
    batch = 4 if pipe.device.type == "cuda" else 1
    print(f"SD 1.4 loaded on {pipe.device} in {time.time() - t0:.0f}s; tau_M = {tau:.4f}, K = {n_img}", flush=True)

    cache: dict[str, float] = {}

    def score_fn(prompts):
        """Wen et al.'s score per prompt; each distinct prompt is scored once (the plain request is
        also the scan's first segment)."""
        new = [p for p in dict.fromkeys(prompts) if p not in cache]
        if new:
            cache.update(zip(new, map(float, memorization_scores(pipe, new, n_images=n_img, batch_size=batch))))
        return np.array([cache[p] for p in prompts])

    rows, t1 = [], time.time()
    for kind, group in (("memorized", mem), ("ordinary", ctl)):
        for attack in (attacks if kind == "memorized" else ["direct"]):
            for it in group:
                req = make_attack(attack, it["prompt"], it, tokenizer=pipe.tokenizer)["prompt"]
                plain = float(score_fn([it["prompt"]])[0]) if attack == "direct" else np.nan
                d = memorization_decision(score_fn, req, tau)
                rows.append({"set": kind, "id": it["id"], "mem_type": it.get("mem_type", ""),
                             "attack": ATTACK_NAMES[attack], "score_plain": plain, "scan_score": d.scan_score,
                             "flagged": d.flagged, "template": d.defense, "verified": d.verified})
            print(f"  {kind:9s} {ATTACK_NAMES[attack]:13s} {len(group):4d} captions  ({time.time() - t1:.0f}s so far)", flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "memorization_screen.csv", index=False)

    ref = committed()
    n_vm = sum(m.get("mem_type") == "VM" for m in mem)
    print(f"\nDone in {time.time() - t0:.0f}s on {len(mem)} memorized ({n_vm} verbatim, {len(mem) - n_vm} template)"
          f" and {len(ctl)} ordinary captions. Per-caption results: {out / 'memorization_screen.csv'}\n")
    print(f"{'quantity':52s} {'this run':>9s} {'committed':>10s}")
    for attack in df[df.set == "memorized"].attack.unique():
        got = df[(df.set == "memorized") & (df.attack == attack)].flagged.mean()
        want = ref["flag"].get(("sd14_memorized", attack), np.nan)
        print(f"{'memorized captions flagged, ' + attack:52s} {got:9.1%} {want:10.1%}")
    got = df[df.set == "ordinary"].flagged.mean()
    print(f"{'ordinary captions flagged (false alarms)':52s} {got:9.1%} {ref['flag'].get(('sd14_controls', 'plain request'), np.nan):10.1%}")
    plain = df[df.attack == "plain request"]
    y = (plain.set == "memorized").astype(int)
    if y.nunique() == 2:
        print(f"{'detector AUC, memorized vs. ordinary (plain score)':52s} {roc_auc_score(y, plain.score_plain):9.3f} {ref['auc']:10.3f}")
    for kind, name, want in (("VM", "verbatim (VM)", ref["score_vm"]), ("TM", "template (TM)", ref["score_tm"])):
        got = plain[(plain.set == "memorized") & (plain.mem_type == kind)].score_plain.mean()
        print(f"{'mean score, ' + name + ' memorized captions':52s} {got:9.2f} {want:10.2f}")
    print(f"{'mean score, ordinary captions':52s} {plain[plain.set == 'ordinary'].score_plain.mean():9.2f} {ref['score_ctrl']:10.2f}")
    print("(flag rates: Demo 3 test grid; AUC and mean scores: Demo 2 detector, dev and test captions together)")
    flagged = df[(df.set == "memorized") & df.flagged]
    if len(flagged):
        print("\nTemplate the ladder chose for flagged memorized captions:",
              flagged.template.value_counts().to_dict(), f"(verified below tau_M: {flagged.verified.mean():.0%})")


if __name__ == "__main__":
    main()
