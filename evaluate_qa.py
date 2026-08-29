#!/usr/bin/env python3
"""Evaluate a RedactionGate parameter set against saved YAMNet scores + sidecars.

Fast: reads scores/ (from score_qa.py) and mixed/ sidecars, runs the gate, and
computes the numbers that matter. No model is loaded, so a gate-parameter sweep
runs in seconds instead of re-scoring.

Metrics:
  - Recall per SNR: fraction of ground-truth speech SAMPLES that fell inside a
    redaction window (sample-weighted), as a curve across the SNR levels.
  - Leaked speech (ms) per clip: ground-truth speech samples NOT covered by any
    window. The privacy number; reported mean and worst-case per SNR.
  - False-positive rate on the speech-free clips: fraction of each clip redacted
    when there was no speech. The ecology cost.
  - False-positive rate on the speech clips, OUTSIDE the ground-truth span.

Gate parameters are CLI args defaulting to the plugin's current values.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

SPEECH_REDACTION_REPO = os.path.expanduser("~/AI-Projects/speech-redaction")
sys.path.insert(0, SPEECH_REDACTION_REPO)

from redaction.redaction_gate import RedactionGate, RedactionGateFailure  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
MIXED = os.path.join(BASE, "mixed")
SCORES = os.path.join(BASE, "scores")


def parse_args():
    p = argparse.ArgumentParser(description="Sweep RedactionGate params against saved scores.")
    p.add_argument("--enter", type=float, default=0.25, help="enter threshold (default 0.25)")
    p.add_argument("--exit", type=float, default=0.15, help="exit threshold (default 0.15)")
    p.add_argument("--pre-roll", type=float, default=1.5, help="pre-roll seconds (default 1.5)")
    p.add_argument("--post-roll", type=float, default=0.75, help="post-roll seconds (default 0.75)")
    p.add_argument("--hangover", type=float, default=0.75, help="hangover seconds (default 0.75)")
    return p.parse_args()


def redacted_mask(scores, gate, n_samples, sr):
    """Boolean per-sample mask of what the gate would redact for these scores."""
    mask = np.zeros(n_samples, dtype=bool)
    try:
        windows = gate.get_redaction_windows(list(scores))
    except RedactionGateFailure:
        # empty scores -> fail closed (whole clip). Should not happen here.
        mask[:] = True
        return mask
    for s, e in windows:
        i0 = max(0, int(round(s * sr)))
        i1 = min(n_samples, int(round(e * sr)))
        if i0 < i1:
            mask[i0:i1] = True
    return mask


def main():
    args = parse_args()
    gate = RedactionGate(
        enter_threshold=args.enter, exit_threshold=args.exit,
        pre_roll_seconds=args.pre_roll, hangover_seconds=args.hangover,
        post_roll_seconds=args.post_roll,
    )  # frame_hop / frame_duration keep YAMNet's 0.48 / 0.96

    sidecars = sorted(glob.glob(os.path.join(MIXED, "*.json")))
    if not sidecars:
        sys.exit(f"no sidecars in {MIXED}")

    # per-SNR accumulators
    snr_gt = {}          # snr -> total ground-truth speech samples
    snr_cov = {}         # snr -> covered ground-truth speech samples
    snr_leak_ms = {}     # snr -> list of per-clip leaked ms
    # per-bed-category accumulators (so the rain finding is reproducible)
    bed_gt = {}          # bed -> total ground-truth speech samples
    bed_cov = {}         # bed -> covered ground-truth speech samples
    bed_leak_ms = {}     # bed -> list of per-clip leaked ms
    bed_fp_free = {}     # bed -> list of speech-free redacted fractions
    # false positive accumulators
    fp_free = []         # per speech-free clip: redacted fraction
    fp_out_num = 0       # speech clips: redacted samples outside the GT span
    fp_out_den = 0       # speech clips: total samples outside the GT span
    n_scored = n_missing = 0

    for sc in sidecars:
        j = json.load(open(sc))
        stem = os.path.splitext(os.path.basename(sc))[0]
        npy = os.path.join(SCORES, stem + ".npy")
        if not os.path.exists(npy):
            n_missing += 1
            continue
        n_scored += 1
        scores = np.load(npy)
        sr = j["sample_rate"]
        n = int(round(j["duration_s"] * sr))
        mask = redacted_mask(scores, gate, n, sr)

        if j["has_speech"]:
            g0, g1 = j["speech_start_sample"], j["speech_end_sample"]
            gt = g1 - g0
            cov = int(mask[g0:g1].sum())
            snr = j["snr_db"]
            snr_gt[snr] = snr_gt.get(snr, 0) + gt
            snr_cov[snr] = snr_cov.get(snr, 0) + cov
            snr_leak_ms.setdefault(snr, []).append((gt - cov) / sr * 1000.0)
            bed = j["bed_category"]
            bed_gt[bed] = bed_gt.get(bed, 0) + gt
            bed_cov[bed] = bed_cov.get(bed, 0) + cov
            bed_leak_ms.setdefault(bed, []).append((gt - cov) / sr * 1000.0)
            # FP outside the ground-truth span on speech clips
            redacted_total = int(mask.sum())
            fp_out_num += redacted_total - cov
            fp_out_den += n - gt
        else:
            frac = float(mask.sum()) / n
            fp_free.append(frac)
            bed_fp_free.setdefault(j["bed_category"], []).append(frac)

    # ── report ────────────────────────────────────────────────────────────────
    print(f"Gate: enter={args.enter} exit={args.exit} pre-roll={args.pre_roll} "
          f"post-roll={args.post_roll} hangover={args.hangover}")
    print(f"Scored clips found: {n_scored}"
          + (f"  ({n_missing} sidecars had no score file)" if n_missing else ""))
    print()

    snrs = sorted(snr_gt, reverse=True)
    print("Recall and leaked speech by SNR:")
    print(f"  {'SNR(dB)':>7}  {'recall%':>8}  {'leak ms/clip mean':>18}  {'leak ms worst':>14}")
    tot_gt = tot_cov = 0
    all_leak = []
    for snr in snrs:
        rec = 100.0 * snr_cov[snr] / snr_gt[snr] if snr_gt[snr] else 0.0
        leaks = snr_leak_ms[snr]
        print(f"  {snr:>7}  {rec:>8.1f}  {np.mean(leaks):>18.1f}  {max(leaks):>14.1f}")
        tot_gt += snr_gt[snr]; tot_cov += snr_cov[snr]; all_leak += leaks
    overall_rec = 100.0 * tot_cov / tot_gt if tot_gt else 0.0
    print(f"  overall recall {overall_rec:.1f}%  |  mean leak {np.mean(all_leak):.1f} ms/clip  "
          f"|  worst clip {max(all_leak):.1f} ms")
    print()

    print("Recall, leaked speech, and speech-free FP by bed category:")
    print(f"  {'bed':>15}  {'recall%':>8}  {'leak ms mean':>13}  {'leak ms worst':>14}  {'free-FP%':>9}")
    for bed in sorted(bed_gt):
        rec = 100.0 * bed_cov[bed] / bed_gt[bed] if bed_gt[bed] else 0.0
        leaks = bed_leak_ms[bed]
        free = bed_fp_free.get(bed, [])
        free_s = f"{100 * np.mean(free):.2f}" if free else "n/a"
        print(f"  {bed:>15}  {rec:>8.1f}  {np.mean(leaks):>13.1f}  {max(leaks):>14.1f}  {free_s:>9}")
    print()

    print("False positives (audio redacted where there is no speech):")
    if fp_free:
        print(f"  speech-free clips ({len(fp_free)}): mean {100*np.mean(fp_free):.1f}% of clip redacted "
              f"(worst {100*max(fp_free):.1f}%)")
    if fp_out_den:
        print(f"  speech clips, outside the speech span: "
              f"{100.0*fp_out_num/fp_out_den:.1f}% of non-speech samples redacted")


if __name__ == "__main__":
    main()
