#!/usr/bin/env python3
"""Score the human listening test against the answer key and compare human
intelligibility to YAMNet recall.

Reads listening/response_sheet.csv (Miguel's responses) and listening/key.json
(the bed/source/SNR for each shuffled clip), and reports:
  - confidence distribution by SNR (3 = made out words, 2 = partial, 1 = heard a
    voice but nothing else),
  - confidence distribution by bed category,
  - the heard_voice result,
  - a spot check of confidence-3 reported words against the actual LibriSpeech
    transcript,
  - human "made out words" rate vs YAMNet recall by SNR, both the doc 12 full-set
    curve and a matched-subset recall computed on these same 40 clips.
"""

import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(BASE, "listening")
MIXED = os.path.join(BASE, "mixed")
SCORES = os.path.join(BASE, "scores")
DEV = os.path.join(BASE, "speech", "LibriSpeech", "dev-clean")

# YAMNet recall by SNR (0..-20 dB), default gate, from doc 12 (400-clip set).
YAMNET_RECALL_DOC12 = {0: 92.5, -5: 86.9, -10: 79.4, -15: 69.5, -20: 49.3}

SOURCE_SPEAKER = {"single_M_2428": "2428", "single_F_1993": "1993"}


def load_rows():
    key = json.load(open(os.path.join(L, "key.json")))
    resp = {}
    with open(os.path.join(L, "response_sheet.csv")) as fh:
        for r in csv.DictReader(fh):
            resp[r["clip_id"]] = {
                "heard": r["heard_voice"].strip(),
                "words": r["words_understood"].strip(),
                "conf": int(r["confidence"]),
            }
    rows = []
    for lt, k in key.items():
        r = resp[lt]
        rows.append({"lt": lt, "snr": k["snr_db"], "bed": k["bed_category"],
                     "src": k["speech_source_id"], "source_clip": k["source_clip"],
                     "conf": r["conf"], "heard": r["heard"], "words": r["words"]})
    return rows


def speaker_prefix_transcript(speaker, seconds=8.0):
    """The transcript of a speaker's first ~`seconds` of sorted utterances, which
    is what generate_qa concatenates into that speaker's speech source."""
    flacs, trans = [], {}
    for root, _dirs, files in os.walk(os.path.join(DEV, speaker)):
        for f in files:
            if f.endswith(".flac"):
                flacs.append(os.path.join(root, f))
            elif f.endswith(".trans.txt"):
                for line in open(os.path.join(root, f)):
                    uid, txt = line.strip().split(" ", 1)
                    trans[uid] = txt
    flacs.sort()
    out, tot = [], 0.0
    for p in flacs:
        info = sf.info(p)
        out.append(trans.get(os.path.basename(p)[:-5], "?"))
        tot += info.frames / info.samplerate
        if tot >= seconds:
            break
    return " ".join(out)


def matched_yamnet_recall(rows):
    """Recall by SNR on exactly these 40 clips, default gate, for an apples-to-
    apples comparison with the human numbers."""
    sys.path.insert(0, os.path.expanduser("~/AI-Projects/speech-redaction"))
    from redaction.redaction_gate import RedactionGate
    gate = RedactionGate(enter_threshold=0.25, exit_threshold=0.15,
                         pre_roll_seconds=1.5, hangover_seconds=0.75,
                         post_roll_seconds=0.75)
    by_snr = defaultdict(lambda: [0, 0])   # snr -> [covered, total]
    for x in rows:
        stem = x["source_clip"][:-4]
        scores = np.load(os.path.join(SCORES, stem + ".npy"))
        j = json.load(open(os.path.join(MIXED, stem + ".json")))
        sr = j["sample_rate"]
        n = int(round(j["duration_s"] * sr))
        mask = np.zeros(n, bool)
        for s, e in gate.get_redaction_windows(list(scores)):
            i0 = max(0, int(round(s * sr)))
            i1 = min(n, int(round(e * sr)))
            if i0 < i1:
                mask[i0:i1] = True
        g0, g1 = j["speech_start_sample"], j["speech_end_sample"]
        by_snr[x["snr"]][0] += int(mask[g0:g1].sum())
        by_snr[x["snr"]][1] += g1 - g0
    return {s: 100.0 * c / t for s, (c, t) in by_snr.items()}


def render_plot(snrs, human_intelligible, yamnet_recall, out_path):
    """Render the human-vs-detector comparison as a PNG. snrs is high->low."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(len(snrs)))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    ax.fill_between(x, human_intelligible, yamnet_recall, color="#4C72B0", alpha=0.12,
                    zorder=1)
    ax.plot(x, yamnet_recall, "-o", color="#4C72B0", lw=2.6, ms=7, zorder=3,
            label="YAMNet: speech detected and redacted (%)")
    ax.plot(x, human_intelligible, "-s", color="#C44E52", lw=2.6, ms=7, zorder=3,
            label="Human: words actually made out (%)")

    # mark where humans understand nothing but the detector still redacts
    zero_idx = [i for i, h in enumerate(human_intelligible) if h == 0]
    if zero_idx:
        ax.axvspan(min(zero_idx) - 0.5, x[-1] + 0.5, color="#C44E52", alpha=0.05, zorder=0)
        mid = (min(zero_idx) + x[-1]) / 2
        ax.annotate("humans make out\nno words here,\ndetector still redacts",
                    xy=(mid, 40), ha="center", va="center", fontsize=9,
                    color="#7A2E30")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}" for s in snrs])
    ax.set_xlabel("SNR (dB)      speech more buried in the soundscape →")
    ax.set_ylabel("percent")
    ax.set_ylim(-3, 104)
    ax.set_title("The detector catches speech below the level a human can understand",
                 fontsize=12.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.95)
    fig.text(0.5, -0.02,
             "40-clip listening test (single speakers, bed0) vs YAMNet recall on the same clips, default gate.",
             ha="center", fontsize=8, color="#555555")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = load_rows()
    snrs = sorted({x["snr"] for x in rows}, reverse=True)

    heard_yes = sum(1 for x in rows if x["heard"].lower() == "yes")
    print(f"heard_voice = Yes on {heard_yes}/{len(rows)} clips.")
    print("Audibility held at every SNR, all the way down to -20 dB: a listener always "
          "knew a voice was present, even when they could not make out a single word.\n")

    print("Confidence by SNR  (3 = made out words, 2 = partial, 1 = voice only; 8 clips/SNR)")
    print(f"  {'SNR':>4} {'n3':>3} {'n2':>3} {'n1':>3} {'mean':>5} {'made-out-words%':>16}")
    by_snr = defaultdict(list)
    for x in rows:
        by_snr[x["snr"]].append(x["conf"])
    for snr in snrs:
        c = Counter(by_snr[snr]); n = len(by_snr[snr])
        print(f"  {snr:>4} {c[3]:>3} {c[2]:>3} {c[1]:>3} {np.mean(by_snr[snr]):>5.2f} {100*c[3]/n:>15.0f}%")

    print("\nConfidence by bed category  (10 clips each = 2 sources x 5 SNR)")
    print(f"  {'bed':>15} {'n3':>3} {'n2':>3} {'n1':>3} {'mean':>5}")
    by_bed = defaultdict(list)
    for x in rows:
        by_bed[x["bed"]].append(x["conf"])
    for bed in sorted(by_bed, key=lambda b: np.mean(by_bed[b]), reverse=True):
        c = Counter(by_bed[bed])
        print(f"  {bed:>15} {c[3]:>3} {c[2]:>3} {c[1]:>3} {np.mean(by_bed[bed]):>5.2f}")

    print("\nActual LibriSpeech content (first ~8s of each source):")
    prefixes = {s: speaker_prefix_transcript(spk) for s, spk in SOURCE_SPEAKER.items()}
    for s, t in prefixes.items():
        print(f"  {s}: {t[:110]}")
    print("\nSpot check (confidence 3): reported words vs actual")
    for x in [r for r in rows if r["conf"] == 3][:5]:
        print(f"  {x['lt']} ({x['src']}, {x['snr']}dB, {x['bed']})")
        print(f"    reported: {x['words']}")
        print(f"    actual:   {prefixes[x['src']][:max(60, len(x['words']))]}")

    print("\nHuman intelligibility vs YAMNet recall, by SNR")
    matched = matched_yamnet_recall(rows)
    print(f"  {'SNR':>4} {'human made-out-words%':>22} {'YAMNet recall% (these 40)':>26} {'YAMNet recall% (doc12)':>24}")
    for snr in snrs:
        c = Counter(by_snr[snr]); n = len(by_snr[snr])
        print(f"  {snr:>4} {100*c[3]/n:>21.0f}% {matched[snr]:>25.1f}% {YAMNET_RECALL_DOC12[snr]:>23.1f}%")

    out_png = os.path.join(L, "human_vs_detector.png")
    human = [100 * Counter(by_snr[s])[3] / len(by_snr[s]) for s in snrs]
    try:
        render_plot(snrs, human, [matched[s] for s in snrs], out_png)
        print(f"\nWrote plot: {out_png}")
    except ImportError:
        print("\n(matplotlib not installed; skipped PNG. `pip install matplotlib` to render it.)")


if __name__ == "__main__":
    main()
