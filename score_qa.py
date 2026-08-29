#!/usr/bin/env python3
"""Score every clip in mixed/ with the plugin's own YAMNet path and save the raw
per-frame speech scores to scores/ (one .npy per clip).

This measures the real thing: it calls redaction.yamnet_speech.speech_scores from
the speech-redaction repo, the exact scoring the plugin runs in production. It is
the EXPENSIVE step and should run once. It saves scores and nothing else: no
thresholding, no gate. Sweep the gate later with evaluate_qa.py against these.

Existing .npy files are skipped, so a re-run is cheap and never re-scores.
"""

import glob
import os
import sys

import numpy as np
import soundfile as sf

SPEECH_REDACTION_REPO = os.path.expanduser("~/AI-Projects/speech-redaction")
sys.path.insert(0, SPEECH_REDACTION_REPO)

from redaction.yamnet_speech import speech_scores, YAMNET_TFLITE_PATH  # noqa: E402
from redaction.yamnet_speech import RedactionFailure  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
MIXED = os.path.join(BASE, "mixed")
SCORES = os.path.join(BASE, "scores")


def main():
    os.makedirs(SCORES, exist_ok=True)
    print(f"YAMNet model: {YAMNET_TFLITE_PATH}")
    if not YAMNET_TFLITE_PATH:
        sys.exit("YAMNet .tflite not found. Set BIRDNET_YAMNET_TFLITE or check "
                 f"{SPEECH_REDACTION_REPO}/models/yamnet.tflite exists.")

    wavs = sorted(glob.glob(os.path.join(MIXED, "*.wav")))
    if not wavs:
        sys.exit(f"no clips found in {MIXED}")
    print(f"scoring {len(wavs)} clips (skipping any already done) ...")

    done = skipped = 0
    for i, w in enumerate(wavs, 1):
        stem = os.path.splitext(os.path.basename(w))[0]
        out = os.path.join(SCORES, stem + ".npy")
        if os.path.exists(out):
            skipped += 1
            continue
        audio, sr = sf.read(w, dtype="float32", always_2d=False)
        try:
            scores = speech_scores(audio, sr)   # plugin's real path, default (CORE_SPEECH) classes
        except RedactionFailure as e:
            sys.exit(f"scoring failed on {os.path.basename(w)}: {e}\n"
                     "If this names ai_edge_litert, the runtime is not installed "
                     "here; run this script where LiteRT is available (the node).")
        np.save(out, np.asarray(scores, dtype=np.float32))
        done += 1
        if i % 20 == 0 or i == len(wavs):
            print(f"  {i}/{len(wavs)}")

    print(f"done: {done} scored, {skipped} already present -> {SCORES}")


if __name__ == "__main__":
    main()
