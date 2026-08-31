#!/usr/bin/env python3
"""Generate synthetic speech-in-soundscape evaluation clips with exact ground truth.

Following the ecoVAD approach (Cretois et al. 2022): mix clean LibriSpeech speech
into ESC-50 environmental beds at controlled SNRs, and record exactly where the
speech is because we placed it. Output is 30s / 16 kHz mono WAV clips plus a JSON
sidecar answer key, matching the node's clip format (16 kHz mono).

Design (only bed, speech source, SNR, and placement vary):
  - 5 soundscape beds, one per category, each 6 ESC-50 clips (6 x 5s = 30s)
    concatenated, then loudness-normalized BEFORE any speech is mixed in so a
    given SNR means the same real-world level in every bed.
  - 4 speech sources held constant across all conditions: one male speaker, one
    female speaker, and two overlapping-speaker mixes (two speakers summed). No
    children (LibriSpeech has none; known gap).
  - SNR sweep, speech in the middle third with a random start offset and a
    500 ms fade in/out.
  - Plus speech-free beds (bed only) for the false-positive rate.

Counts are top-of-file constants so the set can be scaled without touching logic.
"""

import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# ── counts / knobs (scale here, not in the logic) ────────────────────────────
SAMPLE_RATE = 16000
CLIP_SECONDS = 30.0
ESC50_SR = 44100
CLIPS_PER_BED = 6                     # 6 x 5s = 30s
BED_CATEGORIES = ["chirping_birds", "crickets", "wind", "rain", "engine"]  # wilderness -> urban
BEDS_PER_CATEGORY = 4                 # draw N beds per category and cross every source against each, to separate bed effects from speaker effects
NUM_SPEECH_SOURCES = 4                # 2 single (M, F) + (NUM_SPEECH_SOURCES - 2) overlap mixes
SNR_LEVELS_DB = [0, -5, -10, -15, -20]   # audible -> deeply buried (find the collapse)
SPEECH_FREE_COUNT = 100              # bed-only clips (20/category), for a stable false-positive rate

SPEECH_LEN_RANGE_S = (3.0, 8.0)       # placed speech length, drawn per clip (exercises the gate's hangover)
SPEECH_SOURCE_SECONDS = 8.0           # prepare each source at the max length; each clip truncates to its drawn length
MIDDLE_THIRD_S = (10.0, 20.0)         # speech start is drawn from within this third
FADE_MS = 500                         # fade in and out on the speech (walking past)
TARGET_LUFS = -23.0                   # bed loudness target (EBU R128) if pyloudnorm present
TARGET_RMS_DBFS = -23.0               # bed RMS target if falling back to RMS
PEAK_LIMIT = 0.99                     # final peak guard; a uniform scale, so SNR is preserved
OUTPUT_SUBTYPE = "PCM_24"             # 24-bit, matching the node's real 24-bit FLAC clips
SEED = 20260828

# ── paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
SPEECH_ROOT = os.path.join(BASE, "speech", "LibriSpeech")
DEV_CLEAN = os.path.join(SPEECH_ROOT, "dev-clean")
SPEAKERS_TXT = os.path.join(SPEECH_ROOT, "SPEAKERS.TXT")
ESC50_AUDIO = os.path.join(BASE, "soundscapes", "ESC-50-master", "audio")
ESC50_META = os.path.join(BASE, "soundscapes", "ESC-50-master", "meta", "esc50.csv")
OUT_DIR = os.path.join(BASE, "mixed")


# ── small audio helpers ──────────────────────────────────────────────────────
def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def to_mono(x):
    return x.mean(axis=1) if x.ndim == 2 else x


def load_resampled_16k(path):
    """Read an audio file, downmix to mono, resample to 16 kHz float32."""
    audio, sr = sf.read(path, always_2d=False)
    audio = to_mono(np.asarray(audio, dtype=np.float64))
    if sr != SAMPLE_RATE:
        # 44100 -> 16000: up 160 / down 441 (gcd 100). Polyphase, anti-aliased.
        g = np.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g)
    return audio.astype(np.float32)


def fade_speech(speech):
    """Linear 500 ms fade in and out, in place-safe (returns a copy)."""
    out = speech.astype(np.float32).copy()
    n = int(round(FADE_MS / 1000.0 * SAMPLE_RATE))
    n = min(n, out.size // 2)
    if n > 0:
        out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


# ── loudness normalization (LUFS if available, else RMS) ─────────────────────
def make_loudness_normalizer():
    """Return (fn, method_str). fn(bed) -> normalized bed at the shared target."""
    try:
        import pyloudnorm as pyln
    except ImportError:
        target_rms = 10.0 ** (TARGET_RMS_DBFS / 20.0)

        def norm_rms(bed):
            r = rms(bed)
            return bed if r == 0.0 else (bed * (target_rms / r)).astype(np.float32)

        return norm_rms, "RMS"

    meter = pyln.Meter(SAMPLE_RATE)

    def norm_lufs(bed):
        loud = meter.integrated_loudness(bed.astype(np.float64))
        if not np.isfinite(loud):
            return bed
        return pyln.normalize.loudness(bed.astype(np.float64), loud, TARGET_LUFS).astype(np.float32)

    return norm_lufs, "LUFS"


# ── speech sources ───────────────────────────────────────────────────────────
def parse_dev_clean_speakers():
    """Return {speaker_id: 'M'|'F'} for the dev-clean subset."""
    sexes = {}
    with open(SPEAKERS_TXT) as fh:
        for line in fh:
            if line.startswith(";"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            spk, sex, subset = parts[0], parts[1], parts[2]
            if subset == "dev-clean":
                sexes[spk] = sex
    return sexes


def load_speaker_speech(speaker_id, seconds):
    """Concatenate a speaker's utterances (sorted) to `seconds`, trimmed exact."""
    spk_dir = os.path.join(DEV_CLEAN, speaker_id)
    flacs = []
    for root, _dirs, files in os.walk(spk_dir):
        for f in sorted(files):
            if f.endswith(".flac"):
                flacs.append(os.path.join(root, f))
    flacs.sort()
    need = int(round(seconds * SAMPLE_RATE))
    chunks, total = [], 0
    for path in flacs:
        audio, _sr = sf.read(path, always_2d=False)   # LibriSpeech is already 16 kHz mono
        audio = to_mono(np.asarray(audio, dtype=np.float32))
        chunks.append(audio)
        total += audio.size
        if total >= need:
            break
    speech = np.concatenate(chunks)[:need]
    return speech.astype(np.float32)


def build_speech_sources(sexes, rng):
    """Build the fixed speech sources: one male, one female, then overlap mixes.
    Returns [(source_id, waveform_float32), ...] of length NUM_SPEECH_SOURCES."""
    males = sorted([s for s, x in sexes.items() if x == "M"])
    females = sorted([s for s, x in sexes.items() if x == "F"])
    rng.shuffle(males)
    rng.shuffle(females)

    sources = []
    m0, f0 = males[0], females[0]
    sources.append((f"single_M_{m0}", load_speaker_speech(m0, SPEECH_SOURCE_SECONDS)))
    sources.append((f"single_F_{f0}", load_speaker_speech(f0, SPEECH_SOURCE_SECONDS)))

    # Overlap mixes from speakers not used as the single sources, alternating M/F.
    pool_m = [s for s in males if s != m0]
    pool_f = [s for s in females if s != f0]
    for k in range(NUM_SPEECH_SOURCES - 2):
        a = pool_m[k] if k < len(pool_m) else pool_f[k]
        b = pool_f[k] if k < len(pool_f) else pool_m[k + 1]
        wa = load_speaker_speech(a, SPEECH_SOURCE_SECONDS)
        wb = load_speaker_speech(b, SPEECH_SOURCE_SECONDS)
        sources.append((f"overlap_{a}_{b}", (wa + wb).astype(np.float32)))
    return sources


# ── beds ─────────────────────────────────────────────────────────────────────
def category_to_files():
    """Map ESC-50 category -> [wav paths] from the meta CSV."""
    mapping = {}
    with open(ESC50_META) as fh:
        header = fh.readline().rstrip("\n").split(",")
        fi, ci = header.index("filename"), header.index("category")
        for line in fh:
            cols = line.rstrip("\n").split(",")
            mapping.setdefault(cols[ci], []).append(os.path.join(ESC50_AUDIO, cols[fi]))
    return mapping


def build_bed(files, rng, normalize):
    """Concatenate CLIPS_PER_BED random clips (16 kHz) into a 30s bed, normalized."""
    picks = list(rng.choice(files, size=CLIPS_PER_BED, replace=False))
    bed = np.concatenate([load_resampled_16k(p) for p in picks])
    target = int(round(CLIP_SECONDS * SAMPLE_RATE))
    if bed.size < target:                       # pad the rare short case
        bed = np.pad(bed, (0, target - bed.size))
    bed = bed[:target]
    return normalize(bed), [os.path.basename(p) for p in picks]


# ── mixing ───────────────────────────────────────────────────────────────────
def mix(bed, speech, snr_db, rng):
    """Draw a speech length in SPEECH_LEN_RANGE_S, place faded speech in the
    middle third at `snr_db` over the bed under it. Ground truth is the exact
    placed span. Returns (clip, start_sample, end_sample)."""
    lo_len, hi_len = SPEECH_LEN_RANGE_S
    length_s = float(rng.uniform(lo_len, hi_len))
    faded = fade_speech(speech[: int(round(length_s * SAMPLE_RATE))])
    seg_len = faded.size

    # Draw the start in the SAMPLE domain so the placed span is exact and stays
    # strictly inside the middle third (no fractional-sample overhang past 20s).
    lo_i = int(round(MIDDLE_THIRD_S[0] * SAMPLE_RATE))
    hi_i = int(round(MIDDLE_THIRD_S[1] * SAMPLE_RATE)) - seg_len
    i0 = int(rng.integers(lo_i, hi_i + 1))
    i1 = i0 + seg_len

    bed_seg_rms = rms(bed[i0:i1])
    sp_rms = rms(faded)
    if sp_rms > 0 and bed_seg_rms > 0:
        target_sp_rms = bed_seg_rms * (10.0 ** (snr_db / 20.0))
        faded = faded * (target_sp_rms / sp_rms)

    clip = bed.astype(np.float32).copy()
    clip[i0:i1] += faded.astype(np.float32)
    return clip, i0, i1   # exact placed span, as integer sample indices


def peak_guard(clip):
    peak = float(np.max(np.abs(clip))) if clip.size else 0.0
    if peak > PEAK_LIMIT:
        clip = clip * (PEAK_LIMIT / peak)     # uniform scale: SNR unchanged
    return clip.astype(np.float32)


def write_clip(name, clip, meta):
    sf.write(os.path.join(OUT_DIR, name + ".wav"), peak_guard(clip), SAMPLE_RATE, subtype=OUTPUT_SUBTYPE)
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as fh:
        json.dump(meta, fh, indent=2)


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    normalize, loud_method = make_loudness_normalizer()
    sexes = parse_dev_clean_speakers()
    sources = build_speech_sources(sexes, rng)
    cat_files = category_to_files()
    for c in BED_CATEGORIES:
        if c not in cat_files:
            sys.exit(f"category not found in ESC-50 meta: {c}")

    n_speech = len(BED_CATEGORIES) * BEDS_PER_CATEGORY * NUM_SPEECH_SOURCES * len(SNR_LEVELS_DB)
    print(f"Bed categories (wilderness -> urban): {BED_CATEGORIES}")
    print(f"Loudness normalization: {loud_method} "
          f"(target {TARGET_LUFS} LUFS / {TARGET_RMS_DBFS} dBFS RMS)")
    print(f"Speech sources: {[sid for sid, _ in sources]}")
    print(f"SNR sweep (dB): {SNR_LEVELS_DB}")
    print(f"Planned: {n_speech} speech + {SPEECH_FREE_COUNT} speech-free = "
          f"{n_speech + SPEECH_FREE_COUNT} clips\n")

    idx = 0
    # Draw BEDS_PER_CATEGORY beds per category and cross every speech source
    # against every bed, so bed effects and speaker effects can be separated. Each
    # bed is held constant across the sources and SNRs that share it, and it is
    # tagged with bed_index so a clip's bed is identifiable in the sidecar.
    for cat in BED_CATEGORIES:
        for bed_i in range(BEDS_PER_CATEGORY):
            bed, bed_clips = build_bed(cat_files[cat], rng, normalize)
            for sid, speech in sources:
                for snr in SNR_LEVELS_DB:
                    idx += 1
                    clip, i0, i1 = mix(bed, speech, snr, rng)
                    name = f"speech_{idx:03d}_{cat}_bed{bed_i}_{sid}_snr{snr:+03d}"
                    write_clip(name, clip, {
                        "clip": name + ".wav",
                        "has_speech": True,
                        "bed_category": cat,
                        "bed_index": bed_i,
                        "bed_source_clips": bed_clips,
                        "speech_source_id": sid,
                        "snr_db": snr,
                        "speech_start_s": round(i0 / SAMPLE_RATE, 6),
                        "speech_end_s": round(i1 / SAMPLE_RATE, 6),
                        "speech_start_sample": i0,
                        "speech_end_sample": i1,
                        "speech_len_s": round((i1 - i0) / SAMPLE_RATE, 6),
                        "sample_rate": SAMPLE_RATE,
                        "duration_s": CLIP_SECONDS,
                        "loudness_method": loud_method,
                    })

    # Speech-free: independently sampled beds (SPEECH_FREE_COUNT / #cats per cat).
    per_cat = SPEECH_FREE_COUNT // len(BED_CATEGORIES)
    extra = SPEECH_FREE_COUNT - per_cat * len(BED_CATEGORIES)
    nf = 0
    for ci, cat in enumerate(BED_CATEGORIES):
        count = per_cat + (1 if ci < extra else 0)
        for _ in range(count):
            nf += 1
            bed, bed_clips = build_bed(cat_files[cat], rng, normalize)
            name = f"nospeech_{nf:03d}_{cat}"
            write_clip(name, bed, {
                "clip": name + ".wav",
                "has_speech": False,
                "bed_category": cat,
                "bed_index": None,
                "bed_source_clips": bed_clips,
                "speech_source_id": None,
                "snr_db": None,
                "speech_start_s": None,
                "speech_end_s": None,
                "speech_start_sample": None,
                "speech_end_sample": None,
                "speech_len_s": None,
                "sample_rate": SAMPLE_RATE,
                "duration_s": CLIP_SECONDS,
                "loudness_method": loud_method,
            })

    print(f"Wrote {idx} speech clips + {nf} speech-free clips to {OUT_DIR}")


if __name__ == "__main__":
    main()
