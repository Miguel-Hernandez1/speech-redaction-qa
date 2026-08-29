# speech-redaction-qa

The evaluation set for the [speech-redaction](https://github.com/Miguel-Hernandez1/speech-redaction)
Sage plugin. It's a set of synthetic clips where the speech is placed at known
times, so the ground truth is exact, and it's used to measure the detector's
recall, how much speech it leaks, and its false-positive rate.

Each clip is a soundscape (from ESC-50) with clean speech (from LibriSpeech)
mixed in at a controlled signal-to-noise ratio. Because we place the speech
ourselves, we know exactly which samples are speech and which aren't, which is
what makes it possible to measure leaked speech down to the sample.

The results from this set are written up in
[docs/12-evaluation-recall-and-leak.md](https://github.com/Miguel-Hernandez1/project-sage-notes/blob/main/docs/12-evaluation-recall-and-leak.md).

## How it works: two stages

Scoring the model is slow and applying the gate is fast, so the two are split
into separate scripts and the scores are saved to disk in between.

- `score_qa.py` runs YAMNet over every clip once and saves the raw per-frame
  speech scores to `scores/`. It uses the plugin's own scoring path
  (`redaction.yamnet_speech.speech_scores`), so it measures the real thing, not
  a reimplementation. It saves the scores and nothing else: no threshold, no
  gate.
- `evaluate_qa.py` reads those saved scores plus the sidecars, applies the
  `RedactionGate` with a given set of parameters, and computes the metrics.

The point of the split is that sweeping gate parameters is a re-run of
`evaluate_qa.py` against the saved scores, which takes seconds, instead of
re-running the model every time. You score once and evaluate as many gate
settings as you want.

## Setup

### Dependencies

    pip install numpy soundfile scipy pyloudnorm ai-edge-litert

`generate_qa.py` needs numpy, soundfile, scipy, and pyloudnorm (it falls back to
RMS normalization if pyloudnorm isn't installed). `score_qa.py` needs
ai-edge-litert to run the YAMNet model. `evaluate_qa.py` needs only numpy.

Scoring and evaluating both import from the speech-redaction plugin, so clone it
where the scripts expect it, at `~/AI-Projects/speech-redaction`. That repo also
carries the YAMNet `.tflite` model, so cloning it is all you need for the model:

    git clone https://github.com/Miguel-Hernandez1/speech-redaction ~/AI-Projects/speech-redaction

### Data

The audio corpora aren't checked in (they're gitignored). Download them into the
paths the scripts expect.

LibriSpeech dev-clean, from OpenSLR, into `speech/`:

    mkdir -p speech
    curl -L https://www.openslr.org/resources/12/dev-clean.tar.gz | tar xz -C speech

That gives you `speech/LibriSpeech/dev-clean/` and `speech/LibriSpeech/SPEAKERS.TXT`.

ESC-50, into `soundscapes/`:

    mkdir -p soundscapes
    curl -L https://github.com/karolpiczak/ESC-50/archive/master.zip -o esc50.zip
    unzip -q esc50.zip -d soundscapes

That gives you `soundscapes/ESC-50-master/audio/` and
`soundscapes/ESC-50-master/meta/esc50.csv`.

## Usage

Run the three scripts in order:

    python3 generate_qa.py                  # build the clips + sidecars into mixed/
    python3 score_qa.py                     # score every clip once, into scores/
    python3 evaluate_qa.py                  # apply the gate, print the tables

`generate_qa.py` builds the clips. It makes one loudness-normalized bed per
category (6 ESC-50 clips concatenated to 30 seconds), prepares the four speech
sources, mixes each source into each bed at each SNR with the speech placed in
the middle third under a fade, and also writes the bed-only clips. All the counts
(beds, speech sources, SNR levels, speech-free count) are top-of-file constants,
so you can scale the set up without touching the logic.

`score_qa.py` skips any clip that's already scored, so re-running it is cheap and
never re-scores.

`evaluate_qa.py` takes the gate parameters as flags, defaulting to the plugin's
current values:

| Flag | Default | Meaning |
|---|---|---|
| `--enter` | 0.25 | enter threshold (score to start a redaction window) |
| `--exit` | 0.15 | exit threshold (score to end one) |
| `--pre-roll` | 1.5 | seconds padded before each detection |
| `--post-roll` | 0.75 | seconds padded after each detection |
| `--hangover` | 0.75 | seconds of gap tolerance before a window closes |

It prints recall per SNR level, leaked speech in milliseconds per clip, the
false-positive rate on the speech-free clips, and the same false-positive measure
on the non-speech regions of the speech clips.

## What the clips and sidecars look like

Each clip is a 30-second, 16 kHz, mono, 24-bit (PCM_24) WAV, which matches the
format the node itself produces. Speech clips are named
`speech_<idx>_<bed>_<source>_snr<+dd>.wav` and bed-only clips are named
`nospeech_<idx>_<bed>.wav`. Every clip has a JSON sidecar alongside it with the
same name.

A speech clip's sidecar looks like this:

    {
      "clip": "speech_001_wind_single_F_1993_snr-10.wav",
      "has_speech": true,
      "bed_category": "wind",
      "bed_source_clips": ["...", "..."],
      "speech_source_id": "single_F_1993",
      "snr_db": -10,
      "speech_start_s": 13.057937,
      "speech_end_s": 16.288438,
      "speech_start_sample": 208927,
      "speech_end_sample": 260615,
      "speech_len_s": 3.2305,
      "sample_rate": 16000,
      "duration_s": 30.0,
      "loudness_method": "LUFS"
    }

`speech_start_sample` and `speech_end_sample` are the exact answer key. They're
integer sample indices, so there's no floating-point rounding, and any clip's
speech is exactly the samples in that half-open range. The seconds fields are
there for convenience but the samples are what the evaluation scores against. On
a bed-only clip, `has_speech` is false and every speech field is null.

## Known limitations

- LibriSpeech dev-clean has no children, so the set has no child speech. That's a
  real gap, not a choice.
- Right now there's one bed per category, and it's reused across all of that
  category's speech clips, so within a category only the speech source and the
  SNR vary, not the background itself. (The bed-only clips do use fresh beds.)
- There are only four speech sources total: one male speaker, one female speaker,
  and two overlapping-speaker mixes.
- The clips are synthetic mixes, not field recordings, so they don't capture real
  room acoustics, distance, or how a real microphone behaves.
