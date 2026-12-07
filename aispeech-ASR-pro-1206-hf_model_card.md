---
license: other
license_name: cc-by-4.0-and-apache-2.0-and-mit
license_link: LICENSE
language:
- en
pipeline_tag: automatic-speech-recognition
tags:
- automatic-speech-recognition
- ensemble
- rover
- open-asr-leaderboard
base_model:
- AISpeech/aispeech-ASR-1206-hf
- ishiki-labs/ishiki-asr-1.0
- ibm-granite/granite-speech-5.0-2b
- nvidia/canary-qwen-2.5b
- nvidia/parakeet-tdt-0.6b-v2
- nvidia/parakeet-tdt-0.6b-v3
- TheStageAI/thewhisper-large-v3-turbo
- wyz/tfgridnet_for_urgent24
- Musci-research/Musci-ASR-qwen-1019
---

# aispeech-ASR-pro-1206-hf

An English speech recognition system that combines **8 recognition models** heard through
**20 views** (the audio as given, a speech-enhanced copy, and speed-changed copies) and picks every output
word by a vote. Nothing in the combination is trained. **This is an ensemble**: please flag it as one wherever
it is listed.

Its own model is aispeech-ASR-1206, bundled in the `qwen-asr` checkpoint format the decoding code reads
(`models/aispeech_asr_1206`). [aispeech-ASR-1206-hf](https://huggingface.co/AISpeech/aispeech-ASR-1206-hf) is the
lossless Transformers-native conversion of these exact files.

## How it works

1. **Hearing.** Every model in the table below transcribes the utterance through its views. 11 views
   hear every utterance. The other 9 (eight views of ishiki-asr-1.0, then canary-qwen-2.5b) follow one at a time, each hearing only the
   utterances whose vote is still open (step 5). The enhanced copy is `0.5 x TF-GridNet output + 0.5 x input`.
2. **Alignment.** All transcripts are normalized with the Open ASR Leaderboard's English normalizer and aligned
   to the transcript of the pivot model (`ishiki-labs/ishiki-asr-1.0`) into one word confusion network.
3. **Vote.** In each slot the word written by the most views wins; the pivot's word wins any tie it is part of.
   On utterances whose estimated signal-to-noise ratio is under 5 dB, each enhanced-audio view counts
   3 votes instead of 1. The noise level is estimated from the utterance itself: the enhancer's output e and the
   input x give a least-squares gain g, and SNR = 10 log10(|g e|^2 / |x - g e|^2).
4. **Output.** The raw text of a view whose normalized words equal the voted words is returned, so casing and
   punctuation come from a real transcript; otherwise the voted words joined by spaces.
5. **Stopping early.** An utterance's vote is decided once the views that agree with the pivot word for word
   carry more than half of its votes. Each view is aligned to the pivot on its own, so every slot then goes to
   the pivot's word whatever the remaining views write, and step 4 returns the pivot's transcript. The views
   still to come skip that utterance, and the output is the one the vote of all 20 views would give.
   Checked on the A800 decodes of all 20 views on the nine test sets and the three proxy sets: of 100,649 utterances, 83,692 are decided this way once every view has run, and the vote of all views gave every one of them the pivot's transcript.

The same settings are used for every utterance and every dataset. No dataset name, per-dataset prompt or
vocabulary list is used.

## Members

| Model | License | Precision at decode | Views |
| --- | --- | --- | --- |
| `ishiki-labs/ishiki-asr-1.0` @ `902d5c85ad46` | cc-by-4.0 | BF16 weights and compute | audio as given, enhanced audio (weight 3 under 5 dB), 0.90x speed, 1.10x speed, 0.95x speed, 1.05x speed, 0.85x speed, 1.15x speed, enhanced audio at 0.90x speed (weight 3 under 5 dB), enhanced audio at 1.10x speed (weight 3 under 5 dB) |
| `AISpeech/aispeech-ASR-1206-hf` (this release's own model) | apache-2.0 | BF16 weights and compute | audio as given, enhanced audio (weight 3 under 5 dB) |
| `Musci-research/Musci-ASR-qwen-1019` @ `c376e9c4faa9` | apache-2.0 | BF16 files loaded as FP32, BF16 autocast | audio as given |
| `nvidia/parakeet-tdt-0.6b-v3` @ `541d1f99c6b0` | cc-by-4.0 | BF16 | audio as given |
| `ibm-granite/granite-speech-5.0-2b` @ `cf467f6cc269` | apache-2.0 | BF16 weights, BF16 autocast | audio as given, 0.90x speed, 1.10x speed |
| `nvidia/parakeet-tdt-0.6b-v2` @ `ae9ad07059c7` | cc-by-4.0 | FP32 | audio as given |
| `nvidia/canary-qwen-2.5b` @ `b1469e1bba1c`; `tokenizer/` from `Qwen/Qwen3-1.7B` @ `70d244cc86cc` (apache-2.0) | cc-by-4.0 | BF16 autocast | audio as given |
| `TheStageAI/thewhisper-large-v3-turbo` @ `1d8f88121a4d` | cc-by-4.0 | BF16 | audio as given |
| `wyz/tfgridnet_for_urgent24` @ `85f2296bcc14` (speech enhancement, TF-GridNet) | cc-by-4.0 | FP32, FP16 autocast in the separator | makes the enhanced audio: 0.5 x enhancer output + 0.5 x input |

## Checkpoints and licenses

Every checkpoint is in `models/`, unmodified. `models/manifest.json` pins each one to the upstream commit whose
files it matches byte for byte (same size, and the same sha256 for LFS files or git blob hash otherwise), and
records the sha256 of every file. Each part keeps its own license, as listed in the table above and in
[`LICENSE`](LICENSE), which also carries the license texts: CC-BY-4.0 or Apache-2.0 for the checkpoints, plus MIT
for the OpenAI Whisper weights that TheStage AI's member is fine-tuned from. ishiki-asr-1.0's own upstream
attributions are in
[`models/public/ishiki-labs--ishiki-asr-1.0/THIRD_PARTY_NOTICES.md`](models/public/ishiki-labs--ishiki-asr-1.0/THIRD_PARTY_NOTICES.md).

## Results (self-measured)

Measured with this repository's `run_eval.py` on the Open ASR Leaderboard's English test sets, scored with the
leaderboard's normalizer and scoring rules (Earnings22-Cleaned-AA-chunked is scored per call, as the
leaderboard does). One NVIDIA A800-SXM4-80GB per partition of the data. **These numbers are not verified by the
leaderboard.** The ishiki-asr-1.0 column is the pivot model alone, run through the leaderboard's own
`ishiki_labs/run_eval.py` on the same GPU type.

| Dataset | WER (%) | ishiki-asr-1.0 alone |
| --- | ---: | ---: |
| AMI-Cleaned | 6.02 | 6.11 |
| Earnings22-Cleaned-AA-chunked | 3.99 | 4.33 |
| GigaSpeech-Cleaned | 6.65 | 6.67 |
| SPGISpeech | 1.52 | 1.55 |
| URGENT2024 | 7.25 | 8.03 |
| Voice Arena Monsoon en-IN | 2.73 | 2.79 |
| VoxPopuli-AA-Cleaned | 1.37 | 1.43 |
| **Average of the 7 public default splits** | **4.22** | 4.42 |
| LibriSpeech test.clean | 0.86 | 0.90 |
| LibriSpeech test.other | 1.76 | 1.82 |
| **Average of the 9 public sets** | **3.57** | 3.74 |

Accented English, on public sets outside the leaderboard average:

| Dataset | WER (%) | ishiki-asr-1.0 alone |
| --- | ---: | ---: |
| L2-ARCTIC, read speech of 24 non-native speakers (6,710 utterances) | 6.17 | 6.32 |
| EdAcc validation, conversational turns up to 30 s (9,562) | 11.93 | 12.12 |
| EdAcc test, conversational turns up to 30 s (8,934) | 13.56 | 13.83 |

## Speed

On the nine test sets (165.3 hours of audio) the stages took 34.7 GPU-hours in total: **RTFx 4.77**, or 0.21 GPU-seconds per second of audio, counting every stage in sequence on one GPU, model loading and audio decoding included. This is not the leaderboard's RTFx, which times only the model's forward passes. Each GPU ran every stage of its share of the audio in turn. The views that hear every utterance do not depend on each other and could also run in parallel on several GPUs; the later views wait for them. The vote runs on CPU in seconds.

| Stage | GPU-hours | Share |
| --- | ---: | ---: |
| ishiki-asr-1.0, 10 views | 12.73 | 37 % |
| aispeech-ASR-1206, 2 views | 7.01 | 20 % |
| speech enhancement (TF-GridNet) | 3.90 | 11 % |
| Musci-ASR-qwen-1019 | 3.69 | 11 % |
| SNR estimate for the vote weights | 2.31 | 7 % |
| canary-qwen-2.5b | 2.10 | 6 % |
| granite-speech-5.0-2b, 3 views | 1.85 | 5 % |
| thewhisper-large-v3-turbo | 0.54 | 2 % |
| parakeet-tdt-0.6b-v2 | 0.33 | 1 % |
| parakeet-tdt-0.6b-v3 | 0.17 | <1 % |
| vote | 0.03 | <1 % |

## How to run

The repository holds the code, every weight and the environment description.

1. Create two Python environments.
   - Python 3.10 for the stages `base`, `hf_native` and `cpu`: the CUDA builds of torch, torchaudio and
     flash-attn first, then `env/requirements-base.txt`. `env/requirements-base.cuda128.txt` is the exact
     environment of the NVIDIA run reported above (torch 2.8.0+cu128).
   - Python 3.11 for `nemo`, `enh` and `canary`: CUDA torch and torchaudio first, then
     `env/requirements-nemo.txt` and `env/requirements-canary-extra.txt`. `env/requirements-nemo.cuda128.txt`
     is the exact environment of the NVIDIA run (torch 2.7.1+cu128).
   - `hf_native` and `enh` put `vendor/hf_native_site` and `vendor/enh_site` first on the path by themselves.
2. Copy `env/envs.example.json` to `env/envs.json` and point it at the two interpreters.
3. Run, with a manifest whose rows hold `id`, `dataset`, `source` (16 kHz audio) and `samples`:

```bash
python run_eval.py --manifest manifest.jsonl --name my_split --work work/my_split \
    --envs env/envs.json --out predictions.jsonl
```

Each stage is its own process and frees its model when it ends. A rerun skips finished stages, so an
interrupted run resumes with the same command. `--limit 50` decodes the first 50 rows only, for a smoke test.
The run ends by printing the time of every stage, also written to `<work>/timing.<name>.json`.

## Limitations

- English only. Slow: 11 to 20 decodes per utterance plus speech enhancement.
- On very noisy speech (URGENT 2024) the error rate stays well above the best closed systems: most of the
  remaining errors are words that no member transcribes correctly, which no vote can recover.
- Like its members, the output is not bit-reproducible across GPUs, library versions and batch groupings:
  a small share of utterances change between runs.

## Training data

No parameter of the combination is trained. The members are used as published, except aispeech-ASR-1206,
whose training and training data are described in [its card](https://huggingface.co/AISpeech/aispeech-ASR-1206-hf).

## License and attribution

`license: other` because the repository combines CC-BY-4.0, Apache-2.0 and MIT parts, and a few vendored packages
under other permissive licenses; see [`LICENSE`](LICENSE). Credit the creators of every member listed there when you
use or redistribute this system. The ensemble code and
aispeech-ASR-1206 are Apache-2.0. This system is not released by, endorsed by, or affiliated with the authors
of its members or with the Open ASR Leaderboard maintainers.

`SHA256SUMS` lists every file in this repository.
