---
license: apache-2.0
base_model: Musci-research/Musci-ASR-qwen-1019
pipeline_tag: automatic-speech-recognition
library_name: transformers
language:
- en
tags:
- speech-recognition
- asr
- qwen3-asr
- gspo
- reinforcement-learning
metrics:
- wer
---

# aispeech-ASR-1206-hf

An English speech recognition model in the Transformers-native Qwen3-ASR format. It is fine-tuned from
[Musci-ASR-qwen-1019](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019), itself a fine-tune of
[Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf). Training combines supervised
fine-tuning (SFT) using our in-house data selection framework
([SURE-Tagger](https://arxiv.org/abs/2610.32198)) with **GSPO** reinforcement learning driven by our
in-house reward mechanism—combining standard WER-related rewards with in-house reward signals such as
[READ](https://arxiv.org/abs/2606.04680)—with the resulting LoRA adapter merged into the released weights.

- **Architecture and size.** Qwen3-ASR, 2,038,052,480 parameters (2.04B, as the Open ASR Leaderboard's
  `run_eval.py` counts them). The `1.7B` in the upstream name undercounts.
- **Precision.** bfloat16, one safetensors file of 4.08 GB. This is not a quantization: the model was
  always decoded in bfloat16.
- **Scope.** English, measured. See [Limitations](#limitations) before using it for anything else.

## Open ASR Leaderboard results (self-measured)

Measured with `transformers/run_eval.py` of the [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard)
at commit `8a49f1c`, with the arguments its `submit_jobs_qwen3asr.sh` gives every Qwen3-ASR model
(bfloat16, SDPA attention, `max_new_tokens=512`, `apply_transcription_request(language="en")`, greedy decoding,
batch size 256), on one NVIDIA A800-SXM4-80GB per run, and scored with the leaderboard's English normalizer.
**These numbers are not verified by the leaderboard.** RTFx depends on the GPU: compare it only with
numbers measured on the same GPU.

| Dataset | WER (%) | RTFx |
| --- | ---: | ---: |
| AMI-Cleaned | 6.43 | 522.0 |
| Earnings22-Cleaned-AA-chunked | 5.27 | 435.2 |
| GigaSpeech-Cleaned | 6.66 | 599.5 |
| SPGISpeech | 1.68 | 705.3 |
| URGENT2024 | 8.41 | 560.1 |
| Voice Arena Monsoon en-IN | 3.16 | 502.1 |
| VoxPopuli-AA-Cleaned | 1.75 | 385.7 |
| **Average of the 7 public default splits** | **4.77** | **644.4** |
| LibriSpeech test.clean | 0.91 | 554.1 |
| LibriSpeech test.other | 2.01 | 517.3 |
| **Average of the 9 public sets** | **4.03** | **636.0** |

Averages are plain means of the per-set WERs, as the leaderboard averages them; RTFx is pooled (total audio over total decoding time).

Earnings22-Cleaned-AA-chunked ships 341 chunks that merge into 6 calls, and it is scored per call, as the
leaderboard does.

## Usage

Use a Transformers version that includes the native Qwen3-ASR implementation (`5.26.0` was used here).
Neither the `qwen-asr` package nor `trust_remote_code=True` is required.

```python
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

model_id = "AISpeech/aispeech-ASR-1206-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen3ASRForConditionalGeneration.from_pretrained(
    model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda").eval()

inputs = processor.apply_transcription_request(audio=["sample.wav"], language="en")
inputs = inputs.to(model.device, dtype=model.dtype)
ids = model.generate(**inputs, max_new_tokens=512)
texts = processor.decode(ids[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")
print(texts[0])
```

`language="en"` pins the language instead of letting the model identify it, as the leaderboard's harness
does. `decode` returns one transcript per input. The processor converts an audio file to 16 kHz mono itself,
so a 44.1 kHz stereo WAV works as is.

## Conversion details

The model was trained in the `qwen-asr` package's checkpoint format and converted for this release.

- Converted with the official Transformers `convert_qwen3_asr_to_hf.py` at commit
  `2e12b325d5c4532f3ec5b0ec54e1ff0b7e0db397`, the commit used for
  [Musci-ASR-qwen-1019-hf](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf).
  Environment: Transformers `5.26.0`, PyTorch `2.8.0+cu128`.
- The source checkpoint has `tie_word_embeddings=True` and stores only the shared embedding tensor. Before the
  converter's `strict=True` weight loading, the missing `thinker.lm_head.weight` was restored as an alias of
  `thinker.model.embed_tokens.weight`. No weight was randomly initialized.
- **Lossless.** All 707 tensors of the converted file were compared with the converter's own mapping of
  the source checkpoint: none missing, none extra, every one bit-identical in dtype and value.
- `config.json` is the converter's output without its `auto_map` entry. The converter copies that entry from
  the source checkpoint, and it names a `configuration_qwen3_asr.py` that this repository does not ship, so
  loading with `trust_remote_code=True` failed on it.
- `model.safetensors` sha256: `0f278fd48bb65972097d667c2903f1d47f6edf7237027ec65a6f7ee38ae30801`.

## Training

The model is trained from `Musci-ASR-qwen-1019` in two stages:

- **Stage 1 — Supervised Fine-Tuning (SFT):** Fine-tuned on pseudo-labelled English speech curated with our
  in-house targeted data selection method, **[SURE-Tagger](https://arxiv.org/abs/2610.32198)** (*Structured
  Speech Representations for Compositional Evaluation and Targeted Data Selection*).
- **Stage 2 — Reinforcement Learning (GSPO):** Further optimized with **GSPO** reinforcement learning using
  our in-house reward mechanism—combining standard WER-related rewards with custom in-house rewards such as
  **[READ](https://arxiv.org/abs/2606.04680)** (*Read What You Hear: Reference-Free Hypotheses Evaluation with
  Acoustic Discrepancy*)—trained via a LoRA adapter that is merged into the released weights.

### Training data

The training splits of LibriSpeech, AMI, Earnings22, GigaSpeech, SPGISpeech, URGENT 2024, Voice Arena Monsoon and
VoxPopuli, plus internal English data curated with our in-house [SURE-Tagger](https://arxiv.org/abs/2610.32198)
data selection method. No test split of any evaluation set was used, and the training data was checked for
overlap with them.

## Limitations

- **English only, as measured.** The upstream Qwen3-ASR family supports 52 languages and dialects. This
  fine-tune optimized English and no other language was evaluated, so assume regression there until measured.
- **Pseudo-labelled training data.** Most training transcripts are machine-generated, so systematic errors of
  the labelling systems can be inherited, including in casing and punctuation style.
- **Long-form audio** is handled by chunking, as in the Earnings22 protocol. No long-form decoding strategy
  is supplied.
- **Benchmark means are not deployment accuracy.** URGENT2024 is noisy speech and Earnings22 rests on 6
  scoring units; neither predicts a particular production domain.
- **Not bit-reproducible.** Greedy decoding of this model changes a small share of hypotheses across batch
  groupings and attention kernels. On our hardware about 2.2 % of hypotheses differ between runs of the same
  weights, so a per-set difference under about 0.05 WER points against the table above is agreement.
- **Timestamps, diarization and streaming** are not provided.

## License and attribution

Apache-2.0, inherited from Qwen3-ASR and Musci-ASR-qwen-1019, both Apache-2.0. Retain the upstream attribution
when redistributing. The conversion used the Transformers converter, Apache-2.0.

**This is an unofficial research fine-tune.** It is not released by, endorsed by, or affiliated with Alibaba,
the Qwen team, Musci-research, or the Open ASR Leaderboard maintainers.

`SHA256SUMS` lists every file in this repository.
