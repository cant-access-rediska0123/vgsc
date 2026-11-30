# Shared-prefix PRM inference

This directory provides a standalone Hugging Face implementation of shared-prefix
inference for the two Qwen2.5-Math-PRM-7B verifiers used in VGSC. The original
accuracy experiments use independent verifier forward passes. The optimized
implementation reuses the hidden representation from the first 24 Transformer
layers, then evaluates the two separate four-layer branches and their respective
normalization and reward heads. Under an equal-layer approximation, this reduces
the number of verifier decoder-block evaluations per jointly scored input from 56
to 32 (approximately 14B to 8B effective verifier parameters for FLOP estimation).

Both scorers must have identical shared-layer weights and receive identical input
IDs, attention masks and position IDs. The implementation checks shared weights
at initialization. It supports full-sequence Hugging Face inference with
`use_cache=False`; it does not implement KV-cache sharing, vLLM integration,
quantized inference or model sharding.

## Unit tests

From the repository root:

```bash
python -m pytest -o addopts="" -v experimental/shared_prefix_prm/test_shared_prefix_prm.py
```

The five unit tests use a small, randomly initialized 28-layer causal-attention
model. They check logit equivalence, step scores and derived selection weights,
layer execution counts, rejection of incompatible shared weights, and repeated
calls without stale activations.

## Checkpoint-level equivalence

The verification script compares independent Hugging Face forward passes with
shared-prefix inference on supplied checkpoints and captured inputs. Use the
same dtype and attention backend as the original inference path. Export input
batches from both scorers after formatting, tokenization, truncation and padding
as JSONL (the IDs below are illustrative):

```json
{"step":{"input_ids":[[1,2,7]],"attention_mask":null,"position_ids":null},"future":{"input_ids":[[1,2,7]],"attention_mask":null,"position_ids":null}}
```

Example command (replace the paths and separator ID):

```bash
python experimental/shared_prefix_prm/check_real_checkpoints.py \
  --base /path/to/base-prm \
  --future /path/to/future-adapter --adapter \
  --inputs captured_prefixes.jsonl --separator-id YOUR_ID \
  --device cuda:0 --future-device cuda:1 --dtype bfloat16 \
  --attn-implementation eager --timing-repeats 3
```

Omit `--adapter` if the future predictor is a complete saved checkpoint rather
than a PEFT adapter. The script compares token logits, positive-class scores at
step delimiters, and derived acceptance weights for alpha=10. It requires exact
equality by default; optional `--atol` and `--rtol` allow a documented numerical
tolerance. The optional timing measurement is a sequential HF verifier
microbenchmark, not end-to-end VGSC latency.

## Use in a decoder

Construct `SharedPrefixPRM(step_model, future_model, split=24)` once with both
models in evaluation mode. For jointly scored inputs, first check that the two
scorer inputs match, then call the wrapper to obtain both logits. Apply the
original score extraction and aggregation separately to each result. Use the
separate-model path for incompatible inputs. Do not call the underlying step
model concurrently with the wrapper. Releasing external references to the full
future model can release its redundant shared parameters after validation.

The standalone wrapper does not change the original decoder's acceptance,
fallback or voting rules. The original VGSC evaluation entry point is unchanged.
