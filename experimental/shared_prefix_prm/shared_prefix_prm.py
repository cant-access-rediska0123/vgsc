"""Draft shared-layer scorer for the Qwen2.5-Math-PRM custom HF model.

Inference only, full-sequence scoring (use_cache=False). Pass the two actual
Qwen2ForProcessRewardModel instances (unwrapped/merged if using PEFT). The
original step PRM runs its native forward. Its input to layer split is captured
and reused for the continuation PRM's remaining layers, norm, and score head.
No vLLM, quantized, sharded, or KV-cache support is claimed by this draft.
"""
from threading import Lock

import torch
from torch import nn


def _equal_tensor(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    # Limit temporary transfers when the two source models live on different GPUs.
    if a.device == b.device:
        return torch.equal(a, b)
    return all(torch.equal(x, y.to(x.device)) for x, y in zip(
        a.detach().reshape(-1).split(1_000_000),
        b.detach().reshape(-1).split(1_000_000)))


def _check_same_module(a, b, label):
    if type(a) is not type(b):
        raise ValueError(f"Module types differ in {label}")
    aa, bb = dict(a.named_parameters()), dict(b.named_parameters())
    if aa.keys() != bb.keys() or any(not _equal_tensor(aa[k], bb[k]) for k in aa):
        raise ValueError(f"Parameters differ in {label}")
    aa, bb = dict(a.named_buffers()), dict(b.named_buffers())
    if aa.keys() != bb.keys() or any(not _equal_tensor(aa[k], bb[k]) for k in aa):
        raise ValueError(f"Buffers differ in {label}")
    # Also detect differences in the module graph (e.g. adapters in the trunk).
    if [(n, type(m)) for n, m in a.named_modules()] != [(n, type(m)) for n, m in b.named_modules()]:
        raise ValueError(f"Module structure differs in {label}")


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, tuple):
        return tuple(_move(x, device) for x in value)
    if isinstance(value, list):
        return [_move(x, device) for x in value]
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def _single_device(model):
    devices = {p.device for p in model.parameters()}
    if len(devices) != 1 or next(iter(devices)).type == 'meta':
        raise ValueError('Each model must be on one materialized device')
    return next(iter(devices))


def _check_compatible(step, future):
    if type(step) is not type(future):
        raise ValueError('Expected the same underlying PRM model class')
    for m in (step, future):
        if m.training or any(x.training for x in m.modules()):
            raise ValueError('Both models must be in eval mode')
        if getattr(m, 'is_quantized', False) or getattr(m, 'is_loaded_in_4bit', False) or getattr(m, 'is_loaded_in_8bit', False):
            raise ValueError('Quantized inference is outside the scope of this draft')
        _single_device(m)
    # Compare forward-relevant config properties; paths and training metadata can differ.
    for name in ('model_type', 'hidden_size', 'intermediate_size', 'num_hidden_layers',
                 'num_attention_heads', 'num_key_value_heads', 'head_dim', 'hidden_act',
                 'rms_norm_eps', 'rope_theta', 'rope_scaling', 'max_position_embeddings',
                 'sliding_window', 'use_sliding_window', 'max_window_layers',
                 'attention_dropout', '_attn_implementation', 'pad_token_id'):
        if getattr(step.config, name, None) != getattr(future.config, name, None):
            raise ValueError(f'Config differs: {name}')


class SharedPrefixPRM(nn.Module):
    """Use the original PRM's lower layers once and run the future tail separately.

    One common input batch is required, including the same masks and positions.
    The original future model is not retained: release your reference to it after
    validation if you want to release the redundant parameters. Do not call the
    underlying step model independently/concurrently while the wrapper is in use.
    """
    def __init__(self, step, future, split=24):
        super().__init__()
        _check_compatible(step, future)
        n = len(step.model.layers)
        if n != len(future.model.layers) or not 0 < split < n:
            raise ValueError('Incompatible layer count or split')
        _check_same_module(step.model.embed_tokens, future.model.embed_tokens, 'embeddings')
        for i in range(split):
            _check_same_module(step.model.layers[i], future.model.layers[i], f'layer {i}')
        self.step = step
        self.split = split
        self.future_layers = nn.ModuleList(list(future.model.layers[split:]))
        self.future_norm = future.model.norm
        self.future_score = future.score
        self._lock = Lock()
        self.eval()

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask=None, position_ids=None):
        if self.training or any(x.training for x in self.modules()):
            raise ValueError('Inference requires eval mode')
        v_device = _single_device(self.step)
        q_device = _single_device(self.future_layers)
        if _single_device(self.future_norm) != q_device or _single_device(self.future_score) != q_device:
            raise ValueError('Future tail, normalization, and score head must share a device')
        captured = []

        def capture(_module, args, kwargs):
            # Qwen2.5-Math-PRM invokes decoder_layer(hidden_states, **kwargs).
            if len(args) != 1 or 'hidden_states' in kwargs:
                raise RuntimeError('Unexpected Qwen decoder layer calling convention')
            if kwargs.get('use_cache', False) or kwargs.get('past_key_value') is not None:
                raise RuntimeError('KV caching is not supported by this draft')
            if kwargs.get('output_attentions', False):
                raise RuntimeError('Attention output is not supported by this draft')
            captured.append((args[0].detach().clone(), dict(kwargs)))

        # A temporary, read-only hook keeps the native step scorer's mask and
        # positional logic intact. Serialize wrapper calls and always remove it.
        with self._lock:
            hook = self.step.model.layers[self.split].register_forward_pre_hook(capture, with_kwargs=True)
            try:
                v = self.step(input_ids=input_ids.to(v_device),
                              attention_mask=_move(attention_mask, v_device),
                              position_ids=_move(position_ids, v_device),
                              use_cache=False, output_attentions=False,
                              output_hidden_states=False, return_dict=True).logits
            finally:
                hook.remove()
        if len(captured) != 1:
            raise RuntimeError(f'Expected one boundary activation; got {len(captured)}')
        h, kwargs = captured[0]
        h, kwargs = h.to(q_device), _move(kwargs, q_device)
        for layer in self.future_layers:
            result = layer(h, **kwargs)
            if not isinstance(result, (tuple, list)):
                raise RuntimeError('Expected Qwen decoder layer tuple output')
            h = result[0]
        q = self.future_score(self.future_norm(h))
        return v, q


def positive_step_scores(logits, input_ids, separator_id):
    """Qwen PRM positive-class probabilities at reasoning step delimiters."""
    if logits.shape[-1] != 2:
        raise ValueError('Expected a binary Qwen PRM reward head')
    probs = logits.softmax(dim=-1)[..., 1]
    return [p[ids == separator_id] for p, ids in zip(probs, input_ids.to(probs.device))]
