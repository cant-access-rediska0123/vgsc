"""Offline unit tests using a tiny Qwen-shaped causal attention surrogate."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from shared_prefix_prm import SharedPrefixPRM, positive_step_scores

torch.set_num_threads(1)


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 2, batch_first=True, dropout=0.)
        self.proj = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.calls = 0

    def forward(self, h, attention_mask=None, position_ids=None, **kwargs):
        self.calls += 1
        length = h.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=h.device).triu(1)
        pad = None if attention_mask is None else attention_mask == 0
        a = self.attention(h, h, h, attn_mask=causal, key_padding_mask=pad, need_weights=False)[0]
        return (self.norm(h + a + self.proj(h).tanh()),)


class TinyPRM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16, num_hidden_layers=28)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, 16)
        self.model.layers = nn.ModuleList([Layer(16) for _ in range(28)])
        self.model.norm = nn.LayerNorm(16)
        self.score = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h, attention_mask=attention_mask, position_ids=position_ids, **kwargs)[0]
        return SimpleNamespace(logits=self.score(self.model.norm(h)))


def models():
    torch.manual_seed(7)
    v = TinyPRM().eval()
    q = copy.deepcopy(v).eval()
    # Simulate adapters changing only the final four layers, and a different head.
    with torch.no_grad():
        for l in q.model.layers[24:]:
            l.proj.weight.add_(torch.randn_like(l.proj.weight) * .08)
        q.score[-1].weight.add_(torch.randn_like(q.score[-1].weight) * .1)
    return v, q


@pytest.mark.parametrize('padded', [False, True])
def test_equivalence_and_layer_counts(padded):
    v, q = models()
    shared = SharedPrefixPRM(v, q)
    ids = torch.tensor([[1, 2, 7, 8, 7], [4, 7, 3, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]) if padded else None
    with torch.inference_mode():
        vr = v(ids, attention_mask=mask).logits
        qr = q(ids, attention_mask=mask).logits
        for m in (v, q):
            for layer in m.model.layers:
                layer.calls = 0
        vs, qs = shared(ids, attention_mask=mask)
        torch.testing.assert_close(vs, vr, atol=0, rtol=0)
        torch.testing.assert_close(qs, qr, atol=0, rtol=0)
        assert sum(l.calls for l in v.model.layers) == 28
        assert sum(l.calls for l in q.model.layers[:24]) == 0
        assert sum(l.calls for l in q.model.layers[24:]) == 4
        for a, b in zip(positive_step_scores(qr, ids, 7), positive_step_scores(qs, ids, 7)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        v1 = positive_step_scores(vr, ids, 7)[0]
        q1 = positive_step_scores(qr, ids, 7)[0]
        v2 = positive_step_scores(vs, ids, 7)[0]
        q2 = positive_step_scores(qs, ids, 7)[0]
        w1, w2 = (v1*q1)**10, (v2*q2)**10
        torch.testing.assert_close(w1, w2, atol=0, rtol=0)
        u = torch.tensor([.00001, .1])
        assert torch.equal(u < w1, u < w2)
        torch.testing.assert_close((w1/(1-w1))/(w1/(1-w1)).sum(), (w2/(1-w2))/(w2/(1-w2)).sum(), atol=0, rtol=0)


def test_rejects_nonidentical_trunk():
    v, q = models()
    with torch.no_grad():
        q.model.layers[3].proj.weight.add_(1)
    with pytest.raises(ValueError, match='layer 3'):
        SharedPrefixPRM(v, q)


def test_rejects_different_embeddings():
    v, q = models()
    with torch.no_grad():
        q.model.embed_tokens.weight[0].add_(1)
    with pytest.raises(ValueError, match='embeddings'):
        SharedPrefixPRM(v, q)


def test_repeated_calls_do_not_reuse_stale_state():
    v, q = models()
    shared = SharedPrefixPRM(v, q)
    with torch.inference_mode():
        for ids in (torch.tensor([[1, 7, 3]]), torch.tensor([[7, 2, 9, 7]])):
            _, out = shared(ids)
            torch.testing.assert_close(out, q(ids).logits, atol=0, rtol=0)
    assert not v.model.layers[24]._forward_pre_hooks
