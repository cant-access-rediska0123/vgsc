"""Compare original HF scoring to the draft with the actual trained checkpoints.

Use inputs captured from the original TWO scorers before they are forwarded to
models; the script refuses examples with mismatched token IDs/masks/positions.
Run in the original Transformers/PEFT environment, with models on unsharded
unquantized devices. This is not a vLLM or end-to-end VGSC benchmark.
"""
import argparse
import json
import statistics
import time

import torch
from shared_prefix_prm import SharedPrefixPRM, positive_step_scores


def batch(x):
    if x is None:
        return None
    y = torch.as_tensor(x, dtype=torch.long)
    return y.unsqueeze(0) if y.ndim == 1 else y


def read_batches(path):
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            args = {}
            for key in ('input_ids', 'attention_mask', 'position_ids'):
                # Capture both paths explicitly to avoid assuming input identity.
                if key not in record['step'] or key not in record['future']:
                    raise ValueError(f'Row {i}: both scorer inputs must specify {key} (null if absent)')
                v, q = batch(record['step'][key]), batch(record['future'][key])
                if (v is None) != (q is None) or (v is not None and not torch.equal(v, q)):
                    raise ValueError(f'Row {i}: scorer inputs differ in {key}')
                args[key] = v
            if args['input_ids'] is None or args['input_ids'].ndim != 2:
                raise ValueError(f'Row {i}: invalid input_ids')
            yield args


def to_device(args, device):
    return {k: None if v is None else v.to(device) for k, v in args.items()}


def synchronize(devices):
    for device in set(devices):
        device = torch.device(device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)


def timed(fn, devices):
    synchronize(devices)
    t = time.perf_counter()
    fn()
    synchronize(devices)
    return time.perf_counter() - t


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='Original step PRM checkpoint')
    parser.add_argument('--future', required=True, help='Trained full model or LoRA adapter path')
    parser.add_argument('--adapter', action='store_true', help='Future is a PEFT LoRA adapter')
    parser.add_argument('--inputs', required=True, help='JSONL of captured inputs, see README')
    parser.add_argument('--separator-id', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--future-device', default=None)
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='bfloat16')
    parser.add_argument('--attn-implementation', default='eager')
    parser.add_argument('--atol', type=float, default=0., help='Default: require exact equality; document any nonzero tolerance')
    parser.add_argument('--rtol', type=float, default=0.)
    parser.add_argument('--timing-repeats', type=int, default=0, help='Optional sequential HF scoring microbenchmark')
    args = parser.parse_args()
    from transformers import AutoModel
    if args.adapter:
        from peft import PeftModel
    q_device = args.future_device or args.device
    dtype = getattr(torch, args.dtype)
    options = dict(trust_remote_code=True, torch_dtype=dtype, attn_implementation=args.attn_implementation)
    v = AutoModel.from_pretrained(args.base, **options).to(args.device).eval()
    q = AutoModel.from_pretrained(args.base if args.adapter else args.future, **options).to(q_device).eval()
    if args.adapter:
        q_reference = PeftModel.from_pretrained(q, args.future, is_trainable=False).eval()
        q = q_reference.get_base_model()
    else:
        q_reference = q
    optimized = SharedPrefixPRM(v, q, split=24)
    batches = list(read_batches(args.inputs))
    if not batches:
        raise ValueError('No input examples')
    errors = {'v_logits': 0., 'q_logits': 0., 'v_scores': 0., 'q_scores': 0., 'w_alpha10': 0.}
    total_scores = 0
    native = dict(use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=True)
    devices = [args.device, q_device]

    def compare(a, b, name):
        a, b = a.float().cpu(), b.float().cpu()
        if a.numel():
            errors[name] = max(errors[name], (a-b).abs().max().item())
        torch.testing.assert_close(a, b, atol=args.atol, rtol=args.rtol, msg=name)

    def reference(inp):
        return (v(**to_device(inp, args.device), **native).logits,
                q_reference(**to_device(inp, q_device), **native).logits)

    timings = {'separate': [], 'shared': []}
    for inp in batches:
        vr, qr = reference(inp)
        vs, qs = optimized(**inp)
        compare(vr, vs, 'v_logits')
        compare(qr, qs, 'q_logits')
        v1, v2, q1, q2 = [positive_step_scores(x, inp['input_ids'], args.separator_id) for x in (vr, vs, qr, qs)]
        for a,b,c,d in zip(v1,v2,q1,q2):
            total_scores += a.numel()
            compare(a,b,'v_scores')
            compare(c,d,'q_scores')
            compare((a.float().cpu()*c.float().cpu())**10, (b.float().cpu()*d.float().cpu())**10, 'w_alpha10')
        if args.timing_repeats:
            # Already warmed by equivalence passes. Alternate order.
            for j in range(args.timing_repeats):
                calls = [('separate', lambda: reference(inp)), ('shared', lambda: optimized(**inp))]
                for name, fn in (calls if j % 2 == 0 else calls[::-1]):
                    timings[name].append(timed(fn, devices))
    if not total_scores:
        raise ValueError('No step delimiter scores were compared; check --separator-id')
    print(json.dumps({'batches': len(batches), 'step_scores_per_verifier': total_scores,
                      'atol': args.atol, 'rtol': args.rtol, 'max_abs_errors': errors,
                      'dtype': args.dtype, 'attention_backend': args.attn_implementation,
                      'devices': devices, 'torch_version': torch.__version__,
                      'median_scoring_seconds': {k: statistics.median(v) for k,v in timings.items() if v}}, indent=2))

if __name__ == '__main__':
    main()
