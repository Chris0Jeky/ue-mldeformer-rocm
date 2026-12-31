"""Is this environment fit to train on? <env>/Scripts/python.exe check_card.py

Checks that PyTorch opens the card and that its matrix products match the processor, forwards and backwards. The tall case matters: AMD's Windows
release 7.2.1 gave wrong rows past 524,288 without an error, and the local network multiplies one row per vertex axis (a mesh over 174,762 vertices).
"""
import json, sys, time

import torch


def worst(rows, inner, cols, devices=("cpu", "cuda")):
    """Largest difference between card and processor, relative to the largest value: the product and the gradient of its squared sum."""
    g = torch.Generator().manual_seed(1); a, b = torch.randn(rows, inner, generator=g), torch.randn(inner, cols, generator=g); out = []
    for dev in devices:
        x, y = a.detach().to(dev, copy=True).requires_grad_(), b.detach().to(dev, copy=True).requires_grad_(); p = x @ y; (p * p).mean().backward(); out.append([t.detach().cpu() for t in (p, x.grad, y.grad)])
    if not all(torch.isfinite(t).all() for side in out for t in side): return float("inf")  # max() below would step over a NaN
    return max(float((c - d).abs().max() / c.abs().max()) for c, d in zip(*out))


def main():
    if not torch.cuda.is_available(): sys.exit("FAIL: PyTorch sees no graphics card")
    torch.cuda.set_per_process_memory_fraction(0.85); t = time.time()
    r = dict(torch=torch.__version__, hip=torch.version.hip, card=torch.cuda.get_device_name(0), square=worst(1024, 1024, 1024), edge=worst(524_288, 64, 8), tall=worst(1_200_000, 64, 8))
    bad = [k for k in ("square", "edge", "tall") if not r[k] < 1e-3]; r["seconds"] = round(time.time() - t, 1)
    print(("FAIL " if bad else "PASS ") + json.dumps(r)); sys.exit(bool(bad))


if __name__ == "__main__": main()
