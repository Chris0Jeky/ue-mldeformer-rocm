"""Compare two runs of bench_train.py on the same job: py bench_compare.py A.json B.json. Fails when the results do not agree.

Agree means: the held-out error differs by at most --error (relative), the two networks' predictions lie at most --apart of that error from each other
(mean over the saved unseen poses), and the morph deltas and their weights, which Unreal uses, differ by at most --morph of the largest.
"""
import argparse, json, sys

import numpy as np

p = argparse.ArgumentParser(); p.add_argument("a"); p.add_argument("b"); p.add_argument("--error", type=float, default=0.02); p.add_argument("--apart", type=float, default=0.01); p.add_argument("--morph", type=float, default=0.02)
o = p.parse_args(); a, b = (json.load(open(f)) for f in (o.a, o.b)); da, db = (np.load(f[:-5] + ".npz") for f in (o.a, o.b))
if a["name"] == b["name"]: sys.exit(f"FAIL: both are the run {a['name']}")
job = ("vertices", "bones", "samples", "iters", "batch")
if any(a[k] != b[k] for k in job): sys.exit(f"FAIL: not the same job: {[a[k] for k in job]} {[b[k] for k in job]}")
for k in ("pred", "deltas", "weights"):
    if da[k].shape != db[k].shape or not da[k].size: sys.exit(f"FAIL: {k} is {da[k].shape} in one run and {db[k].shape} in the other")
    if not (np.isfinite(da[k]).all() and np.isfinite(db[k]).all()): sys.exit(f"FAIL: {k} holds values that are not finite")
for r in (a, b): print(f"{r['name']:24} {r['torch']:20} {r['train_call_s']:8.2f} s  held out {r['held_out_mean_cm']:.4f} cm (95 %: {r['held_out_p95_cm']:.4f}), untrained {r['untrained_mean_cm']:.4f} cm | {r['last']}")
gap = np.linalg.norm((da["pred"] - db["pred"]).reshape(-1, 3), axis=-1); apart = float(gap.mean()); miss = min(a["held_out_mean_cm"], b["held_out_mean_cm"])
rel = abs(a["held_out_mean_cm"] - b["held_out_mean_cm"]) / miss; morph = max(float(np.abs(da[k] - db[k]).max() / np.abs(da[k]).max()) for k in ("deltas", "weights"))
ok = rel <= o.error and apart <= o.apart * miss and morph <= o.morph
print(f"{'AGREE' if ok else 'FAIL: DIFFER'}: held-out error differs {100 * rel:.2f} %, predictions lie {apart:.5f} cm apart on average, {gap.max():.5f} at most ({len(da['pred'])} poses), largest morph difference {100 * morph:.2f} %; second is {a['train_call_s'] / b['train_call_s']:.2f} times as fast")
sys.exit(not ok)
