"""Run Unreal's own ML Deformer training code, unmodified, outside the editor, on one fixed job; write numbers and weights.

  <env>/Scripts/python.exe bench_train.py --engine C:/UE_5.8 --mode local --device cpu --out DIR
  <env>/Scripts/python.exe bench_train.py --engine C:/UE_5.8 --mode local --device gpu --out DIR
  py bench_compare.py DIR/local-cpu.json DIR/local-gpu.json

The Neural Morph Model's `nmm_shared.train` is imported from the engine folder. Only the `unreal` module is replaced, by the few calls that code makes.
The job is made here from a seed: a teacher whose vertices each follow a few bones (smooth, non-linear), so a held-out error means something.
Epic's code seeds the weights and the batch order on the processor, so two devices start from the same weights and see the same batches.
"""
import argparse, contextlib, io, json, os, platform, re, sys, time, types

import numpy as np


def make_job(vertices, bones, samples, seed=11):
    """Inputs (samples, bones*6): two rotation columns a bone, as Unreal feeds them. Outputs (samples, vertices*3): deltas in cm."""
    rng = np.random.default_rng(seed)
    angle = np.cumsum(rng.normal(0, 0.12, (samples, bones, 3)), axis=0)
    angle = 0.9 * np.sin(angle)  # radians, smooth in time, bounded
    cx, cy, cz, sx, sy, sz = *(np.cos(angle[..., i]) for i in range(3)), *(np.sin(angle[..., i]) for i in range(3))
    col0 = np.stack([cy * cz, cy * sz, -sy], -1); col1 = np.stack([sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy], -1)
    inputs = np.concatenate([col0, col1], -1).reshape(samples, bones * 6).astype(np.float32)
    owner = np.sort(rng.integers(0, bones, vertices)); second = np.clip(owner + 1, 0, bones - 1)
    bend = np.stack([np.sin(angle).reshape(samples, -1), angle.reshape(samples, -1) ** 2], -1)  # (samples, bones*3, 2)
    outputs = np.zeros((samples, vertices * 3), np.float32)
    for who, size in ((owner, 1.0), (second, 0.35)):
        w = rng.normal(0, size, (vertices, 3, 3, 2)).astype(np.float32)  # vertex, xyz, joint axis, term
        for b in range(bones):
            v = np.nonzero(who == b)[0]
            if len(v):
                d = np.einsum("sat,vxat->svx", bend[:, b * 3:b * 3 + 3].astype(np.float32), w[v])
                cols = (v[:, None] * 3 + np.arange(3)).ravel()
                outputs[:, cols] += d.reshape(samples, -1)
    return inputs, outputs


class Task:
    """unreal.ScopedSlowTask"""
    last = ""
    def __init__(self, *a): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def make_dialog(self, *a, **k): pass
    def should_cancel(self): return False
    def enter_progress_frame(self, n=1, text=""): Task.last = text or Task.last


def fake_unreal(root):
    ue = types.ModuleType("unreal")
    ue.ScopedSlowTask, ue.MLDeformerTrainingModel = Task, object
    ue.log = ue.log_warning = ue.log_error = lambda m: print("UE:", m, file=sys.stderr)
    ue.Paths = types.SimpleNamespace(convert_relative_path_to_full=lambda p: p, project_intermediate_dir=lambda: root)
    sys.modules["unreal"] = ue


class Model:
    """The settings of UNeuralMorphModel at the engine's defaults (NeuralMorphModel.h, 5.8); only the iterations are ours."""
    batch_size, learning_rate, regularization_factor, smooth_loss_beta = 128, 0.001, 0.0, 0.0
    local_num_morph_targets_per_bone, local_num_hidden_layers, local_num_neurons_per_layer = 6, 1, 6
    global_num_morph_targets, global_num_hidden_layers, global_num_neurons_per_layer = 128, 2, 128
    enable_bone_masks = False
    def __init__(self, mode, iters, device): self.mode, self.num_iterations, self.device = mode, iters, device
    def get_training_device(self): return self.device
    def get_class(self): return types.SimpleNamespace(get_fname=lambda: "NeuralMorphModel")
    def set_morph_target_delta_floats(self, d): self.deltas = np.asarray(d, np.float32)
    def set_morph_targets_min_max_weights(self, lo, hi): self.weights = np.asarray([lo, hi], np.float32)


class Training:
    """What the training code asks of UNeuralMorphTrainingModel."""
    def __init__(self, model, x, y, bones): self.m, self.x, self.y, self.bones = model, x, y, bones
    def get_model(self): return self.m
    def get_number_sample_transforms(self): return self.bones
    def get_number_sample_curves(self): return 0
    def get_number_sample_deltas(self): return self.y.shape[1] // 3
    def num_samples(self): return len(self.x)
    def get_needs_resampling(self): return True
    def get_mask_index_per_sample_array(self): return [0] * len(self.x)
    def get_training_input_anim_masks(self): return ["Default"]
    def get_training_input_anim_mask_data(self, name): return [1.0] * (self.y.shape[1] // 3)
    def get_num_bone_groups(self): return 0
    def get_num_curve_groups(self): return 0
    def get_morph_target_masks(self): return []
    def generate_basic_inputs_and_output_buffers(self, a, b): self.x.tofile(a); self.y.tofile(b); return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="C:/UE_5.8"); p.add_argument("--mode", choices=("local", "global"), default="local")
    p.add_argument("--device", choices=("cpu", "gpu"), required=True); p.add_argument("--out", required=True)
    p.add_argument("--vertices", type=int, default=13380); p.add_argument("--bones", type=int, default=60)
    p.add_argument("--samples", type=int, default=2000); p.add_argument("--iters", type=int, default=300)
    p.add_argument("--threads", type=int, default=0, help="processor threads; 0 leaves torch's own choice"); p.add_argument("--tag", default="")
    p.add_argument("--fast", action="store_true", help="keep the training data on the device (fast_data.py)")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]*", a.tag): p.error("--tag: letters, digits, _ and - only")  # it names files that are removed below
    plug = os.path.join(a.engine, "Engine/Plugins"); sys.dont_write_bytecode = True  # nothing is written into the engine
    for d in ("Animation/MLDeformer/MLDeformerFramework", "Animation/MLDeformer/NeuralMorphModel", "Experimental/NNERuntimeBasicCpu"): sys.path.insert(0, os.path.join(plug, d, "Content/Python"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    name = f"{a.mode}-{a.device}{'-' + a.tag if a.tag else ''}"; work = os.path.join(a.out, "work-" + name); os.makedirs(work, exist_ok=True)
    network = os.path.join(work, "NeuralMorphModel", "NeuralMorphModel.nmn")
    for old in (os.path.join(a.out, name + ".json"), os.path.join(a.out, name + ".npz"), network):  # an earlier run's result must not stand in for one that fails
        if os.path.exists(old): os.remove(old)
    fake_unreal(work)
    import torch
    if a.threads: torch.set_num_threads(a.threads)
    if a.device == "gpu":
        if not torch.cuda.is_available(): raise SystemExit("FAIL: this environment sees no graphics card")
        torch.cuda.set_per_process_memory_fraction(0.85); device = torch.cuda.get_device_name(0)  # an uncapped process pages into host RAM
    else: device = "Cpu"
    import nmm_shared
    import neuralmorphmodel_global, neuralmorphmodel_local
    x, y = make_job(a.vertices, a.bones, a.samples + a.samples // 10); held = slice(a.samples, None); tx, ty = x[:a.samples].copy(), y[:a.samples].copy()
    model = Model(0 if a.mode == "local" else 1, a.iters, device); training = Training(model, tx, ty, a.bones); kept = {}
    make = (neuralmorphmodel_local if a.mode == "local" else neuralmorphmodel_global).create_network
    def create(**k): kept["net"] = n = make(**k); return n
    if a.fast: import fast_data; fast_data.install(nmm_shared)
    log = io.StringIO(); t0 = time.perf_counter()
    with contextlib.redirect_stdout(log): code = nmm_shared.train(training, create)
    if a.device == "gpu": torch.cuda.synchronize()
    total = time.perf_counter() - t0
    open(os.path.join(work, "train.log"), "w").write(log.getvalue())
    if code != 0: raise SystemExit(f"FAIL: train returned {code}; {work}/train.log")
    net = kept["net"]; net.train(); dev = next(net.parameters()).device
    if (dev.type == "cuda") != (a.device == "gpu"): raise SystemExit(f"FAIL: asked for {a.device}, trained on {dev}")
    with torch.no_grad(): pred = torch.cat([net(torch.tensor(b, device=dev)).cpu() for b in np.array_split(x[held], 8)]).numpy()
    err = np.linalg.norm((pred - y[held]).reshape(len(pred), -1, 3), axis=-1); size = np.linalg.norm(y[held].reshape(len(pred), -1, 3), axis=-1)
    if not all(np.isfinite(v).all() for v in (pred, model.deltas, model.weights)): raise SystemExit("FAIL: the trained network holds or gives values that are not finite")
    if not (os.path.isfile(network) and os.path.getsize(network)): raise SystemExit(f"FAIL: no network was written to {network}")
    lines = [l for l in log.getvalue().splitlines() if l.startswith("Training iteration")]
    np.savez(os.path.join(a.out, name + ".npz"), deltas=model.deltas, weights=model.weights, pred=pred[::20])
    r = dict(name=name, device=device, torch=torch.__version__, hip=getattr(torch.version, "hip", None), threads=torch.get_num_threads(), fast=a.fast,
             vertices=a.vertices, bones=a.bones, samples=a.samples, iters=a.iters, batch=model.batch_size, train_call_s=round(total, 2),
             held_out_mean_cm=float(err.mean()), held_out_p95_cm=float(np.percentile(err, 95)), untrained_mean_cm=float(size.mean()),
             network_file=os.path.getsize(network), last=lines[-1] if lines else "", first=lines[0] if lines else "",
             vram_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "gpu" else 0, python=platform.python_version())
    json.dump(r, open(os.path.join(a.out, name + ".json"), "w"), indent=1); print(json.dumps(r))


if __name__ == "__main__": main()
