"""Train an ML Deformer asset inside the Unreal editor, with nobody at the window, and write what happened as JSON.

  set UE_PIPINSTALL_PATH=C:/envs/ue-mldeformer-editor
  UnrealEditor.exe MLDTrain.uproject -ExecCmds="py train_asset.py <options>" -unattended -RenderOffscreen

  --asset  package path of an ML Deformer asset; --model  switch to this model first (NeuralMorphModel, NearestNeighborModel)
  --mode   local or global, for the Neural Morph Model; --device  cpu or gpu; --iters N; --fast; --out FILE; --save  save the asset (only under /Game)

Vertex Delta ignores the device setting and always takes the card, so --device cpu fails for it. Delete FILE before you start the editor: if the editor
dies before this script runs, nothing else can. "started" in FILE says which run wrote it.
"""
import argparse, gc, json, os, sys, time, traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def keep_old_onnx_exporter():
    """Vertex Delta saves its network with torch.onnx.export. From PyTorch 2.9 that call needs the package onnxscript; Unreal
    neither installs it nor shows the error, only "Onnx file does not exist". The exporter Epic wrote for is still there."""
    import functools, torch
    if not isinstance(torch.onnx.export, functools.partial): torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)


def run(a, r):
    if a.save and not a.asset.startswith("/Game/"): raise RuntimeError("--save works on the project's own assets, under /Game")
    import torch; keep_old_onnx_exporter()
    r.update(asset=a.asset, model=a.model, mode=a.mode, iters=a.iters, fast=a.fast, engine=unreal.SystemLibrary.get_engine_version(), python=sys.version.split()[0],
             torch=torch.__version__, torch_file=torch.__file__, card=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    lib = unreal.LumenDeformerTrainLibrary; asset = unreal.load_asset(a.asset)
    if not asset: raise RuntimeError(f"no asset at {a.asset}")
    model = lib.switch_model(asset, getattr(unreal, a.model).static_class()) if a.model else lib.get_model(asset)
    if not model: raise RuntimeError(f"could not switch to {a.model}")
    if hasattr(unreal, "NearestNeighborModel") and isinstance(model, unreal.NearestNeighborModel) and model.get_editor_property("use_file_cache"):
        raise RuntimeError("this asset has Use File Cache on: Epic's script would reuse an old network, perhaps another asset's, and call it trained")
    if a.mode: model.set_editor_property("mode", getattr(unreal.NeuralMorphMode, a.mode.upper()))
    if a.iters: model.set_editor_property("num_iterations", a.iters)
    want = r["card"] if a.device == "gpu" else "Cpu"
    if not want: raise RuntimeError("PyTorch sees no graphics card")
    model.set_editor_property("training_device", want); r["device"] = model.get_training_device()
    if r["device"] != want: raise RuntimeError(f"the editor kept device {r['device']!r}, not {want!r}")
    if a.fast: import fast_data; fast_data.install()
    if not lib.is_ready_to_train(asset): raise RuntimeError("the asset is not ready to train: no skeletal mesh, animation or matching geometry")
    if r["card"]: gc.collect(); torch.cuda.reset_peak_memory_stats(); held = torch.cuda.memory_allocated()
    t = time.perf_counter(); r["trained"] = lib.train(asset); r["train_s"] = round(time.perf_counter() - t, 2)
    if r["card"]:
        r["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3); used = torch.cuda.max_memory_allocated() > held
        if r["trained"] and used != (a.device == "gpu"): raise RuntimeError(f"asked for {a.device}, but training {'used' if used else 'did not use'} the card")
    if a.save and r["trained"]:
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset, False): raise RuntimeError("trained, but the asset could not be saved")
        r["saved"] = True


def main():
    # an earlier run's PASS must not outlive a crash or a mistyped option, so its file goes before the options are read
    q = argparse.ArgumentParser(add_help=False, allow_abbrev=False); q.add_argument("--out"); old = q.parse_known_args()[0].out
    if old and os.path.exists(old): os.remove(old)
    p = argparse.ArgumentParser(allow_abbrev=False); p.add_argument("--asset", default="/VertexDeltaModel/Tests/Biceps/biceps_mld"); p.add_argument("--model", default="")
    p.add_argument("--mode", choices=("", "local", "global"), default=""); p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--iters", type=int, default=0); p.add_argument("--fast", action="store_true"); p.add_argument("--save", action="store_true"); p.add_argument("--out", required=True)
    a = p.parse_args(); r = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try: run(a, r)
    except Exception: r.update(trained=False, error=traceback.format_exc())
    # Quitting with the asset's window open crashes the editor (access violation in MLDeformerFrameworkEditor).
    asset = unreal.load_asset(a.asset)
    if asset: unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).close_all_editors_for_asset(asset)
    with open(a.out, "w") as f: json.dump(r, f, indent=1)
    (unreal.log if r["trained"] else unreal.log_error)("LF_MLD " + ("PASS " if r["trained"] else "FAIL ") + json.dumps(r))


if __name__ == "__main__": main()
