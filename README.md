# Unreal ML Deformer training on an AMD card

Unreal 5.8 trains its ML Deformer with plain PyTorch, but installs NVIDIA's build of it, so on an AMD card training runs on the processor.
With AMD's own Windows build of PyTorch in a separate environment, the same unmodified training code runs on an RX 9070 XT. The engine is not changed.

**Not yet tried on a real body.** So far it has trained on made-up poses and on Epic's own small test asset (a biceps), never on a finished character.

## Measured (31 December 2026)

RX 9070 XT 16 GB, Windows 11, Unreal 5.8.4, torch 2.11.0+rocm7.13.0. The processor side is torch 2.5.1, the version Epic pins, on 24
threads. One job: 13,380 vertices, 60 bones, 2,000 poses, 300 steps of 128, Epic's `nmm_shared.train` called outside the editor.

| Neural Morph network | Where | Whole call | Steps alone | Held-out error |
| --- | --- | --- | --- | --- |
| local | processor | 70.6 s | 60 s | 1.7233 cm |
| local | card | 46.8 s | 27 s | 1.7233 cm |
| local | card, data kept on it | 36.9 s | 12 s | 1.7233 cm |
| global | processor | 45.0 s | 38 s | 1.7182 cm |
| global | card | 34.0 s | 13 s | 1.7182 cm |
| global | card, data kept on it | 22.6 s | 5 s | 1.7182 cm |

- **The results agree.** On ten unseen poses the predictions lie on average 0.0002 cm (local) and 0.002 cm (global) apart, 0.009 and
  0.019 cm at the worst vertex, against an error of 1.7 cm. The morph deltas and weights that Unreal uses differ by at most 0.06 % of the largest.
- **The first step costs 9 to 13 s** on the card, once a run. "Steps alone" leaves it out and comes from Epic's log, which counts whole seconds.
  Epic's default is 5,000 steps, so a real training gains more than the whole-call column shows.
- **The error itself says nothing about quality.** The job is made up, short, and hard on purpose. It only shows that both devices learn the same thing.
- These numbers call Epic's training code directly, on made-up poses. The next table is a training started in the editor.

### Inside the Unreal editor

Epic's own test asset (a biceps, Neural Morph local, 7 morphs), 1,000 steps, started by `editor/train_asset.py`:

| Where | Whole training | Loss at the end |
| --- | --- | --- |
| processor | 14.7 s | 0.03815 |
| card, first run | 76.4 s | 0.03815 |
| card, a later run | 30.5 s | 0.03815 |
| card, data kept on it | 24.3 s | 0.03815 |

- **It works and gives the same network.** The saved files differ by at most 0.000012, where the values go up to 227.
- **For a network this small the processor is faster.** Of the first 76.4 s, 26 s passed before the first step. The other table shows where the card wins:
  a whole body.
- Other jobs filled this PC's memory during these runs, so the times are rough.
- Vertex Delta trains on the same asset too: 1,000 steps in 10.5 s on the card. It has no processor time, because Epic's code for it always takes the card.
- The script reports a failure as a failure: a fault planted in the fourth step, and a request for the processor that Vertex Delta ignored, both came back as not trained.

## Set up

Needs about 6 GB. Python must be 3.11, as in the engine.

```powershell
C:/UE_5.8/Engine/Binaries/ThirdParty/Python3/Win64/python.exe -m venv C:/envs/ue-mldeformer-rocm
```

```powershell
C:/envs/ue-mldeformer-rocm/Scripts/python.exe -m pip install --index-url https://repo.amd.com/rocm/whl/gfx120X-all/ --extra-index-url https://pypi.org/simple -r constraints.txt torch==2.11.0+rocm7.13.0
```

`constraints.txt` holds the versions Epic pins for 5.8, except sympy, which this PyTorch needs newer. Other cards need their own folder in AMD's index in place of `gfx120X-all`. Then check the card. This compares its matrix products with the processor's:

```powershell
C:/envs/ue-mldeformer-rocm/Scripts/python.exe check_card.py
```

## Train in the editor

Do not point the editor at the environment above. Opening any ML Deformer asset makes the engine compare the environment with Epic's pinned list,
and every difference opens an Install window. Install would put NVIDIA's PyTorch over AMD's. With nobody at the window the editor waits for ever.
The engine leaves packages alone that lie outside the environment's own folder, so give it a small second environment that only points at the first.

Add the four packages Epic's list also names (nothing here uses them), so that none counts as missing:

```powershell
C:/envs/ue-mldeformer-rocm/Scripts/python.exe -m pip install --no-deps --index-url https://repo.amd.com/rocm/whl/gfx120X-all/ torchvision==0.26.0+rocm7.13.0 torchaudio==2.11.0+rocm7.13.0
```

```powershell
C:/envs/ue-mldeformer-rocm/Scripts/python.exe -m pip install --no-deps chardet==3.0.4 onnx==1.14.1
```

Then the second environment, 14 MB:

```powershell
C:/UE_5.8/Engine/Binaries/ThirdParty/Python3/Win64/python.exe -m venv C:/envs/ue-mldeformer-editor
```

```powershell
Set-Content -Encoding ascii C:/envs/ue-mldeformer-editor/Lib/site-packages/amd_torch.pth C:/envs/ue-mldeformer-rocm/Lib/site-packages
```

Set `UE_PIPINSTALL_PATH=C:/envs/ue-mldeformer-editor` before the editor starts, and in the project's `Config/DefaultEngine.ini`:

```ini
[/Script/PythonScriptPlugin.PythonScriptPluginSettings]
bRunPipInstallOnStartup=False
```

Never start the editor with `-ForcePipInstallOnInit`. The log then says "cannot update" for torch, torchaudio, torchvision and sympy. That is what
should happen.

With this set-up the engine's own list checker finds nothing left to install, and Epic's test asset trains on the card (table above).

**Vertex Delta stops with "Onnx file does not exist"** on any PyTorch from 2.9. PyTorch's export then wants the package `onnxscript`, and
the editor hides that error. `keep_old_onnx_exporter()` in `editor/train_asset.py` asks for the older export, which Epic wrote for.

`fast_data.py` keeps the poses on the card when they take at most half of its free memory. It gives the same batches in the same order
(`test_fast_data.py`). To use it in the editor, run this in its Python console before you press Train; it holds until the editor closes:

```python
import sys; sys.path.insert(0, "<this folder>"); import fast_data; fast_data.install()
```


## Measure again

```bash
bash bench_pair.sh C:/envs/ue-mldeformer-cpu/Scripts/python.exe cpu OUT
bash bench_pair.sh C:/envs/ue-mldeformer-rocm/Scripts/python.exe gpu OUT
bash bench_pair.sh C:/envs/ue-mldeformer-rocm/Scripts/python.exe gpu OUT --fast --tag fast
C:/envs/ue-mldeformer-rocm/Scripts/python.exe bench_compare.py OUT/local-cpu.json OUT/local-gpu-fast.json
```

The processor side is a second environment, made the same way with `-r constraints.txt torch==2.5.1` from PyPI alone.

## Known limits

- Never trained on a real character's body, so nothing here shows how good the bends look on one.
- `fast_data.py` was measured with Neural Morph only. For Vertex Delta its batches are tested, not a training; Nearest Neighbor keeps torch's loader.
- No mesh near the memory limit was tried.
- One card (gfx1201) and one engine version tried. AMD's Windows PyTorch is newer than the one Epic tests with.
- Do not use AMD's 7.2.1 release: it returned wrong rows from matrix products over 524,288 rows without an error. 7.13 is right at 1.2 million rows.
- The two sides run different PyTorch versions, because AMD has no 2.5.1 for this card.

## Upstream parts and licences

Nothing of theirs is copied into this folder.

| Part | Licence | How it is used |
| --- | --- | --- |
| Epic's training scripts | Unreal Engine EULA, all rights reserved | read from the user's own engine folder; not to be shipped with this |
| PyTorch, AMD build | BSD-3-Clause | installed from AMD's index |
| ROCm runtime and libraries | the packages state no licence; two parts carry a licence file | installed by you from AMD's index, not included here |
| NumPy, SciPy, scikit-learn | BSD | installed from PyPI |
