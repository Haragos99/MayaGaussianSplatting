# Maya Gaussian Splatting
## Training from Maya

> How to train a Gaussian Splatting model without leaving Maya: the menu, the training panel, what each setting does, and what to do when something goes wrong.

The panel runs the `gstrain` trainer as a separate process and watches the files it writes. How the training itself works is in [training-guide.md](training-guide.md).

---

## 1. One-time setup

1. **Create the trainer's Python environment.** Run this once, from the `training` folder, in PowerShell:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -e ".[train,dev]"
   ```

   Install a CUDA build of PyTorch if `pip` picked the CPU one (https://pytorch.org/get-started/locally/). Training on the CPU works, but is very slow.

2. **Build the plugin** in Visual Studio (configuration `x64-Release`). The build copies the UI scripts next to the `.mll`:

   ```text
   out/build/x64-Release/
       MayaGaussianSplatting.mll
       scripts/gs_menu.py
       scripts/train_gs_ui.py
       scripts/splat_to_mesh.py
   ```

   Close Maya before building. While Maya has the plugin loaded, the `.mll` is locked and cannot be overwritten.

3. **Load the plugin** in Maya: *Windows → Settings/Preferences → Plug-in Manager → Browse*, then pick the `.mll`. If Maya asks whether to trust the location, allow it. Tick *Auto load* to have it every session.

---

## 2. The Gaussian Splatting menu

Loading the plugin adds a **Gaussian Splatting** menu at the end of Maya's main menu bar. Unloading the plugin removes it. If the Maya window is narrow, the menu can be hidden behind the `»` button at the right end of the menu bar.

| Item | What it does |
| --- | --- |
| Create Splat Locator | Creates an empty splat locator |
| Load .ply... | Creates a splat locator showing a `.ply` file |
| Train from COLMAP... | Opens the training panel |
| Splat to Mesh... | Converts the selected splat locator into a polygon mesh |

<img src="../resources/doc_res/training/maya_menu_bar.png" alt="Maya menu bar with the Gaussian Splatting menu" width="900">

*Where to find it: the menu bar after loading the plug-in, with **Gaussian Splatting** near the right end.*

---

## 3. Training a model

1. Open **Gaussian Splatting → Train from COLMAP...**. The panel opens as a floating window; it can be docked like any Maya panel.
2. Choose the **COLMAP** project folder (the folder containing `sparse/0` and `images/`). **Output** suggests `<project>/gstrain_output`; change it to keep several runs.
3. Check the settings (section 4). For a first test, use fewer iterations and a smaller image size.
4. Click **Start training**.

While it runs:

- the progress bar and the metrics line show the iteration, loss, PSNR, splat count, SH degree and elapsed time;
- the status line shows events such as densification rounds;
- the preview shows a test photo as **target | render | error**;
- with *Load snapshots while training* on, a locator named `gsTrained_<output folder>` appears and updates with every snapshot.

When it finishes, the status line says `done` and the final model is loaded into the locator.

The settings are greyed out while the run is active; **Stop**, **Load into Maya** and **Open log** stay available. A full Maya window during a run, with the panel, the preview and the not yet [cleaned](training-guide.md#16-cleaning-for-maya) locator in the viewport, is in the [training diary, stage 13](training-diary.md#13-training-from-maya).

---

## 4. Panel settings

The settings are saved between Maya sessions.

### Scene

| Field | Meaning |
| --- | --- |
| COLMAP | The COLMAP project folder |
| Output | Where the model, previews and log are written |

### Training

| Field | Default | Meaning | Guide |
| --- | --- | --- | --- |
| Iterations | 7000 | Training length. 3DGS uses 30,000 for full quality | [7](training-guide.md#7-one-iteration) |
| Image size | 480 px | Long side of the training photos. Larger is sharper but slower | [2](training-guide.md#2-preparing-the-photos) |
| Strategy | default | `default` grows and prunes freely; `mcmc` keeps a fixed splat budget | [10](training-guide.md#10-density-control-default-strategy), [11](training-guide.md#11-density-control-mcmc-strategy) |
| SH degree | 3 | 0 = flat colour (smaller file), 3 = view-dependent colour | [9](training-guide.md#9-view-dependent-colour) |
| Up axis | COLMAP | Pick *Maya Y-up* if the model appears upside down | [14](training-guide.md#14-export) |
| Preview every | 250 iter | How often the preview image updates; 0 turns it off | [13](training-guide.md#13-measuring-quality) |

### Maya

| Field | Default | Meaning |
| --- | --- | --- |
| Snapshot every | 1000 iter | How often a `.ply` snapshot is exported; 0 turns it off. The last iteration is always exported |
| Load snapshots while training | on | Update the splat locator with every new snapshot |
| Load the result when finished | on | Load the final model when the run ends (`done` or `stopped`) |

### Advanced

Collapsed by default.

| Field | Default | Meaning |
| --- | --- | --- |
| Python | `training/.venv/Scripts/python.exe` | The Python that runs the trainer. It needs PyTorch, so it is not Maya's Python |
| Trainer | `training/` | The folder that contains the `gstrain` package |
| Extra args | — | Any other trainer option, for example `--cap-max 500000 --background random` |

<img src="../resources/doc_res/training/maya_panel_settings.png" alt="Settings part of the training panel" width="423">

*The three groups described above: **Scene** (the two folders), **Training** and **Maya**, with **Advanced** collapsed. The fields are greyed out because a run is active.*

---

## 5. Buttons

| Button | What it does |
| --- | --- |
| Start training | Checks the fields and starts the trainer |
| Stop | Finishes the current iteration, exports what is trained so far, and stops (state `stopped`). If the trainer does not react within 30 seconds, it is terminated |
| Load into Maya | Loads the final model, or the newest snapshot while training runs |
| Open log | Opens `train_log.txt`, the trainer's full console output |

**Which locator gets loaded:** the selected splat locator if there is one, otherwise the one this run already uses, otherwise a new one.

**Closing the panel does not stop training.** The run continues in the background; reopening the panel from the menu shows it again, including the progress so far.

<img src="../resources/doc_res/training/maya_panel_progress.png" alt="Buttons, progress bar, metrics and preview" width="423">

*During a run **Start training** is disabled. Below the buttons: iteration 150 of 7000, the state (`training`), loss, PSNR, splat count, SH degree and elapsed time, then the target | render | error preview.*

---

## 6. How the panel and the trainer talk

The panel never imports the trainer. It starts it as a separate process:

```text
<python> -m gstrain.cli train -s <COLMAP> -m <Output> --iterations ... --save-iterations ...
```

From then on, the two sides talk only through files in the output folder:

| File | Written by | Read by | Used for |
| --- | --- | --- | --- |
| `status.json` | trainer | panel | State: `starting`, `running`, `done`, `stopped`, `cancelled`, `error` |
| `progress.jsonl` | trainer | panel | Iteration, loss, PSNR, splat count, events |
| `previews/latest.jpg` | trainer | panel | The preview image |
| `point_cloud/iteration_N/point_cloud.ply` | trainer | locator | Snapshots |
| `point_cloud.ply` | trainer | locator | The final model |
| `train_log.txt` | panel (trainer output) | you | Diagnosing problems |
| `STOP` | panel | trainer | Graceful stop |

This keeps Maya responsive during a long run, keeps PyTorch out of Maya's Python, and makes the trainer usable from the command line in exactly the same way. Every file the trainer writes is replaced atomically, so the panel and the locator never read half a file.

---

## 7. When something goes wrong

| Problem | Fix |
| --- | --- |
| No Gaussian Splatting menu | Check the `»` button at the end of the menu bar. Otherwise look for a `Gaussian Splatting:` warning in the Script Editor; usually the `scripts` folder next to the `.mll` is missing, so rebuild |
| The build fails because the `.mll` cannot be written | Maya is still running with the plugin loaded; close it |
| "Trainer Python not found" | Create the venv (section 1), or set *Python* under *Advanced* |
| "No COLMAP model in ..." | The folder needs `sparse/0` (or the `cameras`, `images`, `points3D` files directly) |
| Status shows `error: ...` | Click **Open log**; the last lines say what failed |
| The model is upside down in Maya | Train again with *Up axis* = *Maya Y-up* |
| The model is surrounded by a cloud of noise | Clean it (training guide, [point 16](training-guide.md#16-cleaning-for-maya)) |
| Training is very slow | Lower *Image size* (e.g. 320), check that the log reports a CUDA device, or use fewer iterations |
| The GPU runs out of memory | Lower *Image size*, or use `mcmc` with a smaller cap (`--cap-max` in *Extra args*) |

The panel can also be opened without the menu, from the Script Editor (Python):

```python
import train_gs_ui
train_gs_ui.show()
```
