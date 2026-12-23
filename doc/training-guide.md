# Maya Gaussian Splatting
## How the training works

> What happens between a folder of photos and a `.ply` that the Maya plugin can display, explained one step at a time. Each point is self-contained: it says what the step does, how it works, which settings change it, and where the code lives.

The trainer is the `gstrain` package in [`training/`](../training). It is plain Python and PyTorch with no Maya dependency, and it can be started from the command line or from the Maya training panel ([training-in-maya.md](training-in-maya.md)). The history of how it was built is in [training-diary.md](training-diary.md).

The pictures use the **MeSP** capture (117 photos around one person's head) unless they say otherwise. The results and a [second scene](#results-and-a-second-scene) are shown at the end.

---

## At a glance

| # | Point | In one sentence |
| --- | --- | --- |
| 1 | [Input: a COLMAP project](#1-input-a-colmap-project) | Camera poses and a sparse point cloud, computed from the photos |
| 2 | [Preparing the photos](#2-preparing-the-photos) | Resize, remove lens distortion, hold out test views |
| 3 | [Starting splats](#3-starting-splats) | One Gaussian per COLMAP point |
| 4 | [What a splat is made of](#4-what-a-splat-is-made-of) | Position, size, rotation, opacity and colour, stored so that any value is valid |
| 5 | [Rendering a view](#5-rendering-a-view) | A differentiable tile rasterizer written in PyTorch |
| 6 | [Comparing with the photo](#6-comparing-with-the-photo) | L1 + SSIM loss |
| 7 | [One iteration](#7-one-iteration) | One photo, one render, one optimizer step |
| 8 | [Learning rates](#8-learning-rates) | Each parameter has its own step size |
| 9 | [View-dependent colour](#9-view-dependent-colour) | Spherical harmonics, one band at a time |
| 10 | [Density control: default strategy](#10-density-control-default-strategy) | Clone, split and prune, as in 3DGS |
| 11 | [Density control: MCMC strategy](#11-density-control-mcmc-strategy) | A fixed splat budget; dead splats are moved, not deleted |
| 12 | [Contribution pruning](#12-contribution-pruning) | Remove the splats that are hardly ever seen, then fine-tune |
| 13 | [Measuring quality](#13-measuring-quality) | PSNR and SSIM on photos the trainer never saw |
| 14 | [Export](#14-export) | The standard 3DGS `.ply` layout, optionally rotated to Maya's Y-up |
| 15 | [Run files, stop and resume](#15-run-files-stop-and-resume) | Files that let other tools follow and control a run |
| 16 | [Cleaning for Maya](#16-cleaning-for-maya) | Remove haze, unseen splats and the background |

The pipeline is a straight line, and steps 5 to 12 repeat for every iteration:

```text
COLMAP project -> photos + cameras -> starting splats
    -> [ render one view -> loss -> optimizer step -> density control ] x iterations
    -> point_cloud.ply -> (optional) clean -> Maya
```

<img src="../resources/doc_res/training/00_pipeline.png" alt="Pipeline from photos to a cleaned model in Maya" width="900">

*The whole pipeline on real data. The starting splats (3) look like fog; everything recognisable in 4 and 5 was learned by the optimizer.*

---

## 1. Input: a COLMAP project

Gaussian Splatting needs to know where each photo was taken from. COLMAP computes this from the photos themselves (structure from motion) and also produces a sparse 3D point cloud of the scene. The trainer reads both.

**What is read**

- `cameras.bin` / `.txt`: the lens of each camera (focal length, principal point, distortion)
- `images.bin` / `.txt`: the pose of every photo (rotation quaternion and translation)
- `points3D.bin` / `.txt`: the sparse points with their colour

**The one detail that matters most:** COLMAP stores the pose as world-to-camera. The camera centre in world space is therefore $C = -R^{\mathsf{T}} t$, not $t$. Getting this wrong puts every camera in the wrong place, and nothing trains.

Supported camera models: `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL` and `OPENCV`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `-s`, `--source` | (required) | COLMAP project root, or its `sparse/0` folder |
| `--images` | `<project>/images` | Folder with the photos |

Check what a project contains before training:

```powershell
.venv\Scripts\python.exe -m gstrain.cli stats -s C:\path\to\project
```

**Code:** [`colmap.py`](../training/gstrain/colmap.py), [`cameras.py`](../training/gstrain/cameras.py)

<img src="../resources/doc_res/training/01_colmap_input.png" alt="COLMAP points and cameras" width="900">

*COLMAP's output for MeSP: 10,895 sparse points and 117 cameras (blue, the arrow is the viewing direction). The points are dense on the head, where there is texture, and thin on the plain wall.*

### Why COLMAP matters so much

Everything after this step trusts COLMAP. The points are where the splats start, and the poses decide which pixel each splat is compared with. The optimizer moves splats, never cameras, so an error here cannot be trained away. Check it before training: project the points through each camera onto its photo. The dots must follow the hair, the face and the shoulders from every direction. With the translation used wrongly ($t$ as the camera position instead of $X_c = R X + t$) only 528 of 7,512 points stay in the frame, and none sit on the face. Nothing crashes, so this has to be checked by eye. The pictures of both cases are in the [training diary, stage 6](training-diary.md#6-reading-colmap).

---

## 2. Preparing the photos

Before training, every photo is turned into a clean training target.

1. **Resize.** The long side is scaled down to `--max-edge` pixels. The camera's focal length and principal point are scaled with it, so the projection stays exact.
2. **Remove lens distortion.** The renderer assumes a perfect pinhole camera, so each photo is rectified to that model. On the MeSP test scene the lens has `k1 = 0.025`, about 10 px of error at the image corners at full size. Without rectification the views disagree near the edges and the background goes blurry.
3. **Split train and test.** The photos are sorted by name and every 8th one is held out. The trainer never learns from these; they are only used to measure quality honestly (point 13).

| Setting | Default | Meaning |
| --- | --- | --- |
| `--max-edge` | 480 | Long image side in pixels. Higher is sharper, but slower and needs more GPU memory |
| `--max-views` | 0 (all) | Use only N evenly spaced photos, for quick tests |
| `--eval-hold` | 8 | Hold out every Nth photo for testing; 0 trains on all |

**Code:** [`dataset.py`](../training/gstrain/dataset.py), [`undistort.py`](../training/gstrain/undistort.py)

<img src="../resources/doc_res/training/02_undistort.png" alt="Lens rectification" width="900">

*The two photos look the same to the eye; the difference ×4 does not. It is zero at the centre and grows toward the corners, where thin edges such as the door frame and the coats light up.*

---

## 3. Starting splats

Training does not start from nothing. Every COLMAP point becomes one Gaussian:

- **position**: the point itself
- **size**: the mean distance to its 3 nearest neighbours, so dense areas start with small splats and sparse areas with large ones
- **rotation**: none (identity)
- **opacity**: 0.1, so the splats start faint and have to earn their visibility
- **colour**: the point's colour, stored as the first spherical-harmonic coefficient

The **scene extent** is also computed here: the radius of the camera positions × 1.1. The position learning rate and the size thresholds of density control are multiplied by it, so the same settings work for a scene measured in centimetres or in metres.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--max-points` | 0 (all) | Use only N of the COLMAP points as starting splats |

With `--strategy mcmc` the start is different: opacity 0.5 and size × 0.1 (point 11).

**Code:** [`model.py`](../training/gstrain/model.py), `scene_extent` in [`train.py`](../training/gstrain/train.py)

<img src="../resources/doc_res/training/03_initial_splats.png" alt="Starting splats from two cameras" width="900">

*Middle: what the optimizer starts with. Large, faint, overlapping splats average into a fog. Right: the same splats shrunk to 1/5 and made opaque, only to show where they are. That variant is not used for training.*

---

## 4. What a splat is made of

Each Gaussian has a handful of trainable values. They are stored in a form where **any number the optimizer produces is valid**, and an activation turns them into the real value:

| Parameter | Stored as | Activation | Why |
| --- | --- | --- | --- |
| Position | $x, y, z$ | none | Any position is valid |
| Size | $\log s$ (3 axes) | $\exp$ | Size can never become zero or negative |
| Rotation | quaternion | normalize | Any 4 numbers become a valid rotation |
| Opacity | logit | sigmoid | Always between 0 and 1 |
| Colour | SH coefficients | SH evaluation + 0.5 | See point 9 |

The 3D shape of a splat is its covariance, built from rotation and size exactly as in the Maya renderer:

$$\Sigma = R S S^{\mathsf{T}} R^{\mathsf{T}}$$

These stored values are also what goes into the `.ply` file. That is why the Maya plugin applies the same activations when it loads a file.

**Code:** [`model_torch.py`](../training/gstrain/model_torch.py), [`geometry/`](../training/gstrain/geometry)

What the optimizer actually produces in a trained model: **opacity** piles up at both ends: many splats are almost transparent (haze, removed by [`clean`](#16-cleaning-for-maya)) and a smaller group is almost solid. **Size** is spread over several powers of ten, which is why it is stored as a logarithm. **Shape**: the longest axis is typically a few times the shortest, so most splats are flat or stretched ellipsoids, not spheres.

---

## 5. Rendering a view

The renderer draws the splats from one camera, and it is **differentiable**: after the image is compared with the photo, PyTorch can tell every splat how to change to make the image closer. It is written in plain PyTorch (no custom CUDA kernel), in four stages:

1. **Project** every splat centre into the image. Splats behind the near plane (0.2) are skipped.
2. **2D shape.** The 3D covariance becomes a 2D ellipse, $\Sigma_{2D} = J W \Sigma W^{\mathsf{T}} J^{\mathsf{T}}$, where $J$ is the projection's Jacobian. Two safety measures from 3DGS:
   - the Jacobian is clamped to 1.3 × the field of view, so splats at the image border do not explode;
   - **0.3 px² is added** to the ellipse, so no splat is smaller than about a pixel (anti-aliasing).
3. **Bin into tiles.** The image is split into 16 × 16 px tiles. Each splat is listed in every tile its footprint touches. The footprint ends where its alpha would fall below 1/255, so faint splats get small boxes.
4. **Blend.** In every tile the splats are sorted front to back and alpha-blended:

$$C = \sum_i c_i \, \alpha_i \, T_i + T_{\text{final}} \cdot \text{background}, \qquad T_i = \prod_{j<i} (1 - \alpha_j)$$

   Alpha is capped at 0.99, and a pixel stops once it is opaque (transmittance below 1e-4). Pixels are sampled at their centres ($i + 0.5$), the COLMAP convention.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--background` | black | `black`, `white` or `random`. `random` draws a new colour every iteration, so splats cannot hide holes behind a fixed background |
| `tile_chunk`, `depth_chunk` in `TrainConfig` | 64, 256 | Lower these if the GPU runs out of memory |

**Code:** [`render/`](../training/gstrain/render): `projection.py`, `covariance.py`, `binning.py`, `rasterizer.py`, `renderer_torch.py`

<img src="../resources/doc_res/training/05_render_stages.png" alt="Render stages" width="900">

*The four stages for one view of a trained model. In the tile map, the head's outline and hair need the most splats (up to 1,524 in one tile), the plain wall very few (78). This uneven load is why a fixed per-tile limit caused [square artifacts](training-diary.md#9-densification).*

---

## 6. Comparing with the photo

The rendered image is compared with the photo using the 3DGS loss:

$$\mathcal{L} = (1 - \lambda)\, L_1 + \lambda \,(1 - \text{SSIM}), \qquad \lambda = 0.2$$

- **L1** is the average absolute colour difference per pixel. It gets the colours right.
- **SSIM** compares local structure (edges, texture) in small windows. It gets the detail right.

With the MCMC strategy, two small penalties are added (point 11).

| Setting | Default | Meaning |
| --- | --- | --- |
| `lambda_dssim` in `TrainConfig` | 0.2 | Weight of the SSIM part |

**Code:** [`loss.py`](../training/gstrain/loss.py)

<img src="../resources/doc_res/training/06_training_curves.png" alt="Loss and test PSNR over a 7000-iteration run" width="900">

*Top: the loss. The pale line jumps because each value comes from a different photo; the dark line is its running mean. Bottom: PSNR on the held-out photos, measured every 500 iterations. Both show the opacity reset at 3000: the loss spikes and PSNR falls to 6.5 dB, then both recover. Dotted lines mark new colour bands.*

---

## 7. One iteration

```text
pick the next training photo (every photo once per epoch, in a new random order)
render it from that photo's camera
loss = 0.8 * L1 + 0.2 * (1 - SSIM)   (+ MCMC penalties)
backward pass, then one Adam step
density control, when it is scheduled (points 10-12)
every 1000 iterations: one more colour band (point 9)
```

One photo per iteration is the 3DGS way. An early version rendered all photos every iteration and averaged them; that made 1000 iterations take about 1 h 40 min instead of about 2 minutes, and the 3DGS schedules no longer fitted (see the diary).

| Setting | Default | Meaning |
| --- | --- | --- |
| `--iterations` | 7000 | Number of iterations. 3DGS uses 30,000 for full quality |
| `--seed` | 0 | Random seed: photo order, split noise, random background |

**Code:** `train()` and `ViewSampler` in [`train.py`](../training/gstrain/train.py)

On the same held-out view, most of the gain comes while splats are being added: +6.3 dB from iteration 500 to 2000, then +3.0 dB over the remaining 5000 iterations.

### Comparing iteration steps

<img src="../resources/doc_res/training/07_iteration_steps.png" alt="The same held-out view at every 1000 iterations" width="900">

*One test photo (top left) and the model's render of it as training goes on. **1000:** the face is there, the wall and door are still smeared. **2000:** edges are sharp. **3000:** measured right after the opacity reset, so almost everything is transparent. This is expected. **4000 to 7000:** the splat count no longer changes (195,264), and the remaining splats are only refined, from 27.5 to 28.6 dB.*

---

## 8. Learning rates

Each parameter group moves at its own speed (the 3DGS values):

| Parameter | Learning rate |
| --- | --- |
| Position | 1.6e-4 → 1.6e-6 × scene extent, decaying logarithmically over the run |
| Size | 5e-3 |
| Rotation | 1e-3 |
| Opacity | 5e-2 |
| Colour, band 0 | 2.5e-3 |
| Colour, higher bands | 2.5e-3 / 20 |

The position rate is the only one that decays: big moves early, fine adjustment at the end. It is multiplied by the scene extent (point 3), so it means the same in any unit.

**Code:** `TrainConfig`, `create_optimizer` and `update_position_lr` in [`train.py`](../training/gstrain/train.py)

In a real run the position rate, as logged, falls from 9.0e-4 to 9.1e-6, a factor of 100. It is the same percentage drop every iteration, which is a straight line on a logarithmic axis. The values include the scene extent (about 5.6 for MeSP).

---

## 9. View-dependent colour

A splat's colour can change with the viewing direction, which is what makes skin, metal and glossy surfaces look right. The colour is stored as **spherical harmonics (SH)**:

| Degree | Coefficients per colour channel | What it can show |
| --- | --- | --- |
| 0 | 1 | One flat colour |
| 1 | 4 | A simple light-to-dark direction |
| 2 | 9 | Softer highlights |
| 3 | 16 | The 3DGS default, sharper view-dependent effects |

Training starts with degree 0 only and **adds one band every 1000 iterations**. The geometry settles first, and only then can the colour start to depend on direction.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--sh-degree` | 3 | Highest degree. 0 gives a smaller file with flat colours |
| `--sh-degree-interval` | 1000 | Iterations between bands |

**Code:** [`sh.py`](../training/gstrain/sh.py), `oneup_sh_degree` in [`model_torch.py`](../training/gstrain/model_torch.py)

<img src="../resources/doc_res/training/diary_10_sh_bands.png" alt="Band 0 only, degree 3, and their difference" width="900">

*A trained degree-3 model, drawn with only band 0 (left) and with all bands (middle). The difference ×4 (right) is strongest on skin and hair, where the light depends on the viewing direction. It shows what the higher bands hold; a model trained with `--sh-degree 0` would compensate differently.*

---

## 10. Density control: default strategy

The COLMAP points are far too few and in the wrong places to describe the scene. **Adaptive density control** adds splats where the image is still wrong and removes the useless ones. This is `--strategy default`, the original 3DGS method.

**Every 100 iterations, from iteration n/60 until half of the run:**

- **Find splats that want to grow.** For every splat, the gradient of its screen position is averaged over the views that saw it. A large gradient means "this area is still wrong". The threshold is 2e-4.
- **Clone** small ones (size ≤ 1 % of the scene extent): a copy is placed at the same spot, so detail can be added.
- **Split** large ones: two smaller children (size / 1.6) are placed inside the parent, so a blurry blob can become sharper.
- **Prune** splats with opacity below 0.005. After the first opacity reset, splats larger than 10 % of the scene extent are pruned too.

**Opacity reset, every 3000 iterations** (only while densifying): all opacities are pushed down to 0.01. Splats the image really needs recover within a few hundred iterations; useless ones stay faint and get pruned. Runs shorter than about 6000 iterations have no reset.

The schedule scales with the run length and is printed at the start of every run:

| Iterations | Densify rounds | Opacity reset | Size pruning |
| --- | --- | --- | --- |
| 1000 | 4 (100 … 400) | off | off |
| 5000 | 24 (100 … 2400) | off | off |
| 7000 | 33 (200 … 3400) | 3000 | 3100 … 3400 |
| 30000 | 144 (600 … 14900) | 3000, 6000, 9000, 12000 | from 3100 (as in 3DGS) |

**Safety:** a round that prunes more than 25 % of all splats prints a `WARNING` line. That is the signature of the collapse described in the diary.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--strategy` | default | `default` or `mcmc` |
| `--max-gaussians` | 2,000,000 | Splat budget; above it, only the highest-gradient candidates grow |
| `--max-screen-fraction` | off | Also prune splats wider than this fraction of the image (e.g. `0.15`). Off on purpose, see the diary |

**Code:** [`densification.py`](../training/gstrain/densification.py), [`strategy.py`](../training/gstrain/strategy.py)

<img src="../resources/doc_res/training/10_densify.png" alt="Splat count over a 7000-iteration run" width="900">

*Splats grow from 10,895 in 33 rounds. The drop right after the opacity reset at iteration 3000 is the reset doing its job: splats that did not recover are pruned.*

That one round removes more than a quarter of the splats (about 231k → 167k), enough to set off the warning below. In this run it was healthy: growth resumed and test PSNR reached 28.6 dB. Treat the warning as a prompt to check PSNR and the preview, not as proof of a collapse.

---

## 11. Density control: MCMC strategy

`--strategy mcmc` follows *3D Gaussian Splatting as Markov Chain Monte Carlo* (Kheradmand et al. 2024). It is the better choice when the number of splats has to stay bounded, for an 8 GB GPU or a small file for Maya.

- **Fixed cap.** The splat count grows by 5 % every 100 iterations until it reaches `--cap-max`, and then stays there.
- **Relocation instead of deletion.** Splats whose opacity drops below 0.005 are moved onto useful splats. Their opacity and size are chosen so the rendered image does not change at the moment of the move.
- **Two small penalties** (0.01 each, added to the loss) on opacity and on size. Useless splats fade, and splats cannot grow into large blurry blobs.
- **Position noise** for nearly transparent splats lets them escape bad spots instead of becoming floaters.
- **No opacity resets.**

| Setting | Default | Meaning |
| --- | --- | --- |
| `--cap-max` | 300,000 | Maximum number of splats |

**Code:** [`strategy_mcmc.py`](../training/gstrain/strategy_mcmc.py)

<img src="../resources/doc_res/training/11_default_vs_mcmc.png" alt="PSNR, splat count and renders for both strategies" width="900">

*Office scene, same photos and image size, one run of each. **Top left:** test PSNR. `default` is ahead early but drops at its opacity reset; `mcmc` has no reset and climbs steadily. **Top right:** `default` grows fast and then prunes; `mcmc` grows by 5 % per round up to its cap of 300,000. **Bottom:** the same test view.*

At iteration 4000 `default` leads (29.4 against 28.6 dB) but uses 286,311 splats against 166,318. `mcmc` reaches 31.5 dB at 7000. The `default` run was stopped at 4040, so this does not show which would win at 7000.

---

## 12. Contribution pruning

Optional, after training (*LightGaussian*, Fan et al. 2024). Every training photo is rendered once more and each splat's total contribution is added up: $\sum T \cdot \alpha$ over all pixels, meaning how visible it is times how much it is not hidden behind others. The weakest fraction is deleted, and the rest is fine-tuned for a few hundred iterations to close the gaps.

The result is a smaller `.ply` with little quality loss.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--prune-contribution` | 0 (off) | Fraction to delete, e.g. `0.3` |
| `--prune-finetune` | 500 | Fine-tune iterations after pruning |

**Code:** `splat_contribution` and `prune_by_contribution` in [`strategy.py`](../training/gstrain/strategy.py)

<img src="../resources/doc_res/training/12_contribution.png" alt="Cumulative contribution of splats sorted from weakest to strongest" width="900">

*Measured on the trained MeSP model over its training photos. The curve stays near zero for a long time: the weakest half of the splats makes only 0.8 % of the images, while the strongest 10 % make over 80 %. This is why many splats can be removed with little visible change. Contribution is not the same as quality loss, so the fine-tune afterwards is still needed.*

---

## 13. Measuring quality

The loss of the current training photo is a poor progress signal, because it changes with every photo. Quality is measured on the **held-out test photos** (point 2) instead:

| Metric | Meaning | Good values |
| --- | --- | --- |
| PSNR | Pixel accuracy, in dB; higher is better | 20 = recognisable, 25 = good, 30+ = very good |
| SSIM | Structural similarity, 0 to 1 | 0.8+ is good |
| L1 | Mean absolute colour error | Lower is better |

They are computed every `--eval-every` iterations and at the end, written to `progress.jsonl` and `metrics.json`, and shown in the Maya panel.

**Reference results** (MeSP scene, 117 photos, RTX 3060 Ti):

| Run | Setting | Test PSNR | Test SSIM | Splats | Time |
| --- | --- | --- | --- | --- | --- |
| Old trainer | 1000 it., 240×135 | 17.4 | 0.68 | 23,003 | 157 s |
| Current | 1000 it., 240×135 | 25.3 | 0.86 | 18,895 | 113 s |
| Current | 7000 it., 480×270 | 28.6 | — | 195,264 | — |

| Setting | Default | Meaning |
| --- | --- | --- |
| `--eval-every` | 500 | Test-view evaluation interval |
| `--preview-every` | 500 | Save a target / render / error image of a test view |

**Code:** `evaluate` in [`train.py`](../training/gstrain/train.py), [`preview.py`](../training/gstrain/preview.py)

<img src="../resources/doc_res/training/13_preview.png" alt="Preview image" width="900">

*Target, render and error ×4 on a held-out photo at iteration 7000. The error sits on edges and fine detail (hair, eyes, necklace); flat areas are almost black.*

---

## 14. Export

The model is written as a binary little-endian `.ply` in the **standard 3DGS layout**, so it also opens in other viewers:

```text
x y z  nx ny nz  f_dc_0..2  f_rest_0..44  opacity  scale_0..2  rot_0..3
```

The values are stored as trained (log size, logit opacity, raw SH), as described in point 4.

- **Up axis.** COLMAP's world is Y-down. `--up-axis maya-y` rotates the scene 180° about X when writing, so it stands upright in Maya. Positions and orientations are rotated; the higher SH bands are not (the base colour is unaffected).
- **Snapshots.** Besides the final `point_cloud.ply`, a copy is written to `point_cloud/iteration_N/point_cloud.ply` for every `--save-iterations` entry and for the last iteration. The Maya panel uses these to update the viewport while training runs.
- **Safe writing.** Every file is written as `<name>.tmp` and then renamed, so Maya never loads a half-written file.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--up-axis` | colmap | `colmap` or `maya-y` |
| `--save-iterations` | 7000 30000 | Extra snapshots |

Check a written file the way the Maya plugin will read it:

```powershell
.venv\Scripts\python.exe -m gstrain.cli verify C:\path\to\output\point_cloud.ply
```

**Code:** [`export_ply.py`](../training/gstrain/export_ply.py)

Plotted from the side with +Y up as Maya shows it, the part of the MeSP capture that was walked over the head hangs *below* it in COLMAP coordinates. After the 180° rotation about X, $(x, y, z) \to (x, -y, -z)$, it is above.

---

## 15. Run files, stop and resume

Everything a run produces is in the output folder (`-m`). Several of these files exist so that **other programs can follow and control the run** without importing the trainer; this is how the Maya panel works.

| File | Content |
| --- | --- |
| `point_cloud.ply` | Final model |
| `point_cloud/iteration_N/point_cloud.ply` | Snapshots |
| `progress.jsonl` | One JSON line every `--log-every` iterations (loss, PSNR, splats, learning rate, SH degree, time), test metrics, and events such as densify rounds |
| `status.json` | `starting`, `running`, `done`, `stopped`, `cancelled` or `error` (with the message) |
| `previews/iter_NNNNNN.jpg` | Preview images |
| `previews/latest.jpg` | Copy of the newest preview at a fixed path, for viewers |
| `metrics.json` | Final test metrics, splat count, time, `stopped_early` |
| `cfg_args.json` | The options used; `clean` reads it |
| `chkpntN.pt` | Checkpoints, if enabled |

**Stopping.** Creating an empty file named `STOP` in the output folder ends the run after the current iteration. The trainer still exports everything and writes `status: stopped`. Ctrl+C also stops it, but writes `cancelled` and does not export. A `STOP` file left over from an earlier run is deleted at start.

**Resuming.** With `--checkpoint-every N`, the full training state (splats and optimizer) is saved every N iterations; `--resume chkpntN.pt` continues from there with the same iteration count.

**Windows note.** `status.json`, `latest.jpg` and the `.ply` files are replaced by rename. If another program has the file open at that moment, Windows refuses the rename, so the trainer retries for up to a second instead of crashing.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--log-every` | 10 | Progress line interval |
| `--checkpoint-every` | 0 (off) | Checkpoint interval |
| `--resume` | — | Checkpoint to continue from |

**Code:** [`run_log.py`](../training/gstrain/run_log.py), [`cli.py`](../training/gstrain/cli.py), [`checkpoint.py`](../training/gstrain/checkpoint.py)

The Maya panel reads these files while training runs: the progress bar and the metrics line come from `progress.jsonl`, the state text from `status.json`, the preview from `previews/latest.jpg`, and **Stop** creates the `STOP` file. A picture of the panel is in [training-in-maya.md](training-in-maya.md#5-buttons).

---

## 16. Cleaning for Maya

A model trained on photos of a room also contains **the room**, and a lot of nearly invisible junk splats. From the photo positions they do not show; orbiting in Maya they look like a noisy cloud around the subject. `clean` writes a smaller copy and never changes the trained file.

Three filters; a splat is kept only if it passes all of the switched-on ones:

1. **Opacity**: splats below 5 % opacity are removed. They form the haze seen from the side.
2. **Contribution**: the training photos are rendered, each splat's share of them is measured (as in point 12), and the fewest strongest splats that together make 99 % of the images are kept.
3. **Crop** (off by default): the **subject** is found as the point all cameras look at, and only splats within `crop radius × median camera distance` of it are kept.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--min-opacity` | 0.05 | 0 = off |
| `--keep-contribution` | 0.99 | 1 = off |
| `--crop-radius` | 0 (off) | e.g. `0.5` keeps the subject and removes the room |

Result on the MeSP scene:

| Command | Splats | File |
| --- | --- | --- |
| trained model | 195,264 | 46.2 MB |
| `clean <run>` | 77,871 | 18.4 MB |
| `clean <run> --crop-radius 0.5` | 13,324 | 3.2 MB |

```powershell
.venv\Scripts\python.exe main.py clean C:\path\to\output --crop-radius 0.5
```

**Code:** [`clean.py`](../training/gstrain/clean.py)

<img src="../resources/doc_res/training/16_clean.png" alt="Clean before and after" width="900">

*Top: from a photo position, plain `clean` removes 60 % of the splats with hardly a visible change. Bottom: orbited 40°. Cropping removes the room, but some haze stays around the head.*

---

## Results and a second scene

<img src="../resources/doc_res/training/final_reference_vs_model.png" alt="Reference photos next to the trained models" width="900">

*Two held-out photos of MeSP (never trained on), each next to a short run and a full run, both rendered at 480 px. Mean test PSNR over all 15 held-out photos: **25.3 dB** after 1,000 iterations at 240 px (18,895 splats) and **28.6 dB** after 7,000 iterations at 480 px (195,264 splats). The dB value under each picture is for that photo only.*

The same pipeline on another capture: 137 photos of a person at a desk in an office. This run used the 7000-iteration schedule and was stopped at iteration 4040 with a test PSNR of 29.6 dB (286,311 splats). A `--strategy mcmc` run on the same photos reached 31.5 dB after the full 7000 iterations (300,000 splats), see [point 11](#11-density-control-mcmc-strategy).

COLMAP found 30,161 points, almost three times as many as for MeSP, because the office has far more texture. The other steps behave as on MeSP. The lens is milder (`k1 = 0.014`, corner pixels move by 7 px). The 30,161 starting splats give the same brown-grey fog. The densification schedule is the same: 33 rounds and one reset at 3000, and stopping at 4040 lost no splats, since densification had ended at 3400. Test PSNR climbs 21.2 → 27.8 → 29.4 dB at iterations 500, 2000 and 4000.

<img src="../resources/doc_res/training_me2/16_clean.png" alt="Clean before and after on the office scene" width="900">

*286,311 splats (67.7 MB) → `clean`: 139,842 (33.1 MB) → `clean --crop-radius 0.5`: 33,128 (7.8 MB). The crop isolates the person cleanly here.*

<img src="../resources/doc_res/training/07_office_steps.png" alt="Office scene at every 500 iterations" width="900">

*Iteration steps on the office scene. **500:** the person is recognisable, the furniture is a blur. **1000 to 2500:** monitors, chair and shelf appear as splats are added. **3000:** the opacity reset. **4000:** 29.4 dB.*

---

## Known limits

- Every pixel is rendered by plain PyTorch, without a custom CUDA kernel, so very high resolutions or millions of splats are slow.
- `--up-axis maya-y` does not rotate the higher SH bands.
- Haze directly around the subject cannot be removed by `clean`, because it is inside the crop and visible in the photos. Training on masked photos, or the MCMC strategy, are the next things to try.
- Possible next steps: the 3D size filter from Mip-Splatting, and AbsGS-style densification (this needs per-pixel gradients from a custom backward pass).

## References

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023
- Kheradmand et al., *3D Gaussian Splatting as Markov Chain Monte Carlo*, 2024
- Fan et al., *LightGaussian: Unbounded 3D Gaussian Compression*, 2024
- Zwicker et al., *EWA Splatting*, 2002
