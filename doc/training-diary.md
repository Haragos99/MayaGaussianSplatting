# Maya Gaussian Splatting
## Training diary

> How the Gaussian Splatting trainer was built, milestone by milestone, from the git history: what was added, what went wrong, and what was learned. It continues the [development diary](development-diary.md), which covers the Maya renderer (stages 01–05).

How the finished trainer works is explained in [training-guide.md](training-guide.md); how to use it from Maya is in [training-in-maya.md](training-in-maya.md).

---

## At a glance

| Stage | Dates | Focus | Result |
| --- | --- | --- | --- |
| 06 | 25–27 Sep 2026 | Reading COLMAP | Cameras and points of a real capture, checked by projecting them |
| 07 | 27–30 Sep 2026 | A differentiable renderer | Splats drawn by NumPy, then by PyTorch on the GPU |
| 08 | 30 Sep – 3 Oct 2026 | The first training loop | Loss, previews and a `.ply` export: the first trained model |
| 09 | 4 Oct – 8 Nov 2026 | Densification | Splats are added and removed; square artifacts found and fixed |
| 10 | 14 Nov 2026 | Training like 3DGS | Old trainer's features ported, two strategies, the splat collapse fixed |
| 11 | 14 Nov 2026 | Cleaning for Maya | Haze, unseen splats and the room removed from a trained model |
| 12 | 14 Nov 2026 | A test suite | 115 tests on synthetic data |
| 13 | 26 Nov 2026 | Training from Maya | Menu, training panel, live viewport updates |

---

## 6. Reading COLMAP

*Commits: `c1a9e71` add requirements, `dba54da` add colmap data loader, `6784b3f` add training cameras, `63a198e` fix camera projection, `84a1df0` add 3D scene and projection visualization*

The renderer in Maya could display a trained Gaussian Splatting file, but there was no way to make one. The next goal was a trainer of our own, and that starts with the input: a COLMAP reconstruction, which gives the pose of every photo and a sparse point cloud.

The training code went into its own Python package, `training/gstrain`, with its own virtual environment. It has **no Maya dependency**: training needs PyTorch and a GPU, Maya's Python has neither, and a long training run must not freeze Maya.

The first steps were the COLMAP reader (binary and text formats), camera objects, and a visual check: project the 3D points into each photo and draw them on top. If the dots land on the right features, the poses are understood correctly.

### Notes: the pose convention

COLMAP stores each pose as **world-to-camera**. The camera centre is therefore $C = -R^{\mathsf{T}} t$, not $t$. The first projection was wrong for exactly this kind of reason and had to be fixed (`63a198e`), and the 3D plot of points and cameras (`84a1df0`) made the mistake easy to see.

**Development lesson:** in a pipeline that ends in an optimizer, a wrong camera does not crash anything. It just never trains. A visual check of the input is worth building before anything else.

<!-- IMAGE: training/diary_06_projection.png - COLMAP points projected onto a photo (dots on the matching features)
<img src="../resources/doc_res/training/diary_06_projection.png" alt="COLMAP points projected onto a photo" width="900">
-->

<!-- IMAGE: training/diary_06_scene.png - 3D plot of the point cloud and the camera positions
<img src="../resources/doc_res/training/diary_06_scene.png" alt="3D plot of points and cameras" width="900">
-->

---

## 7. A differentiable renderer

*Commits: `a49e9a9` add rasterize GS and model (experiment), `0768823` GPU support with PyTorch, `82d83ff` PyTorch camera and quaternion, `452dc18` remove the duplication, `368389f` add torch version of render, `0fa3798` add max radius for the render*

Training means rendering the splats, comparing the result with a photo, and pushing the error back into every splat. The renderer therefore has to be **differentiable**.

The first renderer was a NumPy experiment (`a49e9a9`): simple, slow, and easy to check by hand. It was kept as `renderer_numpy.py` and later became the reference the GPU renderer is tested against. Then the model, the camera and the quaternion maths were rewritten for PyTorch (`0768823`, `82d83ff`), and the renderer was split into the stages it still has (`368389f`):

| Stage | File |
| --- | --- |
| Project splat centres into the image | `render/projection.py` |
| Turn the 3D covariance into a 2D ellipse | `render/covariance.py` |
| Sort splats into 16 × 16 px tiles | `render/binning.py` |
| Alpha-blend each tile front to back | `render/rasterizer.py` |

A maximum splat radius (`0fa3798`) kept a few huge splats from landing in every tile and using up all the memory.

**Development lesson:** keeping a slow, obvious reference implementation next to the fast one paid off many times later, every time the fast one had to be changed.

<!-- IMAGE: training/diary_07_first_render.png - the first render of the starting splats from one camera, next to the photo
<img src="../resources/doc_res/training/diary_07_first_render.png" alt="First render of the starting splats" width="900">
-->

---

## 8. The first training loop

*Commits: `8cc7c69` target image load and resize, `c394d9f` training with loss function, `10b724c` progress bar, `12806ad` preview of the training, `afe619d` export ply, `e2909e9` training for all views, `6a03dac` resizable target images*

With a renderer in place, the loop could be closed: load the photos at a chosen size, render, compute the 3DGS loss ($0.8 \cdot L_1 + 0.2 \cdot (1 - \text{SSIM})$), and run Adam. A progress bar, side-by-side preview images, and a `.ply` exporter in the standard 3DGS layout followed on the same day, so the first trained model could be opened in Maya.

### Notes: all views at once was a wrong turn

`e2909e9` changed the loop to render **every photo in every iteration** and average the gradients. It looked more stable, but it was a mistake that only became clear later:

- one iteration on MeSP (117 photos) took about 6 s, so 1000 iterations took about **1 h 40 min** instead of a few minutes;
- all 3DGS settings (densify every 100 iterations, opacity reset every 3000, 30,000 iterations in total) assume **one photo per iteration**, so none of them fitted.

Stage 10 went back to one shuffled photo per iteration.

**Development lesson:** when following a paper, the schedule and the loop structure belong together. Changing one silently invalidates the other.

<!-- IMAGE: training/diary_08_first_model.png - the first trained model, as a preview (target / render / error) or in Maya
<img src="../resources/doc_res/training/diary_08_first_model.png" alt="First trained model" width="900">
-->

---

## 9. Densification

*Commits: `b27fc1b` add densification to the training, `3fcffff` start fixing the densification (splat splits), `b0da4bf` add readme to the training*

A trained model built only from the COLMAP points stays blurry: there are too few splats, in the wrong places. **Adaptive density control** from 3DGS fixes this. Splats whose screen position keeps receiving large gradients are cloned (if small) or split (if large), and transparent ones are pruned (`b27fc1b`).

Getting this right took a month. The main problems found and fixed in `3fcffff`:

- **Square blocks in the image.** The rasterizer capped each tile at 256 splats and cut every splat off with a hard 3σ box. Both produced visible tile-shaped seams. The cap was removed, and each footprint now ends exactly where its alpha falls below 1/255.
- **Noisy splits.** The random offsets of split children used the global random generator; they are now seeded per round, so runs are reproducible.

### Notes: the optimizer has to follow the splats

Adam keeps two running averages for every parameter of every splat. When densification adds or removes splats, those averages have to be added or removed with them, in the same order; a cloned splat starts with fresh state. Getting this wrong does not raise an error, it just makes the new splats move erratically, so all of it lives in one place in [`densification.py`](../training/gstrain/densification.py).

The training README (`b0da4bf`) recorded the state of the trainer at this point.

<!-- IMAGE: training/diary_09_tile_seams.png - render with the square tile artifacts, next to the fixed render
<img src="../resources/doc_res/training/diary_09_tile_seams.png" alt="Tile seams before and after the fix" width="900">
-->

---

## 10. Training like 3DGS

*Commit: `aa4041a` train like 3DGS: port CLI features, add strategies (MCMC, default 3DGS), fix splat collapse*

An older trainer existed (`training/old_training`, now kept only as a read-only reference). A side-by-side comparison showed that the new trainer had a cleaner renderer and densification, but had lost five things that affect image quality:

1. lens distortion was ignored (MeSP: about 10 px at the image corners);
2. all photos were rendered every iteration (stage 8);
3. no 0.3 px anti-aliasing blur on the 2D ellipse;
4. a weaker start: 8 % of the splats started at size zero, opacity started at 0.5 instead of 0.1, and half of the points were dropped;
5. no view-dependent colour (spherical harmonics).

This milestone ported all of them back, together with what a usable tool needs: held-out test photos with PSNR and SSIM, the run files (`progress.jsonl`, `status.json`, `metrics.json`), checkpoints and `--resume`, `.ply` snapshots, `--up-axis maya-y`, and a proper command line (`train`, `verify`, `stats`).

Two density-control **strategies** were added: `default` (3DGS clone / split / prune) and `mcmc` (*3DGS as Markov Chain Monte Carlo*: a fixed splat budget, dead splats relocated instead of deleted). **Contribution pruning** (*LightGaussian*) can shrink a finished model.

### Notes: the splat collapse

The first full run at 480 px trained normally until iteration 800 (test PSNR 20.8 dB). Then the background turned black, the face went dark, and test PSNR stayed at 6–7 dB for the rest of the run.

The log line of iteration 900 showed what happened: `densify 38182 -> 20779 splats (... pruned 18281 [opacity 7244, screen 10935, world 102])`. Two short runs isolated the cause:

| Run (480 px) | it. 700 | 800 | 900 | 1000 | 1300 |
| --- | --- | --- | --- | --- | --- |
| SH off (SH ruled out) | 20.8 | 6.3 | 6.5 | 6.4 | **6.7** |
| no screen-size pruning | 20.8 | 6.3 | 15.7 | 18.3 | **21.1** |

(The dip at 800 comes right after an opacity reset and is expected.)

- **Screen-size pruning** ("delete splats larger than 20 px on screen") was on by default. At 480 px, the splats covering walls and background are larger than that, so 10,935 were deleted in one round, and every later round deleted whatever grew back.
- **It started far too early.** The opacity reset came at iteration 800, after only 7 densify rounds. 3DGS resets first at 3000, after 25.

The fix: screen-size pruning is **off by default** (as in gsplat), and can be switched on relative to the image size with `--max-screen-fraction`. Opacity resets follow the 3DGS clock, every 3000 iterations. Any round that prunes more than 25 % of all splats now prints a `WARNING`.

| Iteration | 500 | 1000 | 1500 | 2000 |
| --- | --- | --- | --- | --- |
| Test PSNR before the fix | 19.3 | 6.4 | 6.8 | 7.1 |
| Test PSNR after the fix | 19.3 | 23.0 | 24.7 | **25.6** |

**Result.** At the same settings as the old trainer (1000 iterations, 240×135), test PSNR went from 17.4 to **25.3 dB**, with fewer splats and in less time.

**Development lesson:** a rule with a fixed pixel threshold does not mean the same thing at another resolution. Thresholds should be relative to the image or the scene.

<!-- IMAGE: training/diary_10_collapse.png - preview at iteration 700 and 1300 of the collapsed run, and the fixed run at 1300
<img src="../resources/doc_res/training/diary_10_collapse.png" alt="Splat collapse and fix" width="900">
-->

<!-- IMAGE: training/diary_10_psnr_curve.png - test PSNR over iterations, before and after the fix
<img src="../resources/doc_res/training/diary_10_psnr_curve.png" alt="Test PSNR before and after the fix" width="900">
-->

---

## 11. Cleaning for Maya

*Commit: `fb95fea` add clean command to filter the exported splats*

The trained model looked good from the photo positions, but orbiting it in Maya showed a noisy cloud around the subject. An analysis of the 195,264-splat model explained why:

- 76 % of the splats are the **room** (more than twice the camera distance from the subject);
- 35 % have opacity below 0.05 (**haze**);
- the weakest 53 % together make only 1 % of the training images (**unseen**).

The new `clean` command writes a filtered copy and never touches the trained file. It removes splats by opacity and by contribution, and can crop to the subject: the point all cameras look at, found by least squares.

| Command | Splats | File |
| --- | --- | --- |
| trained model | 195,264 | 46.2 MB |
| `clean <run>` | 77,871 | 18.4 MB |
| `clean <run> --crop-radius 0.5` | 13,324 | 3.2 MB |

A thin haze directly around the head remains: it is inside the crop and visible in the photos, so a filter cannot tell it apart from the subject. Removing it needs changes to training (masked photos or the MCMC strategy).

<!-- IMAGE: training/diary_11_clean.png - the model in Maya before clean, after clean, and after clean with crop
<img src="../resources/doc_res/training/diary_11_clean.png" alt="Clean before and after, in Maya" width="900">
-->

---

## 12. A test suite

*Commit: `745fea2` add tests to the training*

Many of the bugs in stages 9 and 10 broke training silently: the run went on, it just got worse. **115 tests** now guard the trainer. They use only synthetic data: `tests/conftest.py` builds a tiny COLMAP project (8 photos of 32×24 px) that the end-to-end tests train, clean, verify and resume. The whole suite takes about 5 seconds.

Some tests worth knowing about:

| Test | Guards against |
| --- | --- |
| Finite-difference gradient check of every splat parameter | A renderer whose gradients are wrong |
| GPU renderer vs. the NumPy reference renderer | Changes that alter the image |
| Image independent of the tile size | Tile seams (stage 9) |
| No collapse after an opacity reset | The splat collapse (stage 10) |
| Down-scaled camera projects to the same point | The half-pixel principal-point bug |
| `.ply` round-trip in both up axes | Export and Maya loading disagreeing |

A mutation check confirmed the value of the projection test: putting back the old principal-point formula makes it fail, while the older test did not notice.

---

## 13. Training from Maya

*Commits: `5c59b8c` STOP-file graceful stop and stable latest preview, `d42bf77` dockable training panel, `82b94fe` load training snapshots and final ply into the splat locator, `e166628` Gaussian Splatting menu and UI scripts*

The last step connected the trainer to Maya. The trainer stays a separate process, so Maya never freezes and never needs PyTorch. The two sides talk only through files in the output folder:

| Direction | File | Purpose |
| --- | --- | --- |
| trainer → Maya | `status.json`, `progress.jsonl` | State, iteration, loss, PSNR, splat count |
| trainer → Maya | `previews/latest.jpg` | Live preview image |
| trainer → Maya | `point_cloud/iteration_N/point_cloud.ply` | Snapshots, loaded into the viewport while training runs |
| Maya → trainer | `STOP` | Finish the current iteration, export, and stop |

On the Maya side, the plugin creates a **Gaussian Splatting** menu when it loads (`MFnPlugin::registerUI`). The menu opens a dockable training panel. The panel starts the trainer, shows progress and the preview, and updates a splat locator with every new snapshot. The running process belongs to the session, not to the window, so the panel can be closed and reopened without losing the run.

### Notes: problems found while testing

- **Windows file locking.** The trainer replaces `status.json` by writing a temporary file and renaming it. On Windows, the rename fails if another process has the file open, and the panel reads it twice a second, so the first real test crashed the training at iteration 180. The trainer now retries the rename for up to a second.
- **Half-written `.ply`.** With live loading, Maya could read a snapshot while the trainer was still writing it. `.ply` files are now written to a temporary name and renamed when complete.
- **Same path, no reload.** Setting the locator's `fileName` to the path it already has is not guaranteed to reload it. The panel sets an empty value first, which always marks the file dirty; the node only reads the file at the next draw, so the empty value is never loaded.
- **Stopping without losing the result.** Ctrl+C or killing the process loses the model. The `STOP` file lets the trainer finish cleanly and export (state `stopped`).
- **Small UI bugs.** Opening the panel twice crashed on an already-deleted workspace control, and importing the Splat-to-Mesh script opened its window. Both were fixed.

**Development lesson:** a file-based protocol between two processes is simple and robust, but every file that one side writes while the other reads has to be replaced atomically, and on Windows even the rename has to expect a reader.

<!-- IMAGE: training/diary_13_panel.png - Maya with the training panel docked and a model updating in the viewport
<img src="../resources/doc_res/training/diary_13_panel.png" alt="Training panel in Maya" width="900">
-->

<!-- IMAGE: training/diary_13_menu.png - the Gaussian Splatting menu
<img src="../resources/doc_res/training/diary_13_menu.png" alt="Gaussian Splatting menu" width="600">
-->

---

## Current state

The project can now go from photos to splats in Maya without leaving Maya: COLMAP project in, trained and cleaned `.ply` out, with the viewport updating while training runs. The trainer follows the 3DGS method closely, offers MCMC as an alternative, and is covered by tests.

## Next steps

- **Speed:** a custom CUDA kernel for the rasterizer, since every pixel is currently plain PyTorch.
- **Quality:** Mip-Splatting's 3D size filter, and AbsGS-style densification.
- **Haze around the subject:** training on masked photos.
- **Workflow:** running `clean` from the Maya panel.
