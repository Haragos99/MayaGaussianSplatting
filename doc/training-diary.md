# Maya Gaussian Splatting
## Training diary

> How the Gaussian Splatting trainer was built, milestone by milestone, from the git history: what was added, what went wrong, and what was learned. It continues the [development diary](development-diary.md), which covers the Maya renderer (stages 01–05).

How the finished trainer works is explained in [training-guide.md](training-guide.md); how to use it from Maya is in [training-in-maya.md](training-in-maya.md).

All pictures use the **Myself 1** capture, 117 photos of one person taken on a circle around the head. Many of them were made later, by running the code of an old commit again, so they show what the trainer drew at that stage.

The same experiments were also run on a second capture, **Myself 2**: 137 photos of the same person at a desk in an office. Where Me2 shows something MeSP cannot (stage 9), it has its own picture; everywhere else one sentence says the result was the same. All Me2 pictures are in [`resources/doc_res/training_me2/`](../resources/doc_res/training_me2).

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

<img src="../resources/doc_res/training/diary_06_projection.png" alt="COLMAP points projected onto a photo" width="900">

*The check that matters (`84a1df0`). Left: the projected points alone, as the old script showed them. Right: the same pixels over the photo. The dots follow the hair, the face and the shoulders, so the pose and the lens parameters are being read correctly. A point $X$ goes to camera space with $X_c = R X + t$ (+X right, +Y down, +Z forward) and then to pixels with $u = f_x X_c / Z_c + c_x$, $v = f_y Y_c / Z_c + c_y$.*

One correct view can be luck, for example if the error happens to vanish at the front, so cameras from the side, the profile and above must line up too.

<img src="../resources/doc_res/training/diary_06_scene.png" alt="3D plot of the point cloud and the camera positions" width="900">

*Points and camera centres in one plot (`84a1df0`). The 10,895 points reach tens of units away from the head (the room); COLMAP's units are arbitrary, so only the proportions mean anything. Zoomed in (right), the 117 cameras form a closed ring around the subject, which is the path the capture was walked. With $t$ used as the camera centre instead of $-R^{\mathsf{T}} t$, this ring falls apart.*

<img src="../resources/doc_res/training/diary_06_wrong_pose.png" alt="Correct and wrong use of the COLMAP translation" width="900">

*The same photo and the same 3D points. Left: $X_c = R X + t$, and 7,512 points land on the head, shoulders and room. Right: $t$ treated as the camera position, $X_c = R (X - t)$. Only 528 points stay in the frame and none of them sit on the face. Nothing crashes, which is why this has to be checked by eye.*

On **Me2** the same checks pass: COLMAP found 30,161 points, almost three times as many as for MeSP because the office has far more texture, the projected points line up from every camera, and the 137 cameras surround the subject.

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

### Notes: the first render was a flat brown frame

The first image out of the renderer had no head in it at all, only one colour.

The NumPy renderer (`a49e9a9`) and the PyTorch renderer (`368389f`) gave the same brown frame, which showed that the port was faithful and that the cause was shared by both.

A splat's size on screen grows like $f s / Z_c$ (focal length × world size / depth). The near plane was 0.01, so a splat 0.019 units in front of a lens was still drawn, with a radius of about 20 million pixels. It covered every pixel with its own colour.

<img src="../resources/doc_res/training/diary_07_brown_screen.png" alt="The brown frame explained step by step" width="900">

*1: the committed code. 2: near plane at 0.2, which removes the giant splats, but splats starting at opacity 0.5 still form a fog. 3: the stage 10 code (near 0.2, opacity 0.1, clamped Jacobian, sizes from the 3 nearest neighbours), still untrained, with a faint head. 4: the photo.*

The full fix only arrived in [stage 10](#10-training-like-3dgs).

**Me2** gives the same flat frame on all 137 views: the nearest splat is 0.021 units in front of the lens and is drawn with a radius of about 16 million pixels.

---

## 8. The first training loop

*Commits: `8cc7c69` target image load and resize, `c394d9f` training with loss function, `10b724c` progress bar, `12806ad` preview of the training, `afe619d` export ply, `e2909e9` training for all views, `6a03dac` resizable target images*

With a renderer in place, the loop could be closed: load the photos at a chosen size, render, compute the 3DGS loss ($0.8 \cdot L_1 + 0.2 \cdot (1 - \text{SSIM})$), and run Adam. A progress bar, side-by-side preview images, and a `.ply` exporter in the standard 3DGS layout followed on the same day, so the first trained model could be opened in Maya.

### Notes: all views at once was a wrong turn

`e2909e9` changed the loop to render **every photo in every iteration** and average the gradients. It looked more stable, but it was a mistake that only became clear later:

- one iteration on MeSP (117 photos) took about 6 s, so 1000 iterations took about **1 h 40 min** instead of a few minutes;
- all 3DGS settings (densify every 100 iterations, opacity reset every 3000, 30,000 iterations in total) assume **one photo per iteration**, so none of them fitted.

Stage 10 went back to one shuffled photo per iteration.

Running both loops again side by side shows the difference. (This re-run used smaller images, so its iterations are faster than the 6 s above.)

<img src="../resources/doc_res/training/diary_08_all_views_vs_one.png" alt="PSNR over training time for both loops" width="900">

*Same data, same GPU (RTX 3060 Ti). All 117 photos per iteration: 60 optimizer steps and 14.5 dB after 174 s. One photo per iteration: 3,000 steps and 24.1 dB after 79 s. PSNR here is measured on 15 training photos.*

A step on all photos has a cleaner gradient, but it costs 117 renders and Adam moves each parameter by about one learning rate either way. Fifty times more steps matter far more than a less noisy direction.

**Development lesson:** when following a paper, the schedule and the loop structure belong together. Changing one silently invalidates the other.

### Notes: the first model only knew three photos

The first end-to-end run (`afe619d`) was deliberately small: **3 photos, 5,000 splats**, images 256 px on the long side. On those photos it looked like a success.

On a training photo the loss fell from 0.362 to 0.017, and the error image turned almost black by iteration 1000.

<img src="../resources/doc_res/training/diary_08_three_views_overfit.png" alt="Renders of a trained photo and three unseen photos" width="900">

*The same model from other cameras. The trained view scores 34.2 dB and a nearby photo 27.5 dB, but the side views fall to about 12 dB and show only fog. The model had memorised the front of the head, not reconstructed it. This is why [held-out test photos](training-guide.md#13-measuring-quality) were added later.*

On **Me2** the numbers say the same. All 137 photos per iteration: 50 steps and 14.7 dB after about 165 s. One photo per iteration: 3,000 steps and 22.3 dB after about 153 s. PSNR is measured on 18 training photos. The first 3-photo model overfits on Me2 the same way as on MeSP: 24.2 dB on the trained view, 17.9 dB on a nearby photo, 12.3 and 9.1 dB from the side.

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

<img src="../resources/doc_res/training/diary_09_tile_seams.png" alt="Tile seams with the cap, without it, and their difference" width="900">

*The same 29,213 splats, the same view. Left: at most 256 splats per tile (`b27fc1b`). An overfull tile silently drops the rest while its neighbour keeps them, so the image breaks along the 16 px grid. Middle: cap removed. Right: difference ×8. The streaks that remain in the middle image are the badly placed splats of that early model, not a rasterizer fault.*

### Notes: the first densification made things worse

The first densification (`b27fc1b`) is shown on the second capture (**Me2**).

<img src="../resources/doc_res/training_me2/diary_09_densification.png" alt="Photo, no densification and the first densification, Me2" width="900">

*12 photos, 1000 iterations, 256 px. On Me2 the first densification (`b27fc1b`) made the model worse: 46,001 splats and a loss of 0.1182, against 5,000 splats and 0.0533 without it (`6a03dac`). The extra splats overflow the 256-per-tile cap, and the unseeded splits scatter them. These are exactly the two problems fixed in `3fcffff`. That commit cannot be run as committed (`rasterize_tiles()` rejects its `alpha_min` argument), so its result is not shown.*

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

<img src="../resources/doc_res/training/diary_10_collapse.png" alt="Collapsed run and fixed run at iterations 700, 900 and 1300" width="900">

*Top: screen-size pruning on. Bottom: the fixed trainer. Both are identical at iteration 700. By 900 the top run has deleted the large splats that made up the background and parts of the face, so black shows through. More splats grow back (48,924 at 1300), but the large ones keep being deleted.*

### Notes: what spherical harmonics add

With the collapse fixed, the view-dependent colour ported in this stage could be judged on a trained model.

Switching bands 1–3 off after training makes pale haze appear beside the face, because the optimizer relied on them to hide or tint splats depending on the direction. (This is not the same as training with SH degree 0.) The side-by-side picture is in the [training guide](training-guide.md#9-view-dependent-colour).

### Notes: a full run after the fix

In a 7000-iteration run with the fixed trainer, the dark frame at 3000 is not the collapse coming back: it is measured right after the opacity reset, and by 4000 the image is better than before (27.5 dB). The pictures of every 1000 iterations are in the [training guide](training-guide.md#7-one-iteration).

On **Me2** the collapse reproduces with the settings from before the fix (screen-size pruning at 20 px, opacity reset at 800). Both runs are identical up to iteration 700 (22.7 dB). At 900, one round prunes 27,210 splats, 12,658 of them by screen size, and test PSNR falls to 7.6 dB. At 1300 the broken run is at 8.8 dB and the current settings at 26.1 dB (18 held-out photos). The run with the current settings matches the log of the Me2 training run exactly at 500 and 1000 iterations (21.15 and 24.69 dB).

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

<img src="../resources/doc_res/training/diary_11_outside_view.png" alt="The trained and cleaned models seen from further away" width="900">

*The camera moved 2.2× further from the subject than any photo. The trained model and the plain `clean` result look almost the same: what blocks the view is solid, well-seen room geometry, which the opacity and contribution filters are right to keep. Only `--crop-radius` removes it. Plain `clean` mainly buys a smaller file (46.2 → 18.4 MB).*

On **Me2** the result is the same: 286,311 splats → `clean`: 139,842 → `clean --crop-radius 0.5`: 33,128. Plain `clean` keeps the room and the pale haze in front of the desk, and only the crop removes them, leaving the person cleanly.

Side by side from the photo positions and from 40° to the side: see the [training guide](training-guide.md#16-cleaning-for-maya).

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

<img src="../resources/doc_res/training/maya_training_overview.png" alt="Maya with the training panel and a splat model in the viewport" width="900">

*The **Gaussian Splatting** menu in the menu bar, the training panel at iteration 150 of 7000 with its target / render / error preview, and a splat locator in the viewport. This run is on a second capture (an office, 30,161 starting splats). The viewport shows the uncleaned model, so the room and the haze surround the subject.*

---

## Current state

The project can now go from photos to splats in Maya without leaving Maya: COLMAP project in, trained and cleaned `.ply` out, with the viewport updating while training runs. The trainer follows the 3DGS method closely, offers MCMC as an alternative, and is covered by tests.

## Next steps

- **Speed:** a custom CUDA kernel for the rasterizer, since every pixel is currently plain PyTorch.
- **Quality:** Mip-Splatting's 3D size filter, and AbsGS-style densification.
- **Workflow:** running `clean` from the Maya panel.
