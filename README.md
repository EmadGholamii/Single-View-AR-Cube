# Single-View AR Cube

A complete single-image 3D computer vision pipeline in Python, OpenCV, and NumPy: recover camera intrinsics and pose from a planar surface, rectify the plane, project a cube, and render Lambertian-shaded faces.

![Perspective-correct shaded cube on the original synthetic checkerboard demonstration](results/figures/07_cube_shaded.png)

The coursework used a photograph of a checkerboard floor. Its publication rights are unconfirmed, so the public demo is an **original analytically generated checkerboard** with known camera geometry. The original photograph and all photograph-derived images are excluded; historical numeric results are preserved separately and the original photo can be processed locally. No original annotation JSON or pose matrices were supplied.

## Pipeline

1. Annotate four cyclically ordered corners of a square and at least four segments in each orthogonal family.
2. Recover finite vanishing points with deterministic RANSAC and least-squares refinement. Estimate a centered, zero-skew, square-pixel intrinsic matrix and horizon.
3. Estimate a plane-to-image homography via Hartley-normalized DLT and rectify the plane.
4. Recover a proper camera rotation and translation from the homography, check positive depth, and choose the cube normal toward the camera side of the support plane.
5. Project cube vertices; display a wireframe and visible faces with camera-space outward normals and directional Lambertian shading.

[Annotations](results/figures/01_annotations.png) · [Calibration](results/figures/02_calibration.png) · [Corner reprojection](results/figures/03_corner_reprojection.png) · [Rectification](results/figures/04_rectified_plane.png) · [Pose axes](results/figures/05_pose_axes.png) · [Wireframe](results/figures/06_cube_wireframe.png) · [Shaded cube](results/figures/07_cube_shaded.png)

## Results

| Metric | Historical photograph (reported) | Reannotated photograph (fresh) | Synthetic demo (fresh) |
|---|---:|---:|---:|
| Focal length (px) | 1122.82 | 1130.70 | 1000.00 |
| Mean DLT fitted-corner error (px) | 0.000 (rounded) | < 0.000001 | < 0.000001 |
| Mean pose corner error (px) | Not supplied | 7.11 | < 0.000001 |
| Rotation determinant | Not supplied | 1.00 | 1.00 |

The synthetic ground truth is 1000 px; the recovered rotation and translation agree with the known camera at floating-point precision. This is a deterministic implementation check, not an accuracy claim on real photographs. Four-point DLT fits those same four points, so its near-zero error is not an independent validation of physical calibration. The real photograph was processed again using **newly selected** line segments and corners; no historical annotation coordinates were reconstructed or claimed. Its 7.11 px pose consistency error is retained, not hidden. See [methodology](docs/methodology.md) and [result provenance](results/README.md).

## Quick start

Python 3.10+ recommended. The standard pipeline runs offline, on CPU, without annotation windows or model downloads. The bundled sample is ready to run.

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.pipeline --output results/runs/demo
```

Open [single_view_ar_cube.ipynb](notebooks/single_view_ar_cube.ipynb) to step through the pipeline. Outputs are saved to a new directory (existing run directories are not overwritten). The original sample can be generated again in a separate directory:

```bash
python -m src.sample --output results/runs/new_sample
python -m src.pipeline --image results/runs/new_sample/sample.jpg --annotations results/runs/new_sample/annotations.json --output results/runs/new_demo
```

## Work with a real photo

Use a photograph you are authorized to process. For the supplied original exact `photo.jpg` from the coursework ZIP, put it in `data/private/photo.jpg` and use the bundled *new* annotations:

```bash
python -m src.pipeline --image data/private/photo.jpg --annotations data/original_reannotated.json --threshold 5 --margin 0.15 --size 0.3 --output results/runs/original_photo
```

For another image, manually label the four corners in cyclic order and four or more line segments for each orthogonal family. The local OpenCV GUI is optional, requires an interactive desktop, and was not exercised in the automated tests. The noninteractive pipeline is tested.

```bash
python -m src.annotation --image data/private/my_photo.jpg --output data/private/my_annotations.json
python -m src.pipeline --image data/private/my_photo.jpg --annotations data/private/my_annotations.json --output results/runs/my_photo
```

The five historical images embedded in the user-supplied notebook can be restored locally, byte-for-byte, using the original `1.zip` and its saved hash manifest:

```bash
python -m src.archive --archive data/private/1.zip
```

Keep private input images and local results in the ignored directories. Do not distribute the historical photograph or derived images without the relevant permission.

## Repository layout

| Directory | Contents |
|---|---|
| [src/](src/) | Geometry, annotation, RANSAC, calibration, DLT, pose, rendering, sample generation, pipeline and historical extraction |
| [data/](data/) | Synthetic sample, exact annotations, camera ground truth and new original-photo annotations (no original photo) |
| [notebooks/](notebooks/) | Walkthrough of the live pipeline |
| [results/](results/) | Seven synthetic stage images, fresh metrics, historical numerical records, original image hashes |
| [docs/](docs/) | English methodology, assumptions, limitations, links to references |
| [tests/](tests/) | Fourteen offline tests including end-to-end rendering |

The source assignment and original Persian report are not redistributed. The source solution had manual annotations; no automatic surface-detection bonus is claimed. The corrected pipeline remains a manual/saved-annotation system and does not model real-scene occlusions, shadows, lens distortion, or full metric camera calibration.
