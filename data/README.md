# Input data and annotations

- `sample.jpg`: original procedurally generated checkerboard scene, 1200 x 900 pixels. No external photograph or asset is used.
- `annotations.json`: exact planar corners and five segments in each orthogonal direction for the generated sample.
- `sample_ground_truth.json`: known intrinsic matrix K, rotation R, translation t and camera center; provided solely for synthetic validation.
- `original_reannotated.json`: newly selected floor line segments and intersections for the exact submitted photograph `photo.jpg`. It contains no photograph pixels. This is **not the original missing annotation file**. Five segments per orientation were selected from Hough line candidates using the archived vanishing points only as directional guidance, then the four outer-grid intersections were taken. The supplied photo was used privately to verify the new results. Its byte hash binds the annotations to that exact image.

Annotations are JSON: `image_size` (width and height), `image_sha256`, `quad_ordered` (four `[x,y]` points around the same square, any cyclic orientation), `lines_u` and `lines_v` (each a list of endpoint pairs), and `provenance`. The four corners correspond to `(0,0), (1,0), (1,1), (0,1)` in plane coordinates; adjacent sides should be orthogonal and equal physical length. Pixel x increases rightward and y downward. Values must be finite and in the image. Four or more nondegenerate segments per family are required.

To reproduce the public sample, run `python -m src.sample --output results/runs/new_sample` from repository root; the generated JPG and JSON hashes belong together. Use a new directory because the generator protects existing files. JPG bytes may differ across OpenCV/JPEG versions.

To process the supplied original photo, extract the user-owned/authorized `photo.jpg` from the original coursework archive locally and place it in `data/private/photo.jpg`. The repository does not include that image, because its publication rights were not established. The exact byte hash and dimensions are checked before using the reannotations. Put other private images and JSON annotations in `data/private/`.
