"""Run the entire geometry pipeline without interactive windows."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from .annotation import load_annotation,overlay,sha256
from .geometry import UNIT_SQUARE,transform_points
from .vanishing_points import estimate_vp,horizon
from .calibration import calibrate
from .homography import estimate_homography,reprojection_errors,rectify
from .pose_estimation import recover_pose,pose_reprojection
from .rendering import calibration_overlay,reprojection_overlay,axes_overlay,render_cube


def run_pipeline(image_path,annotation_path,output,threshold=3.,seed=42,margin=.22,size=.5,ambient=.2,light_direction=(.05,.4,.92),rectified_size=500):
    out=Path(output)
    if out.exists():raise FileExistsError(f'Choose a new results directory: {out}')
    image=cv2.imread(str(image_path));
    if image is None:raise FileNotFoundError(image_path)
    h,w=image.shape[:2];ann,quad,groups=load_annotation(annotation_path,image.shape,image_path)
    est={g:estimate_vp(groups[g],threshold=threshold,seed=seed) for g in ('u','v')}
    l=horizon(est['u']['point'],est['v']['point']);K=calibrate(est['u']['point'],est['v']['point'],w,h)
    H=estimate_homography(UNIT_SQUARE,quad);errors=reprojection_errors(H,UNIT_SQUARE,quad)
    R,t,C,sign=recover_pose(K,H);pose_pixels,pose_errors=pose_reprojection(K,R,t,quad)
    wire,shaded,faces,vertices,pixels,camera=render_cube(image,K,R,t,sign,margin,size,light_direction,ambient)
    figures={'01_annotations.png':overlay(image,quad,groups),
             '02_calibration.png':calibration_overlay(image,groups,est,l,K),
             '03_corner_reprojection.png':reprojection_overlay(image,quad,transform_points(H,UNIT_SQUARE)),
             '04_rectified_plane.png':rectify(image,H,rectified_size),
             '05_pose_axes.png':axes_overlay(image,K,R,t,sign),
             '06_cube_wireframe.png':wire,'07_cube_shaded.png':shaded}
    metrics={'provenance':ann.get('provenance','New annotation'),'image_size':{'width':w,'height':h},'image_sha256':sha256(image_path),'ransac':{'threshold_pixels':threshold,'seed':seed},
             'vanishing_points':{g:{'homogeneous':np.r_[e['point'],1.].tolist(),'inliers':e['inliers'].tolist(),'residuals_pixels':e['residuals'].tolist(),'inlier_rmse_px':e['rmse']} for g,e in est.items()},
             'horizon':l.tolist(),'focal_length_px':float(K[0,0]),'principal_point':K[:2,2].tolist(),'K':K.tolist(),'H_plane_to_image':H.tolist(),
             'rotation':R.tolist(),'translation':t.tolist(),'camera_center':C.tolist(),'rotation_determinant':float(np.linalg.det(R)),'rotation_orthogonality_error':float(np.linalg.norm(R.T@R-np.eye(3))),
             'homography_corner_errors_px':errors.tolist(),'mean_homography_corner_error_px':float(errors.mean()),'pose_corner_errors_px':pose_errors.tolist(),'mean_pose_corner_error_px':float(pose_errors.mean()),
             'pose_projected_corners_px':pose_pixels.tolist(),'cube_height_sign':sign,'cube_margin':margin,'cube_side':size,'cube_vertices_world':vertices.tolist(),'cube_vertices_pixels':pixels.tolist(),'minimum_cube_depth':float(camera[:,2].min()),
             'light_ray_direction_camera':list(light_direction),'ambient':ambient,'faces':faces}
    out.mkdir(parents=True,exist_ok=False)
    for name,im in figures.items():
        if not cv2.imwrite(str(out/name),im):raise OSError(f'Could not write {name}')
    with (out/'metrics.json').open('w',encoding='utf-8') as f:json.dump(metrics,f,indent=2,allow_nan=False)
    with (out/'face_statistics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['face','normal_x','normal_y','normal_z','brightness','mean_depth','visible'])
        for face in faces:writer.writerow([face['face'],*face['normal_camera'],face['brightness'],face['mean_depth'],face['visible']])
    return metrics


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',default='data/sample.jpg');p.add_argument('--annotations',default='data/annotations.json');p.add_argument('--output',default='results/runs/demo');p.add_argument('--threshold',type=float,default=3.);p.add_argument('--seed',type=int,default=42);p.add_argument('--margin',type=float,default=.22);p.add_argument('--size',type=float,default=.5);p.add_argument('--ambient',type=float,default=.2);p.add_argument('--light',type=float,nargs=3,default=[.05,.4,.92]);p.add_argument('--rectified-size',type=int,default=500);a=p.parse_args(argv)
    metrics=run_pipeline(a.image,a.annotations,a.output,a.threshold,a.seed,a.margin,a.size,a.ambient,a.light,a.rectified_size)
    print(f"Focal length: {metrics['focal_length_px']:.3f}px; mean corner DLT error: {metrics['mean_homography_corner_error_px']:.6g}px; pose error: {metrics['mean_pose_corner_error_px']:.6g}px; results: {a.output}")


if __name__=='__main__':main()
