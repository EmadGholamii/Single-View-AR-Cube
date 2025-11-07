import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.geometry import UNIT_SQUARE,image_lines,project_points,transform_points,clip_line
from src.annotation import load_annotation,validate_annotation
from src.calibration import calibrate
from src.vanishing_points import estimate_vp
from src.homography import estimate_homography,reprojection_errors
from src.pose_estimation import recover_pose,pose_reprojection
from src.rendering import cube_vertices,face_statistics,render_cube
from src.pipeline import run_pipeline
from src.sample import camera_geometry

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def scene():
 K,R,t,C=camera_geometry();quad,_=project_points(K,R,t,np.c_[UNIT_SQUARE,np.zeros(4)])
 return K,R,t,C,quad


def test_known_calibration_and_vps(scene):
 K,R,t,C,quad=scene
 _,_,groups=load_annotation(ROOT/'data/annotations.json',(900,1200,3),ROOT/'data/sample.jpg')
 e={g:estimate_vp(segs) for g,segs in groups.items()}
 Khat=calibrate(e['u']['point'],e['v']['point'],1200,900)
 assert np.allclose(Khat,K,atol=1e-8)
 assert all(len(e[g]['inliers'])==5 for g in groups)


def test_ransac_outlier_and_determinism():
 _,_,groups=load_annotation(ROOT/'data/annotations.json')
 segments=np.concatenate([groups['u'],[[[100,200],[500,200]]]])
 a=estimate_vp(segments,threshold=2,seed=42);b=estimate_vp(segments,threshold=2,seed=42)
 assert np.allclose(a['point'],b['point']) and np.array_equal(a['inliers'],np.arange(5))
 assert a['rmse']<1e-8


def test_parallel_vanishing_point_rejected():
 with pytest.raises(ValueError):estimate_vp([[[0,i],[100,i]] for i in [1,2,3,4]])


def test_degenerate_segments():
 with pytest.raises(ValueError,match='Zero-length'):image_lines([[[1,1],[1,1]]])


def test_invalid_focal_length():
 with pytest.raises(ValueError,match='Non-positive'):calibrate([1300,500],[1400,600],1200,900)


def test_homography_exact(scene):
 _,_,_,_,quad=scene;H=estimate_homography(UNIT_SQUARE,quad)
 assert np.max(reprojection_errors(H,UNIT_SQUARE,quad))<1e-8
 assert np.allclose(transform_points(np.linalg.inv(H),quad),UNIT_SQUARE)


def test_homography_degenerate():
 with pytest.raises(ValueError,match='Degenerate'):estimate_homography([[0,0],[1,0],[2,0],[3,0]],[[1,2],[2,4],[3,6],[4,8]])


def test_pose_sign_and_so3(scene):
 K,R,t,C,quad=scene;H=estimate_homography(UNIT_SQUARE,quad)
 for Hsign in (H,-H):
  r,p,c,sign=recover_pose(K,Hsign);assert np.allclose(r,R) and np.allclose(p,t) and np.allclose(c,C)
  assert np.linalg.det(r)==pytest.approx(1) and np.allclose(r.T@r,np.eye(3)) and sign==1
  _,errors=pose_reprojection(K,r,p,quad);assert np.max(errors)<1e-7


def test_clockwise_photo_side_convention(scene):
 K,R,t,C,quad=scene
 # Swap plane axes, reversing normal while preserving the same support plane in the image.
 r=np.column_stack([R[:,1],R[:,0],-R[:,2]]);H=K@np.column_stack([r[:,:2],t]);r2,t2,c,sign=recover_pose(K,H)
 assert np.linalg.det(r2)==pytest.approx(1) and sign==-1 and c[2]<0
 vertices=cube_vertices(.2,.4,sign);assert np.all(vertices[4:,2]<0)


def test_near_plane_guard(scene):
 K,R,t,C,_=scene
 with pytest.raises(ValueError,match='near plane'):project_points(K,R,t,[C])


def test_bad_annotations():
 a=json.loads((ROOT/'data/annotations.json').read_text());a['quad_ordered'][1]=a['quad_ordered'][3]
 with pytest.raises(ValueError,match='corners'):validate_annotation(a)
 with pytest.raises(ValueError,match='dimensions'):load_annotation(ROOT/'data/annotations.json',(10,10,3))


def test_outward_normals_lambert_and_cube(scene):
 K,R,t,C,_=scene
 for sign in (-1.,1.):
  vertices=cube_vertices(.2,.4,sign);_,camera=project_points(K,R,t,vertices);stats=face_statistics(camera);center=camera.mean(axis=0)
  assert len(stats)==6
  for face in stats:
   norm=np.array(face['normal_camera']);fc=camera[face['vertices']].mean(axis=0)
   assert np.linalg.norm(norm)==pytest.approx(1) and norm@(fc-center)>0
   assert .2<=face['brightness']<=1
  assert 1<=sum(f['visible'] for f in stats)<=3
 with pytest.raises(ValueError,match='fit'):cube_vertices(.8,.5)


def test_clip_line():
 assert clip_line([0,1,-5],20,10)==((0,5),(19,5))
 assert clip_line([0,1,-50],20,10) is None


def test_end_to_end_and_no_overwrite(tmp_path):
 out=tmp_path/'run';m=run_pipeline(ROOT/'data/sample.jpg',ROOT/'data/annotations.json',out)
 assert len(list(out.glob('*.png')))==7 and (out/'face_statistics.csv').is_file()
 assert m['focal_length_px']==pytest.approx(1000,abs=1e-8)
 assert m['mean_pose_corner_error_px']<1e-7 and m['minimum_cube_depth']>0 and m['rotation_determinant']==pytest.approx(1)
 for path in out.glob('*.png'):assert cv2.imread(str(path)) is not None
 with pytest.raises(FileExistsError):run_pipeline(ROOT/'data/sample.jpg',ROOT/'data/annotations.json',out)
