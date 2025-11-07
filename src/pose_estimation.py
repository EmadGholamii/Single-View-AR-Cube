"""Recover a proper rotation and camera-side plane normal from a homography."""
import numpy as np
from .geometry import UNIT_SQUARE,finite_array,project_points


def recover_pose(K,H):
    K,H=finite_array(K,(3,3)),finite_array(H,(3,3));h=np.linalg.solve(K,H)
    scale=.5*(np.linalg.norm(h[:,0])+np.linalg.norm(h[:,1]))
    if scale<1e-12:raise ValueError('Degenerate pose scale')
    plane=np.c_[UNIT_SQUARE,np.zeros(4)]
    # Resolve global homography sign BEFORE constructing the rotation. Never flip a column of SO(3) afterwards.
    for sign in (1.,-1.):
        r1=sign*h[:,0]/scale;r2=sign*h[:,1]/scale;r3=np.cross(r1,r2)
        U,_,Vt=np.linalg.svd(np.column_stack([r1,r2,r3]));D=np.diag([1.,1.,np.linalg.det(U@Vt)]);R=U@D@Vt;t=sign*h[:,2]/scale
        camera=plane@R.T+t
        if not np.all(camera[:,2]>1e-6):continue
        C=-R.T@t
        if abs(C[2])<1e-8:raise ValueError('Camera center lies on support plane')
        return R,t,C,1. if C[2]>0 else -1.
    raise ValueError('No homography sign places all support corners in front of camera')


def pose_reprojection(K,R,t,quad):
    points,_=project_points(K,R,t,np.c_[UNIT_SQUARE,np.zeros(4)])
    return points,np.linalg.norm(points-quad,axis=1)
