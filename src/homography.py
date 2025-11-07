"""Hartley normalization, DLT, and planar rectification."""
import cv2
import numpy as np
from .geometry import finite_array,homogeneous,transform_points


def normalize(xy):
    xy=finite_array(xy);c=xy.mean(axis=0);d=np.linalg.norm(xy-c,axis=1).mean()
    if d<1e-10:raise ValueError('Degenerate correspondences')
    s=np.sqrt(2.)/d;T=np.array([[s,0.,-s*c[0]],[0.,s,-s*c[1]],[0.,0.,1.]])
    return (homogeneous(xy)@T.T)[:,:2],T


def estimate_homography(src,dst):
    src,dst=finite_array(src),finite_array(dst)
    if src.shape!=dst.shape or src.ndim!=2 or src.shape[1]!=2 or len(src)<4:raise ValueError('At least four point pairs required')
    a,Ta=normalize(src);b,Tb=normalize(dst);A=[]
    for (X,Y),(x,y) in zip(a,b):
        A.extend([[-X,-Y,-1,0,0,0,x*X,x*Y,x],[0,0,0,-X,-Y,-1,y*X,y*Y,y]])
    A=np.asarray(A);_,s,Vt=np.linalg.svd(A,full_matrices=True)
    if np.linalg.matrix_rank(A)<8 or s[7]<s[0]*1e-10:raise ValueError('Degenerate or nearly collinear point configuration')
    H=np.linalg.inv(Tb)@Vt[-1].reshape(3,3)@Ta
    if abs(np.linalg.det(H))<1e-14:raise ValueError('Singular homography')
    return H/H[2,2] if abs(H[2,2])>1e-12 else H/np.linalg.norm(H)


def reprojection_errors(H,src,dst):return np.linalg.norm(transform_points(H,src)-dst,axis=1)


def rectify(image,H,size=500):
    if size<2:raise ValueError('Rectification size must be at least 2')
    scale=np.diag([size-1.,size-1.,1.]);return cv2.warpPerspective(image,scale@np.linalg.inv(H),(size,size))
