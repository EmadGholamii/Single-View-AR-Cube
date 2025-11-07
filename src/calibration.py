"""Centered-principal-point, zero-skew, square-pixel intrinsic estimate."""
import numpy as np
from .geometry import finite_array


def calibrate(vu,vv,width,height):
    u,v=finite_array(vu,(2,)),finite_array(vv,(2,));c=np.array([width/2.,height/2.]);f2=-float((u-c)@(v-c))
    if not np.isfinite(f2) or f2<=0:raise ValueError('Non-positive focal length squared: check orthogonal lines and calibration assumptions')
    f=np.sqrt(f2)
    return np.array([[f,0.,c[0]],[0.,f,c[1]],[0.,0.,1.]])
