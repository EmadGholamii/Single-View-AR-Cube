"""Deterministic finite vanishing-point estimation with RANSAC and refinement."""
import itertools
import numpy as np
from .geometry import image_lines, line_intersection


def least_squares(lines):
    a,b=lines[:,:2],-lines[:,2]
    if len(a)<2 or np.linalg.matrix_rank(a)<2 or np.linalg.cond(a)>1e8:
        raise ValueError('Vanishing point is not stably finite; use converging segments')
    point=np.linalg.lstsq(a,b,rcond=None)[0]
    if not np.isfinite(point).all():raise ValueError('Non-finite vanishing point')
    return point


def estimate_vp(segments,threshold=3.,seed=42,iterations=1000,min_inliers=3):
    lines=image_lines(segments);n=len(lines)
    if threshold<=0 or iterations<1 or min_inliers<2 or n<min_inliers:raise ValueError('Invalid RANSAC settings')
    rng=np.random.default_rng(seed);pairs=list(itertools.combinations(range(n),2)) if n<=60 else None
    if pairs is not None and len(pairs)<=iterations:choices=[pairs[i] for i in rng.permutation(len(pairs))]
    else:choices=[rng.choice(n,2,replace=False) for _ in range(iterations)]
    best=None;key=None
    for i,j in choices:
        try:point=line_intersection(lines[i],lines[j])
        except ValueError:continue
        d=np.abs(lines@np.r_[point,1.]);idx=np.flatnonzero(d<=threshold)
        if len(idx)<min_inliers:continue
        score=(len(idx),-float(np.mean(d[idx]**2)))
        if key is None or score>key:best=idx;key=score
    if best is None:raise ValueError('No valid RANSAC consensus for vanishing point')
    for _ in range(10):
        point=least_squares(lines[best]);d=np.abs(lines@np.r_[point,1.]);idx=np.flatnonzero(d<=threshold)
        if len(idx)<min_inliers:raise ValueError('Vanishing point refinement lost consensus')
        if np.array_equal(idx,best):break
        best=idx
    else:raise ValueError('Vanishing point consensus did not stabilize')
    return {'point':point,'inliers':best,'residuals':d,'rmse':float(np.sqrt(np.mean(d[best]**2)))}


def horizon(vu,vv):
    l=np.cross(np.r_[vu,1.],np.r_[vv,1.]);n=np.linalg.norm(l[:2])
    if n<1e-12:raise ValueError('Identical vanishing points')
    return l/n
