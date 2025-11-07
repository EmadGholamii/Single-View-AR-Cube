"""Shared homogeneous geometry and checked perspective projection."""
import numpy as np

UNIT_SQUARE = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])


def finite_array(value, shape=None):
    a = np.asarray(value, dtype=np.float64)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f'Expected finite array {shape}, got {a.shape}')
    return a


def homogeneous(points):
    a = finite_array(points)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError('Expected Nx2 image/plane points')
    return np.column_stack((a, np.ones(len(a))))


def image_lines(segments):
    s = finite_array(segments)
    if s.ndim != 3 or s.shape[1:] != (2,2):
        raise ValueError('Expected Nx2x2 line segments')
    l = np.cross(homogeneous(s[:,0]),homogeneous(s[:,1]))
    n = np.linalg.norm(l[:,:2],axis=1)
    if np.any(n < 1e-8): raise ValueError('Zero-length line segment')
    return l/n[:,None]


def line_intersection(l1,l2):
    p = np.cross(l1,l2)
    if abs(p[2]) < 1e-10: raise ValueError('Lines intersect at infinity or are coincident')
    return p[:2]/p[2]


def transform_points(H,xy):
    q=homogeneous(xy) @ finite_array(H,(3,3)).T
    if np.any(np.abs(q[:,2]) < 1e-10): raise ValueError('Point maps to infinity')
    return q[:,:2]/q[:,2,None]


def project_points(K,R,t,points,near=1e-6):
    K,R,t=finite_array(K,(3,3)),finite_array(R,(3,3)),finite_array(t,(3,))
    x=finite_array(points)
    if x.ndim!=2 or x.shape[1]!=3: raise ValueError('Expected Nx3 world points')
    camera=x@R.T+t
    if np.any(camera[:,2] <= near): raise ValueError('Point is on or behind the camera near plane')
    q=camera@K.T; pixel=q[:,:2]/q[:,2,None]
    if not np.isfinite(pixel).all() or np.max(np.abs(pixel),initial=0)>1e7:
        raise ValueError('Unstable projection: point too close to the camera horizon/near plane')
    return pixel,camera


def clip_line(line,width,height):
    a,b,c=finite_array(line,(3,)); pts=[]
    if abs(b)>1e-12: pts.extend([(0.,-c/b),(width-1.,-(a*(width-1)+c)/b)])
    if abs(a)>1e-12: pts.extend([(-c/a,0.),(-(b*(height-1)+c)/a,height-1.)])
    pts=[(min(width-1,max(0.,x)),min(height-1,max(0.,y))) for x,y in pts if -1e-6<=x<=width-1+1e-6 and -1e-6<=y<=height-1+1e-6]
    if len(pts)<2:return None
    p,q=max(((p,q) for p in pts for q in pts),key=lambda pair:np.linalg.norm(np.subtract(*pair)))
    return tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int))
