"""Draw geometry, camera-side cube, outward normals and Lambertian shading."""
import cv2
import numpy as np
from .geometry import clip_line,image_lines,project_points

EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
FACES=[('base',(0,3,2,1)),('top',(4,5,6,7)),('side_y0',(0,1,5,4)),('side_x1',(1,2,6,5)),('side_y1',(2,3,7,6)),('side_x0',(3,0,4,7))]


def point(p):return tuple(np.rint(p).astype(int))


def line(image,a,b,color,width=2):
    h,w=image.shape[:2];ok,p,q=cv2.clipLine((0,0,w,h),point(a),point(b))
    if ok:cv2.line(image,p,q,color,width,cv2.LINE_AA)


def text(image,label,xy,color=(30,30,30),scale=.6):
    cv2.putText(image,label,point(xy),cv2.FONT_HERSHEY_SIMPLEX,scale,(250,250,250),4,cv2.LINE_AA)
    cv2.putText(image,label,point(xy),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def calibration_overlay(image,groups,estimates,horizon,K):
    result=image.copy();h,w=image.shape[:2];offframe=[]
    for g,color in [('u',(65,165,25)),('v',(40,145,230))]:
        lines=image_lines(groups[g]);inliers=set(estimates[g]['inliers'].tolist())
        for i,l in enumerate(lines):
            endpoints=clip_line(l,w,h)
            if endpoints and i in inliers:line(result,*endpoints,color,2)
        vp=estimates[g]['point'];x,y=vp
        if 0<=x<w and 0<=y<h:
            cv2.circle(result,point(vp),7,color,-1,cv2.LINE_AA);text(result,f'VP {g}',vp+[9,-10],color)
        else:offframe.append((f'VP {g}: ({x:.1f}, {y:.1f}) off-frame',color))
    endpoints=clip_line(horizon,w,h)
    if endpoints:line(result,*endpoints,(35,40,220),2)
    for i,(label,color) in enumerate(offframe):
        text(result,label,(18,24+22*i),color)
    c=point(K[:2,2]);cv2.drawMarker(result,c,(255,255,255),cv2.MARKER_CROSS,18,3);cv2.drawMarker(result,c,(25,25,25),cv2.MARKER_CROSS,14,1)
    text(result,f'Principal point; f={K[0,0]:.1f} px',(c[0]+12,c[1]-12))
    return result


def reprojection_overlay(image,quad,projected):
    result=image.copy()
    for i,(p,q) in enumerate(zip(quad,projected)):
        cv2.circle(result,point(p),9,(215,65,215),2,cv2.LINE_AA);cv2.drawMarker(result,point(q),(35,210,65),cv2.MARKER_CROSS,12,2)
        text(result,f'P{i}',p+[10,-10])
    return result


def axes_overlay(image,K,R,t,height_sign,origin=(.5,.5),length=.45):
    x,y=origin;v=np.array([[x,y,0.],[x+length,y,0.],[x,y+length,0.],[x,y,height_sign*length]])
    pts,_=project_points(K,R,t,v);out=image.copy()
    for i,label,color in [(1,'X',(30,30,220)),(2,'Y',(45,180,30)),(3,'Z*',(220,75,25))]:
        line(out,pts[0],pts[i],color,4);text(out,label,pts[i]+[5,-8],color)
    return out


def cube_vertices(margin=.22,size=.5,height_sign=1.):
    if size<=0 or margin<0 or margin+size>1 or height_sign not in (-1.,1.):raise ValueError('Cube base must fit inside the unit support square')
    m,b=margin,margin+size;base=np.array([[m,m,0.],[b,m,0.],[b,b,0.],[m,b,0.]])
    top=base.copy();top[:,2]=height_sign*size
    return np.vstack([base,top])


def face_statistics(camera, light_direction=(.05,.4,.92),ambient=.2):
    l=np.asarray(light_direction,dtype=float);length=np.linalg.norm(l)
    if l.shape!=(3,) or not np.isfinite(l).all() or length<1e-10 or not 0<=ambient<=1:raise ValueError('Invalid light or ambient intensity')
    l/=length;center=np.mean(camera,axis=0);records=[]
    for name,ids in FACES:
        face=camera[list(ids)];c=face.mean(axis=0);n=np.cross(face[1]-face[0],face[2]-face[0]);n/=np.linalg.norm(n)
        if n@(c-center)<0:n=-n;ids=tuple(reversed(ids))
        brightness=float(np.clip(max(ambient,n@(-l)),0.,1.))
        records.append({'face':name,'vertices':list(ids),'normal_camera':n.tolist(),'brightness':brightness,'mean_depth':float(c[2]),'visible':bool(n@(-c)>0)})
    return records


def render_cube(image,K,R,t,height_sign,margin=.22,size=.5,light_direction=(.05,.4,.92),ambient=.2):
    vertices=cube_vertices(margin,size,height_sign);pixels,camera=project_points(K,R,t,vertices)
    wire=image.copy()
    for i,j in EDGES:line(wire,pixels[i],pixels[j],(210,85,40),2)
    records=face_statistics(camera,light_direction,ambient);shaded=image.copy();base=np.array([65.,175.,255.])
    for face in sorted((f for f in records if f['visible']),key=lambda f:f['mean_depth'],reverse=True):
        poly=np.rint(pixels[face['vertices']]).astype(np.int32)
        color=tuple((base*face['brightness']).round().astype(int).tolist())
        cv2.fillConvexPoly(shaded,poly,color,cv2.LINE_AA);cv2.polylines(shaded,[poly],True,(30,65,105),2,cv2.LINE_AA)
    return wire,shaded,records,vertices,pixels,camera
