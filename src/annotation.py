"""Validate saved annotations or create them interactively in a local OpenCV window."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .geometry import finite_array,image_lines


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_annotation(ann, image_shape=None, image_path=None):
    size=ann['image_size'];w,h=int(size['width']),int(size['height'])
    if w<2 or h<2:raise ValueError('Invalid image dimensions')
    if image_shape is not None and tuple(image_shape[:2])!=(h,w):raise ValueError('Annotation image dimensions do not match input')
    if image_path is not None and ann.get('image_sha256') and sha256(image_path)!=ann['image_sha256']:
        raise ValueError('Annotation is for different image bytes; create new annotations')
    quad=finite_array(ann['quad_ordered'],(4,2))
    if not cv2.isContourConvex(quad.astype(np.float32)) or abs(cv2.contourArea(quad.astype(np.float32)))<4:
        raise ValueError('Four distinct corners in cyclic perimeter order are required')
    groups={g:finite_array(ann[f'lines_{g}']) for g in ('u','v')}
    for g,segs in groups.items():
        if segs.ndim!=3 or segs.shape[1:]!=(2,2) or len(segs)<4:raise ValueError(f'At least four segments are required for direction {g}')
        image_lines(segs)
    for points in [quad,*[v.reshape(-1,2) for v in groups.values()]]:
        if np.any(points<0) or np.any(points[:,0]>w-1) or np.any(points[:,1]>h-1):raise ValueError('Annotation coordinates must lie inside the image')
    return quad,groups


def load_annotation(path, image_shape=None, image_path=None):
    ann=json.loads(Path(path).read_text(encoding='utf-8'));quad,groups=validate_annotation(ann,image_shape,image_path)
    return ann,quad,groups


def overlay(image, quad, groups):
    out=image.copy()
    for i,pt in enumerate(quad):
        xy=tuple(np.rint(pt).astype(int));cv2.circle(out,xy,5,(220,65,215),-1,cv2.LINE_AA)
        cv2.putText(out,f'P{i}',(xy[0]+7,xy[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.65,(220,65,215),2,cv2.LINE_AA)
    if len(quad)==4:cv2.polylines(out,[np.rint(quad).astype(np.int32)],True,(220,65,215),2,cv2.LINE_AA)
    for g,segs in groups.items():
        color=(70,190,85) if g=='u' else (40,170,255)
        for a,b in segs:
            a,b=tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int));cv2.line(out,a,b,color,2,cv2.LINE_AA)
            cv2.circle(out,a,3,color,-1,cv2.LINE_AA);cv2.circle(out,b,3,color,-1,cv2.LINE_AA)
    return out


def annotate(image_path,output):
    out=Path(output)
    if out.exists():raise FileExistsError(f'Choose a new annotation path: {out}')
    image=cv2.imread(str(image_path));
    if image is None:raise FileNotFoundError(image_path)
    h,w=image.shape[:2];scale=min(1.,1200/w,800/h);display_w,display_h=round(w*scale),round(h*scale)
    quad=[];groups={'u':[],'v':[]};state={'mode':'q','pending':None};win='AR Cube annotation'
    def click(event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN:return
        p=[min(w-1,x*w/display_w),min(h-1,y*h/display_h)]
        if state['mode']=='q':
            if len(quad)<4:quad.append(p)
        elif state['pending'] is None:state['pending']=p
        else:groups[state['mode']].append([state['pending'],p]);state['pending']=None
    print('q: corners clockwise P0,P1,P2,P3 | 1: direction u | 2: direction v | u: undo | c: clear all | s: save/exit | Esc: cancel')
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(win,click)
    try:
        while True:
            canvas=overlay(image,np.asarray(quad).reshape(-1,2),groups)
            if state['pending'] is not None:cv2.circle(canvas,tuple(np.rint(state['pending']).astype(int)),6,(255,255,255),-1)
            canvas=cv2.resize(canvas,(display_w,display_h),interpolation=cv2.INTER_AREA)
            cv2.imshow(win,canvas);key=cv2.waitKey(25)&255
            if key==27:print('Cancelled; no file saved.');break
            if key in (ord('q'),ord('1'),ord('2')):state.update(mode={ord('q'):'q',ord('1'):'u',ord('2'):'v'}[key],pending=None)
            if key==ord('u'):
                if state['pending'] is not None:state['pending']=None
                elif state['mode']=='q' and quad:quad.pop()
                elif state['mode']!='q' and groups[state['mode']]:groups[state['mode']].pop()
            if key==ord('c'):quad.clear();groups['u'].clear();groups['v'].clear();state['pending']=None
            if key==ord('s'):
                data={'image_size':{'width':w,'height':h},'image_sha256':sha256(image_path),'quad_ordered':quad,'lines_u':groups['u'],'lines_v':groups['v'],'provenance':'New local interactive annotation'}
                try:validate_annotation(data,image.shape,image_path)
                except ValueError as exc:print(exc);continue
                out.parent.mkdir(parents=True,exist_ok=True)
                with out.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)
                print('Saved',out);break
    finally:cv2.destroyAllWindows()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',required=True);p.add_argument('--output',required=True);a=p.parse_args();annotate(a.image,a.output)
