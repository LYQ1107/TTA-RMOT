"""Find a causal court-side reference when broadcast images crop the court corners."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from scripts import a800_face_sports_court_lines as full

NAME = 'face_sports_partial_court_20261203'
OUT = full.OUT.with_name(NAME)
REPORT = full.REPORT.with_name(NAME)


def surface(hsv):
    h,w = hsv.shape[:2]
    hue,sat,lum = hsv.transpose(2,0,1)
    warm = ((hue<=24)|(hue>=172))&(sat>=57)&(lum>=106)
    warm[:round(h*.31)] = False
    warm[round(h*.94):] = False
    gray = cv2.morphologyEx(warm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    gray = cv2.morphologyEx(gray,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    components,_ = cv2.findContours(gray,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not components:
        return None
    outer = cv2.convexHull(max(components,key=cv2.contourArea))
    if not .11<=cv2.contourArea(outer)/(w*h)<=.62:
        return None
    area = np.zeros_like(gray)
    cv2.fillConvexPoly(area,outer,1)
    y,x = np.nonzero(area)
    a,b = np.quantile(y,[.05,.95])
    mid = (a+b)*.5
    middle = np.abs(y-mid)<.08*(b-a)
    if not middle.any():
        return None
    left,right = np.quantile(x[middle],[.04,.96])
    if right-left<.25*w or b-a<.12*h:
        return None
    return area,((left+right)*.5,right-left,a,b)


def bisector(hsv,roi,geometry):
    center,width,top,bottom = geometry
    mid = (top+bottom)*.5
    white = ((hsv[:,:,1]<=68)&(hsv[:,:,2]>=166)&(roi>0)).astype(np.uint8)
    white = cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))*255
    lines = cv2.HoughLinesP(white,1,np.pi/180,14,minLineLength=16,maxLineGap=9)
    if lines is None:
        return None
    pool = []
    for ux,uy,vx,vy in lines.reshape(-1,4):
        dx,dy = vx-ux,vy-uy
        if abs(dy)<.30*(bottom-top) or abs(dx)>1.40*abs(dy):
            continue
        slope = dx/dy
        intercept = ux-uy*slope
        at_mid = slope*mid+intercept
        if abs(at_mid-center)>.42*width:
            continue
        pool.append((at_mid,slope,intercept,min(uy,vy),max(uy,vy)))
    best,result = None,None
    for a,b in combinations(pool,2):
        if a[0]>b[0]:
            a,b = b,a
        lo,max_y = max(a[3],b[3]),min(a[4],b[4])
        if not a[0]<center<b[0] or not .15<=(b[0]-a[0])/width<=.60:
            continue
        if max_y-lo<.20*(bottom-top) or abs((a[0]+b[0])*.5-center)>.18*width:
            continue
        length = a[4]-a[3]+b[4]-b[3]
        key = length,-abs((a[0]+b[0])*.5-center),max_y-lo
        if best is None or key>best:
            best=key
            result=((a[1]+b[1])*.5,(a[2]+b[2])*.5,lo,max_y)
    return result


def consistent(old,current,w):
    if old is None or current is None:
        return None
    y = np.array([max(old[2],current[2]),min(old[3],current[3])])
    if y[1]<=y[0] or np.max(np.abs((current[0]-old[0])*y+current[1]-old[1]))>.05*w:
        return None
    return current[0],current[1],int(y[0]),int(y[1])


def contract():
    cv2.setNumThreads(1)
    image = np.full((256,480,3),[92,198,110],np.uint8)
    patch = np.array([[-45,101],[430,101],[530,218],[-58,218]],np.int32)
    cv2.fillConvexPoly(image,patch,(9,117,215))
    cv2.line(image,(143,107),(124,206),(0,5,247),4)
    cv2.line(image,(291,110),(314,202),(0,5,247),4)
    roi,origin = surface(image)
    line = bisector(image,roi,origin)
    assert line is not None and 200<line[0]*160+line[1]<245
    assert consistent(line,line,480) is not None
    assert consistent(line,(line[0],line[1]+31.,line[2],line[3]),480) is None
    print('PASS clipped court, matched line pair, causal agreement and motion rejection',flush=True)


def observe(video,bank,obs,box,cutoff):
    colors = np.full((3,len(obs)),np.nan)
    root = Path(bank['image_root'])
    stats = Counter()
    scheduled = -10
    old = None
    for f,ix in full.gaze.by_frame(obs).items():
        if f>cutoff:
            break
        if f//5!=scheduled//5:
            p = root/f'{f:06d}.jpg'
            rgb = cv2.imread(str(p))
            assert rgb is not None,p
            width = 480
            height = round(rgb.shape[0]*width/rgb.shape[1])
            rgb = cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV)
            warm = surface(hsv)
            control = estimated = None
            stats['frames_read']+=1
            if warm is not None:
                roi,geometry = warm
                stats['shape_frames']+=1
                estimated = bisector(hsv,roi,geometry)
                stats['raw_line_frames'] += int(estimated is not None)
                if f-scheduled<=5:
                    control = consistent(old,estimated,width)
                stats['line_frames'] += int(control is not None)
            old = estimated
            scheduled = f
        assert 0<=f-scheduled<=4
        if warm is None:
            continue
        feet = np.column_stack((box[ix,0]+.5*box[ix,2],box[ix,1]+box[ix,3]))
        feet *= [width/bank['width'],height/bank['height']]
        xs,ys = np.rint(feet).astype(int).T
        within = (xs>=0)&(xs<width)&(ys>=0)&(ys<height)
        valid = np.flatnonzero(within)
        valid = valid[roi[ys[valid],xs[valid]]>0]
        if not len(valid):
            continue
        center,span,top,bottom = geometry
        colors[0,ix[valid]] = (feet[valid,0]-center)/span
        colors[1,ix[valid]] = (feet[valid,1]-top)/(bottom-top)
        if control is not None:
            slope,c,lo,hi = control
            y = feet[valid,1]
            legal = valid[(y>=lo)&(y<=hi)]
            colors[2,ix[legal]] = (feet[legal,0]-slope*feet[legal,1]-c)/span
    return colors,dict(stats)


def sensor(video):
    return full.generate_sensor(video,out=OUT,measure=observe)


def unit(item):
    return full.unit(item,out=OUT)


def generate():
    full.generate(out=OUT,check=contract,measure=sensor,produce=unit,protocol=REPORT.with_name(NAME+'_PROTOCOL.md'))


def evaluate():
    full.evaluate(out=OUT,report=REPORT,protocol_name=NAME)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
