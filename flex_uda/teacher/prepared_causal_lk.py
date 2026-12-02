"""Reuse unchanged per-frame LK inputs across distinct causal frame pairs."""
from collections import OrderedDict, Counter

import cv2
import numpy as np

from flex_uda.teacher.causal_foveal_index import CausalFovealIndex


class PreparedCausalLK(CausalFovealIndex):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.half_frames = OrderedDict()
        self.corners = OrderedDict()
        self.lk_counts = Counter()

    @staticmethod
    def remember(cache,key,value,cap):
        cache[key] = value
        while len(cache)>cap:
            cache.popitem(last=False)
        return value

    def half(self, video_key, frame):
        key = video_key,frame
        if key in self.half_frames:
            self.half_frames.move_to_end(key)
            self.lk_counts['half_hits']+=1
            return self.half_frames[key]
        result = cv2.resize(self._gray(video_key,frame),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        self.lk_counts['half_new']+=1
        return self.remember(self.half_frames,key,result,96)

    def points(self, video_key, frame, image):
        boxes = tuple(self.frame_boxes[video_key,frame])
        key = video_key,frame,boxes
        if key in self.corners:
            self.corners.move_to_end(key)
            self.lk_counts['corner_hits']+=1
            return self.corners[key]
        h,w = image.shape
        foreground_free = np.full((h,w),255,np.uint8)
        for x1,y1,x2,y2 in boxes:
            mx1,my1 = max(0,int((x1-4)*.5)),max(0,int((y1-4)*.5))
            mx2,my2 = min(w,int((x2+4)*.5)),min(h,int((y2+4)*.5))
            foreground_free[my1:my2,mx1:mx2] = 0
        coords = cv2.goodFeaturesToTrack(image,maxCorners=200,qualityLevel=.01,minDistance=6,mask=foreground_free)
        self.lk_counts['corner_new']+=1
        return self.remember(self.corners,key,coords,96)

    def _ego_homography(self, video_key, t_prev, t_cur):
        assert t_prev < t_cur
        key = video_key,t_prev,t_cur
        if key in self._ego_h_cache:
            self._ego_h_cache.move_to_end(key)
            return self._ego_h_cache[key]
        previous = self.half(video_key,t_prev)
        current = self.half(video_key,t_cur)
        points = self.points(video_key,t_prev,previous)
        h,movement = self.solve(previous,current,points,self.frame_boxes[video_key,t_cur])
        return self.remember(self._ego_h_cache,key,(h,movement),self._ego_h_limit)

    @staticmethod
    def solve(previous,current,points,boxes):
        if points is None or len(points)<10:
            return None,0.
        after,flag,_ = cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(15,15),maxLevel=3)
        if after is None or flag is None:
            return None,0.
        valid = flag.reshape(-1)==1
        if int(valid.sum())<8:
            return None,0.
        p0 = points[valid].reshape(-1,2)/.5
        p1 = after[valid].reshape(-1,2)/.5
        keep = np.ones(len(p1),bool)
        for x1,y1,x2,y2 in boxes:
            keep &= ~((p1[:,0]>=x1-4)&(p1[:,0]<=x2+4)&(p1[:,1]>=y1-4)&(p1[:,1]<=y2+4))
        if int(keep.sum())<8:
            keep[:] = True
        h,_ = cv2.findHomography(p0[keep],p1[keep],cv2.RANSAC,3.)
        movement = float(np.median(np.linalg.norm(p1[keep]-p0[keep],axis=1)))
        return h,movement
