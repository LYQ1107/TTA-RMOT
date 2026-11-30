"""Human-inspired Task-Adaptive Peripheral-Foveal + Classical Ego-Compensated Motion visual interface (Route 1 v5).

Strictly additive & non-destructive:
  - Uses the EXACT SAME frozen Qwen3-VL-2B-Instruct weights (SHA256 verified, 0 fine-tuning, 0 extra LLMs/VLMs).
  - Strictly causal: ONLY uses observations with frame_id <= t (explicit assertion on every call, 0 future frames).
  - Zero GT access: operates purely on pre-computed unlabeled detector tracks and raw RGB frames.
  - Classical Ego-Motion Compensation (Innovation 2 -> Innovation 1 coupling):
      Estimates 2D camera ego-homography H_{t_prev -> t} via static-background Lucas-Kanade optical flow + RANSAC
      (masking out all foreground detected boxes so only static road/buildings/background drive H).
      Separates true world motion (moving / oncoming / same-direction-pace) from apparent roadside parallax (parked!).
  - Task-Adaptive Cortical Routing (Ventral Foveal vs Dorsal Peripheral-Foveal):
      * Pure appearance queries (e.g., DanceTrack clothing, SportsMOT jersey-color-only) -> Clean High-Res Foveal Crop
        (no distracting crowded full-frame background!).
      * Spatial / Team-Side / Role queries (SportsMOT dark/light/left/right/libero/goalkeeper) -> Peripheral Red-Box +
        Clean Foveal Close-Up + horizontal position cue (no noisy trails!).
      * Driving / Motion / Vehicle-Context scenes (KITTI C2/C5) -> Peripheral Red-Box + Clean Foveal Close-Up +
        Classical Ego-Compensated World-Motion & Position Cue (with true world-motion trail only when moving!).
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, OrderedDict
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from flex_tta.runtime.pf_receipts import file_sha
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.active.teacher_client import LocalTeacher, REVISION
from flex_uda.teacher.decompose_inputs import PairedViews, images_sha
from flex_uda.teacher.teacher_cache import TeacherCache, request_key
from flex_uda.teacher.yestrack_backend import FrozenYesTrack

EXPECTED_WEIGHT_SHA = '9a13380b4279bc98f4680bd083ff4995fdcfec120cfded459513be90d041a956'

PF_DUAL_PROMPT = (
    'Image 1 shows the full scene with the target object inside the red box'
    '{trail_note}. Image 2 is a zoomed close-up of that exact target object. '
    'Consider both its scene position/motion in Image 1 and its fine appearance in Image 2. '
    'Does this target object match the description: "{expression}"? Answer Yes or No.'
)

PF_EGO_ROUTED_PROMPT = (
    'Image 1 shows the full scene with the target inside the red box. '
    'Image 2 is a zoomed close-up of that target. '
    'Observed scene cue (up to current frame): {causal_cue}. '
    'Does this target match the description: "{expression}"? Answer Yes or No.'
)

PF_EGO_STRICT_PROMPT = (
    'Image 1 shows the full scene with the target inside the red box. '
    'Image 2 is a zoomed close-up of that target. '
    'Observed scene cue (up to current frame): {causal_cue}. '
    'Answer Yes ONLY if EVERY detail in "{expression}" (appearance/color, position, and moving/parked/direction state) '
    'clearly matches this target; if ANY detail conflicts or is uncertain, answer No. Answer Yes or No.'
)

PF_SPORTS_DUAL_PROMPT = (
    'Image 1 shows the full court/field with the target player inside the red box. '
    'Image 2 is a zoomed close-up of that player. '
    'Target position in scene: {pos_cue}. '
    'Does this player match the description: "{expression}"? Answer Yes or No.'
)

PF_SPATIAL_DUAL_PROMPT = (
    'Image 1 shows the full scene with the target inside the red box. '
    'Image 2 is a zoomed close-up of that target. '
    'Target position in scene: {pos_cue}. '
    'Does this target match the description: "{expression}"? Answer Yes or No.'
)

PF_SPORTS_STRICT_PROMPT = (
    'Image 1 shows the full court/field with the target player inside the red box. '
    'Image 2 is a zoomed close-up of that player. '
    'Target position in scene: {pos_cue}. '
    'Answer Yes ONLY if BOTH the team/side/role in Image 1 and the jersey appearance in Image 2 match '
    '"{expression}"; otherwise answer No. Answer Yes or No.'
)

_SPATIAL_ROLE_TOKENS = (
    'left', 'right', 'side', 'dark-side', 'light-side', 'libero', 'goalkeeper',
    'goalie', 'referee', 'front', 'back', 'behind', 'ahead', 'middle', 'center',
    'moving', 'parked', 'stationary', 'transit', 'motion', 'opposite', 'same direction',
    'heading', 'traveling', 'driving', 'turning', 'approaching', 'receding', 'stopping',
)

# FACE-v6: whole-word token sets (avoid substring false hits such as 'back' in 'backpack', 'side' in 'inside')
_STATIC_SPATIAL_ROLE_WORDS = frozenset((
    'left', 'right', 'side', 'sides', 'libero', 'goalkeeper', 'goalie', 'referee',
    'front', 'back', 'behind', 'ahead', 'middle', 'center', 'centre', 'team',
))

_COURT_PARTICIPANT_WORDS = frozenset((
    'player', 'players', 'team', 'libero', 'goalkeeper', 'goalie', 'referee',
))


def _query_word_set(expression: str):
    import re as _re
    return set(_re.findall(r'[a-z]+', str(expression).lower()))


def classify_semantic_cortical_route(expression: str, orig_view: str = 'CROP'):
    """FACE-v6 Zero-Dataset-Hardcoding Semantic Cortical Routing (driven by Innovation 2's parse_v4_query_semantics).

    Routes purely from universal query semantics (ZERO dataset-name checks!):
      - 'DORSAL_EGO_KINEMATIC' : Road-vehicle entities (ent > 0) OR explicit motion/heading/CLIP queries
                                 -> Peripheral Red-Box + Clean Foveal Close-Up + Classical LK+RANSAC Ego-Homography
                                    (entity-consistent phrasing: road/vehicle for ent > 0, universal human/agent for ent <= 0).
      - 'DORSAL_SPATIAL'       : Spatial/side/team-role queries without temporal motion
                                 -> Peripheral Red-Box + Clean Foveal Close-Up + horizontal scene position cue.
      - 'FOVEAL_CLEAN'         : Pure clothing/appearance queries
                                 -> Crisp un-dimmed high-resolution foveal close-up crop.
    """
    attr = parse_v4_query_semantics([expression])[0]
    words = _query_word_set(expression)
    if attr['ent'] > 0 or attr['mot'] != 0 or attr['hdir'] != 0 or orig_view == 'CLIP':
        return 'DORSAL_EGO_KINEMATIC', attr
    if attr['side'] != 0 or orig_view == 'FRAME_BOX' or (words & _STATIC_SPATIAL_ROLE_WORDS):
        return 'DORSAL_SPATIAL', attr
    return 'FOVEAL_CLEAN', attr


def _needs_peripheral_context(target: str, expression: str, orig_view: str) -> str:
    """Task-Adaptive Cortical Routing (0 GT, purely from target domain & query semantics).

    Returns:
      - 'DRIVING_EGO'   : KITTI-V2 driving scenes (need ego-compensated world motion + global lane + close-up)
      - 'SPORTS_DUAL'   : SportsMOT spatial/side/role queries (need court context + close-up)
      - 'FOVEAL_CLEAN'  : Pure appearance/clothing queries (DanceTrack & SportsMOT color-only) -> crisp single crop!
    """
    if target == 'KITTI-V2':
        return 'DRIVING_EGO'
    low = expression.lower()
    if target == 'SportsMOT':
        if orig_view == 'FRAME_BOX' or any(tok in low for tok in _SPATIAL_ROLE_TOKENS):
            return 'SPORTS_DUAL'
        return 'FOVEAL_CLEAN'
    # DanceTrack (CHECKLIST): pure clothing appearance unless explicit spatial/motion token present
    if any(tok in low for tok in ('left', 'right', 'front', 'back', 'center', 'middle', 'moving', 'jumping', 'turning')):
        return 'SPORTS_DUAL'
    return 'FOVEAL_CLEAN'


def _causal_history(track_obs, t, delta, offsets=(6, 4, 2, 1, 0)):
    """Return strictly causal observations of a track at or before frame t."""
    times = [o.frame_id for o in track_obs]
    pts = []
    for off in offsets:
        wanted = t - off * delta
        j = bisect_right(times, wanted) - 1
        if j >= 0:
            ob = track_obs[j]
            if ob.frame_id > t:
                raise ValueError(f'Causal violation: {ob.frame_id} > {t}')
            if not pts or pts[-1].frame_id != ob.frame_id:
                pts.append(ob)
    if not pts or pts[-1].frame_id != t:
        j = bisect_right(times, t) - 1
        if j >= 0 and track_obs[j].frame_id <= t:
            if not pts or pts[-1].frame_id != track_obs[j].frame_id:
                pts.append(track_obs[j])
    if any(o.frame_id > t for o in pts):
        raise ValueError('Causal violation in track history')
    return pts


def compute_ego_homography_lk(g_prev, g_cur, fg_prev_xyxy, fg_cur_xyxy, *, scale=0.5):
    """Classical causal static-background ego-motion homography H_{prev -> cur} via LK + RANSAC (0 neural models)."""
    s0 = cv2.resize(g_prev, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    s1 = cv2.resize(g_cur, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = s0.shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    for x1, y1, x2, y2 in fg_prev_xyxy:
        mx1 = max(0, int((x1 - 4) * scale))
        my1 = max(0, int((y1 - 4) * scale))
        mx2 = min(w, int((x2 + 4) * scale))
        my2 = min(h, int((y2 + 4) * scale))
        mask[my1:my2, mx1:mx2] = 0
    pts0 = cv2.goodFeaturesToTrack(s0, maxCorners=200, qualityLevel=0.01, minDistance=6, mask=mask)
    if pts0 is None or len(pts0) < 10:
        return None, 0.0
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(s0, s1, pts0, None, winSize=(15, 15), maxLevel=3)
    if pts1 is None or st is None:
        return None, 0.0
    ok = st.reshape(-1) == 1
    if int(ok.sum()) < 8:
        return None, 0.0
    p0 = pts0[ok].reshape(-1, 2) / scale
    p1 = pts1[ok].reshape(-1, 2) / scale
    keep = np.ones(len(p1), dtype=bool)
    for x1, y1, x2, y2 in fg_cur_xyxy:
        keep &= ~((p1[:, 0] >= x1 - 4) & (p1[:, 0] <= x2 + 4) & (p1[:, 1] >= y1 - 4) & (p1[:, 1] <= y2 + 4))
    if int(keep.sum()) < 8:
        keep[:] = True
    H, _ = cv2.findHomography(p0[keep], p1[keep], cv2.RANSAC, 3.0)
    bg_med = float(np.median(np.linalg.norm(p1[keep] - p0[keep], axis=1)))
    return H, bg_med


def classify_ego_compensated_motion(cur_obs, prev_obs, H, bg_med, img_w, img_h):
    """Classify strictly causal physical driving-scene motion state from ego-compensated homography H."""
    x1, y1, x2, y2 = cur_obs.bbox_xyxy
    cx = 0.5 * (x1 + x2) / max(img_w, 1)
    cy = 0.5 * (y1 + y2) / max(img_h, 1)
    w1, h1 = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    diag = math.hypot(w1, h1)
    horiz = 'left side of road' if cx < 0.44 else ('right side of road' if cx > 0.56 else 'center lane ahead')

    if prev_obs is None or prev_obs.frame_id >= cur_obs.frame_id:
        return dict(horiz=horiz, cx=cx, cy=cy, motion_state='unknown', is_world_moving=False,
                    text=f'position={horiz} ({cx:.2f}, {cy:.2f})')

    px1, py1, px2, py2 = prev_obs.bbox_xyxy
    pw, ph = max(px2 - px1, 1.0), max(py2 - py1, 1.0)
    c0 = np.array([0.5 * (px1 + px2), 0.5 * (py1 + py2)], dtype=np.float64)
    c1 = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64)
    raw_d = float(np.linalg.norm(c1 - c0))
    raw_scale = math.sqrt((w1 * h1) / (pw * ph))
    dt = max(cur_obs.frame_id - prev_obs.frame_id, 1)

    if H is not None:
        corners0 = np.array([[px1, py1, 1.0], [px2, py1, 1.0], [px2, py2, 1.0], [px1, py2, 1.0]], dtype=np.float64)
        wc = (H @ corners0.T).T
        wc = wc[:, :2] / np.maximum(wc[:, 2:3], 1e-8)
        w_center = wc.mean(axis=0)
        w_area = max((wc[:, 0].max() - wc[:, 0].min()) * (wc[:, 1].max() - wc[:, 1].min()), 1.0)
        ego_scale = math.sqrt((w1 * h1) / w_area)
        world_d = float(np.linalg.norm(c1 - w_center))
    else:
        ego_scale = raw_scale
        world_d = raw_d

    world_norm = world_d / max(diag, 18.0)
    raw_norm = raw_d / max(diag, 18.0)
    # Physical projective-geometry classification (ego-compensated!)
    if bg_med >= 5.0:
        # Ego vehicle is driving forward!
        if (0.40 <= cx <= 0.60) and raw_d < max(12.0, 0.16 * diag) and (0.86 <= raw_scale <= 1.14):
            # Stays near Focus of Expansion at steady size while road sweeps past -> driving in SAME direction!
            state = 'moving_same_direction'
            desc = 'moving in the same direction ahead of ego camera (steady pace on road)'
            is_mov = True
        elif world_norm >= 0.36 or ego_scale >= 1.22:
            # Significant motion beyond ego-camera homography -> genuinely moving in world!
            if ego_scale >= 1.18 or raw_scale >= 1.20:
                state = 'moving_approaching'
                desc = 'actively moving and approaching rapidly (likely opposite direction)'
            else:
                state = 'moving_world'
                desc = 'actively moving in traffic (ego-compensated world motion)'
            is_mov = True
        elif (world_d / max(raw_d, 1.0) <= 0.68) and (0.82 <= ego_scale <= 1.18) and (cx < 0.43 or cx > 0.57):
            # Roadside vehicle whose image shift matches static background homography -> PARKED!
            state = 'parked_stationary'
            desc = 'stationary / parked along the roadside (image shift matches camera ego-motion)'
            is_mov = False
        elif world_norm <= 0.20 and raw_norm <= 0.16 and bg_med < 12.0:
            state = 'parked_stationary'
            desc = 'stationary / parked'
            is_mov = False
        else:
            state = 'uncertain_motion'
            desc = 'motion uncertain (check headlights/taillights and lane position)'
            is_mov = False
    else:
        # Ego vehicle is nearly stopped (e.g., at intersection)
        if world_norm >= 0.22 or raw_norm >= 0.22:
            state = 'moving_world'
            desc = 'actively moving across the scene'
            is_mov = True
        elif world_norm <= 0.08 and raw_norm <= 0.08:
            state = 'parked_stationary'
            desc = 'stationary / parked'
            is_mov = False
        else:
            state = 'uncertain_motion'
            desc = 'slow or stationary'
            is_mov = False

    text = f'position={horiz} ({cx:.2f}, {cy:.2f}), world_motion={desc}'
    return dict(
        horiz=horiz, cx=cx, cy=cy, motion_state=state, is_world_moving=is_mov,
        raw_d=round(raw_d, 1), world_d=round(world_d, 1), ego_scale=round(ego_scale, 2),
        bg_med=round(bg_med, 1), dt=int(dt), text=text,
    )


def classify_universal_agent_ego_motion(cur_obs, prev_obs, H, bg_med, img_w, img_h):
    """Strictly causal ego-compensated world-motion cue for non-vehicle agents (pedestrians/humans/general objects)."""
    x1, y1, x2, y2 = cur_obs.bbox_xyxy
    cx = 0.5 * (x1 + x2) / max(img_w, 1)
    cy = 0.5 * (y1 + y2) / max(img_h, 1)
    w1, h1 = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    diag = math.hypot(w1, h1)
    horiz = 'left side of scene' if cx < 0.44 else ('right side of scene' if cx > 0.56 else 'center of scene')

    if prev_obs is None or prev_obs.frame_id >= cur_obs.frame_id:
        return dict(
            horiz=horiz, cx=cx, cy=cy, motion_state='unknown', is_world_moving=False,
            text=f'position={horiz} ({cx:.2f}, {cy:.2f})',
        )

    px1, py1, px2, py2 = prev_obs.bbox_xyxy
    pw, ph = max(px2 - px1, 1.0), max(py2 - py1, 1.0)
    c0 = np.array([0.5 * (px1 + px2), 0.5 * (py1 + py2)], dtype=np.float64)
    c1 = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64)
    raw_d = float(np.linalg.norm(c1 - c0))
    raw_scale = math.sqrt((w1 * h1) / (pw * ph))
    dt = max(cur_obs.frame_id - prev_obs.frame_id, 1)

    if H is not None:
        corners0 = np.array([[px1, py1, 1.0], [px2, py1, 1.0], [px2, py2, 1.0], [px1, py2, 1.0]], dtype=np.float64)
        wc = (H @ corners0.T).T
        wc = wc[:, :2] / np.maximum(wc[:, 2:3], 1e-8)
        w_center = wc.mean(axis=0)
        w_area = max((wc[:, 0].max() - wc[:, 0].min()) * (wc[:, 1].max() - wc[:, 1].min()), 1.0)
        ego_scale = math.sqrt((w1 * h1) / w_area)
        world_vec = c1 - w_center
        world_d = float(np.linalg.norm(world_vec))
    else:
        ego_scale = raw_scale
        world_vec = c1 - c0
        world_d = raw_d

    world_norm = world_d / max(diag, 18.0)
    raw_norm = raw_d / max(diag, 18.0)
    if world_norm >= 0.22 or ego_scale >= 1.22 or (bg_med < 5.0 and raw_norm >= 0.20):
        if ego_scale >= 1.22 and world_norm < 0.22:
            dir_h = 'approaching the camera'
        else:
            dir_h = 'moving rightward' if world_vec[0] > 4.0 else ('moving leftward' if world_vec[0] < -4.0 else 'moving')
        state = 'moving_world'
        desc = f'actively walking/moving ({dir_h}, ego-compensated)'
        is_mov = True
    elif world_norm <= 0.10 and (bg_med < 5.0 or (world_d / max(raw_d, 1.0) <= 0.65)):
        state = 'stationary'
        desc = 'standing still / stationary relative to background'
        is_mov = False
    else:
        state = 'uncertain_motion'
        desc = 'slow or subtle motion (check body pose and facing direction)'
        is_mov = False

    text = f'position={horiz} ({cx:.2f}, {cy:.2f}), world_motion={desc}'
    return dict(
        horiz=horiz, cx=cx, cy=cy, motion_state=state, is_world_moving=is_mov,
        raw_d=round(raw_d, 1), world_d=round(world_d, 1), ego_scale=round(ego_scale, 2),
        bg_med=round(bg_med, 1), dt=int(dt), text=text,
    )


def _draw_peripheral_frame(full_im, cur_obs, history_pts=None, *, max_side=704, box_color=(255, 40, 40), draw_trail=False):
    """Render full-frame peripheral context with crisp red target box (and optional verified motion trail)."""
    ratio = min(1.0, float(max_side) / max(full_im.size))
    nw = max(32, int(round(full_im.width * ratio)))
    nh = max(32, int(round(full_im.height * ratio)))
    im = full_im.resize((nw, nh), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)

    has_trail = False
    if draw_trail and history_pts is not None and len(history_pts) >= 2:
        centers = [
            (0.5 * (o.bbox_xyxy[0] + o.bbox_xyxy[2]) * ratio, 0.5 * (o.bbox_xyxy[1] + o.bbox_xyxy[3]) * ratio)
            for o in history_pts
        ]
        if math.hypot(centers[-1][0] - centers[0][0], centers[-1][1] - centers[0][1]) >= 4.0:
            has_trail = True
            draw.line(centers, fill=(0, 235, 255), width=2)
            r0 = 3
            draw.ellipse((centers[0][0] - r0, centers[0][1] - r0, centers[0][0] + r0, centers[0][1] + r0), fill=(255, 230, 0))

    box = [v * ratio for v in cur_obs.bbox_xyxy]
    draw.rectangle(box, outline=box_color, width=3)
    return im, has_trail


def _draw_foveal_crop(full_im, obs, upstream, *, image_size=320, margin_ratio=0.20, draw_inner_box=False):
    """Crisp high-res foveal close-up crop (clean by default so colors/details are never occluded)."""
    x1, y1, x2, y2 = obs.bbox_xyxy
    box_xywh = (x1, y1, x2 - x1, y2 - y1)
    bounds = upstream['xywh_to_xyxy_with_margin'](box_xywh, full_im.size, margin_ratio, None, 8)
    crop = upstream['crop_with_margin'](full_im, box_xywh, margin_ratio, None, 8)
    if crop is None:
        raise ValueError('Invalid ROI for foveal crop')
    cw, ch = crop.size
    resized = crop.resize((image_size, image_size), Image.Resampling.BICUBIC)
    if draw_inner_box and cw > 0 and ch > 0:
        sx = float(image_size) / float(cw)
        sy = float(image_size) / float(ch)
        rx1 = max(1.0, (x1 - bounds[0]) * sx)
        ry1 = max(1.0, (y1 - bounds[1]) * sy)
        rx2 = min(image_size - 2.0, (x2 - bounds[0]) * sx)
        ry2 = min(image_size - 2.0, (y2 - bounds[1]) * sy)
        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
            ImageDraw.Draw(resized).rectangle((rx1, ry1, rx2, ry2), outline=(255, 40, 40), width=2)
    return resized


class PeripheralFovealViews(PairedViews):
    """Task-Adaptive Peripheral-Foveal + Classical Ego-Compensated Motion visual input builder."""

    def __init__(self, videos, upstream, *, periph_max_side=704, foveal_size=320):
        super().__init__(videos, upstream)
        self.periph_max_side = int(periph_max_side)
        self.foveal_size = int(foveal_size)
        self.frame_boxes = defaultdict(list)
        for (vkey, fid, tid), ob in self.observations.items():
            self.frame_boxes[(vkey, fid)].append(ob.bbox_xyxy)
        self._gray_cache = OrderedDict()
        self._gray_limit = 96
        self._ego_h_cache = OrderedDict()
        self._ego_h_limit = 512

    def _gray(self, video_key, frame_id):
        key = (video_key, frame_id)
        if key in self._gray_cache:
            val = self._gray_cache.pop(key)
            self._gray_cache[key] = val
            return val
        im = self.frame(video_key, frame_id)[0]
        g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        self._gray_cache[key] = g
        while len(self._gray_cache) > self._gray_limit:
            self._gray_cache.popitem(last=False)
        return g

    def _ego_homography(self, video_key, t_prev, t_cur):
        assert t_prev < t_cur, f'Causal violation: {t_prev} >= {t_cur}'
        key = (video_key, t_prev, t_cur)
        if key in self._ego_h_cache:
            val = self._ego_h_cache.pop(key)
            self._ego_h_cache[key] = val
            return val
        g0 = self._gray(video_key, t_prev)
        g1 = self._gray(video_key, t_cur)
        H, bg_med = compute_ego_homography_lk(
            g0, g1, self.frame_boxes[(video_key, t_prev)], self.frame_boxes[(video_key, t_cur)], scale=0.5
        )
        self._ego_h_cache[key] = (H, bg_med)
        while len(self._ego_h_cache) > self._ego_h_limit:
            self._ego_h_cache.popitem(last=False)
        return H, bg_med

    def build_pf_inputs(
        self, video_key, t, track_id, expression, *,
        orig_view='CROP', official_single_prompt='', pf_mode='PF_EGO_ROUTED',
    ):
        target, _ = video_key
        obs = self.observations[video_key, t, track_id]
        spec = self.video_specs[video_key]
        delta = int(spec['delta'])
        track_obs = self.tracks[video_key, track_id]
        full_cur = self.frame(video_key, t)[0]

        if pf_mode == 'FACE_V6':
            route_v6, attr = classify_semantic_cortical_route(expression, orig_view)
            if route_v6 == 'FOVEAL_CLEAN':
                crop_im = self.patch(video_key, obs)
                x1, y1, x2, y2 = obs.bbox_xyxy
                coord = f'{(x1 + x2) / 2 / full_cur.width:.3f} {(y1 + y2) / 2 / full_cur.height:.3f}'
                prompt = official_single_prompt.format(coord=coord, sentence=expression)
                return [crop_im], prompt, dict(pf_mode=pf_mode, route='FOVEAL_CLEAN', causal_frames=[t])

            if route_v6 == 'DORSAL_SPATIAL':
                periph_im, _ = _draw_peripheral_frame(
                    full_cur, obs, None, max_side=self.periph_max_side, draw_trail=False
                )
                foveal_im = _draw_foveal_crop(
                    full_cur, obs, self.upstream, image_size=self.foveal_size, margin_ratio=0.20, draw_inner_box=False
                )
                x1, y1, x2, y2 = obs.bbox_xyxy
                cx = 0.5 * (x1 + x2) / max(full_cur.width, 1)
                cy = 0.5 * (y1 + y2) / max(full_cur.height, 1)
                is_court = bool(_query_word_set(expression) & _COURT_PARTICIPANT_WORDS)
                if is_court:
                    horiz = 'left half of court/field' if cx < 0.45 else ('right half of court/field' if cx > 0.55 else 'center of court/field')
                    pos_cue = f'{horiz} ({cx:.2f}, {cy:.2f})'
                    prompt = PF_SPORTS_DUAL_PROMPT.format(pos_cue=pos_cue, expression=expression)
                else:
                    horiz = 'left side of scene' if cx < 0.45 else ('right side of scene' if cx > 0.55 else 'center of scene')
                    pos_cue = f'{horiz} ({cx:.2f}, {cy:.2f})'
                    prompt = PF_SPATIAL_DUAL_PROMPT.format(pos_cue=pos_cue, expression=expression)
                return [periph_im, foveal_im], prompt, dict(
                    pf_mode=pf_mode, route='DORSAL_SPATIAL', pos_cue=pos_cue, causal_frames=[t],
                )

            # DORSAL_EGO_KINEMATIC: Peripheral Red-Box + Clean Foveal + Classical LK+RANSAC Ego-Homography
            pts = _causal_history(track_obs, t, delta, offsets=(6, 4, 2, 1, 0))
            prev_obs = pts[0] if (len(pts) >= 2 and pts[0].frame_id < t) else None
            if prev_obs is not None:
                H, bg_med = self._ego_homography(video_key, prev_obs.frame_id, t)
            else:
                H, bg_med = None, 0.0
            if attr['ent'] > 0:
                ego_info = classify_ego_compensated_motion(obs, prev_obs, H, bg_med, full_cur.width, full_cur.height)
            else:
                ego_info = classify_universal_agent_ego_motion(obs, prev_obs, H, bg_med, full_cur.width, full_cur.height)
            periph_im, has_trail = _draw_peripheral_frame(
                full_cur, obs, pts if ego_info['is_world_moving'] else None,
                max_side=self.periph_max_side, draw_trail=bool(ego_info['is_world_moving']),
            )
            foveal_im = _draw_foveal_crop(
                full_cur, obs, self.upstream, image_size=self.foveal_size, margin_ratio=0.20, draw_inner_box=False
            )
            prompt = PF_EGO_ROUTED_PROMPT.format(causal_cue=ego_info['text'], expression=expression)
            return [periph_im, foveal_im], prompt, dict(
                pf_mode=pf_mode, route='DORSAL_EGO_KINEMATIC', entity_sign=int(attr['ent']),
                has_trail=has_trail, ego_info=ego_info, causal_frames=[o.frame_id for o in pts],
            )

        route = _needs_peripheral_context(target, expression, orig_view)
        strict = (pf_mode == 'PF_EGO_STRICT')

        # 1. Ventral Foveal-Clean route (pure clothing/appearance: DanceTrack & SportsMOT jersey-only)
        if route == 'FOVEAL_CLEAN':
            crop_im = self.patch(video_key, obs)
            x1, y1, x2, y2 = obs.bbox_xyxy
            coord = f'{(x1 + x2) / 2 / full_cur.width:.3f} {(y1 + y2) / 2 / full_cur.height:.3f}'
            prompt = official_single_prompt.format(coord=coord, sentence=expression)
            return [crop_im], prompt, dict(pf_mode=pf_mode, route=route, causal_frames=[t])

        # 2. Dorsal SportsMOT Spatial / Team-Side / Role route (Peripheral Red-Box + Clean Foveal Close-Up)
        if route == 'SPORTS_DUAL':
            periph_im, _ = _draw_peripheral_frame(
                full_cur, obs, None, max_side=self.periph_max_side, draw_trail=False
            )
            foveal_im = _draw_foveal_crop(
                full_cur, obs, self.upstream, image_size=self.foveal_size, margin_ratio=0.20, draw_inner_box=False
            )
            x1, y1, x2, y2 = obs.bbox_xyxy
            cx = 0.5 * (x1 + x2) / max(full_cur.width, 1)
            cy = 0.5 * (y1 + y2) / max(full_cur.height, 1)
            horiz = 'left half of court/field' if cx < 0.45 else ('right half of court/field' if cx > 0.55 else 'center of court/field')
            pos_cue = f'{horiz} ({cx:.2f}, {cy:.2f})'
            tmpl = PF_SPORTS_STRICT_PROMPT if strict else PF_SPORTS_DUAL_PROMPT
            prompt = tmpl.format(pos_cue=pos_cue, expression=expression)
            return [periph_im, foveal_im], prompt, dict(pf_mode=pf_mode, route=route, pos_cue=pos_cue, causal_frames=[t])

        # 3. Dorsal Driving Ego-Compensated route (KITTI-V2: Peripheral Red-Box + Clean Foveal + Ego-Homography Motion!)
        pts = _causal_history(track_obs, t, delta, offsets=(6, 4, 2, 1, 0))
        prev_obs = pts[0] if (len(pts) >= 2 and pts[0].frame_id < t) else None
        if prev_obs is not None:
            H, bg_med = self._ego_homography(video_key, prev_obs.frame_id, t)
        else:
            H, bg_med = None, 0.0
        ego_info = classify_ego_compensated_motion(obs, prev_obs, H, bg_med, full_cur.width, full_cur.height)
        periph_im, has_trail = _draw_peripheral_frame(
            full_cur, obs, pts if ego_info['is_world_moving'] else None,
            max_side=self.periph_max_side, draw_trail=bool(ego_info['is_world_moving']),
        )
        foveal_im = _draw_foveal_crop(
            full_cur, obs, self.upstream, image_size=self.foveal_size, margin_ratio=0.20, draw_inner_box=False
        )
        tmpl = PF_EGO_STRICT_PROMPT if strict else PF_EGO_ROUTED_PROMPT
        prompt = tmpl.format(causal_cue=ego_info['text'], expression=expression)
        return [periph_im, foveal_im], prompt, dict(
            pf_mode=pf_mode, route=route, has_trail=has_trail,
            ego_info=ego_info, causal_frames=[o.frame_id for o in pts],
        )


class PeripheralFovealTeacher(LocalTeacher):
    """Drop-in LocalTeacher using Task-Adaptive PeripheralFovealViews with unchanged frozen Qwen3-VL-2B-Instruct."""

    def __init__(self, root, videos, cache_path, *, pf_mode='PF_EGO_ROUTED', device='cuda:0', periph_max_side=704):
        import torch
        from flex_uda.a100.runtime import relocate

        self.root = Path(root)
        self.pf_mode = str(pf_mode)
        self.periph_max_side = int(periph_max_side)
        torch.cuda.set_device(torch.device(device))
        self.config = yaml.safe_load((self.root / 'configs/teacher/base_qwen2b.yaml').read_text())
        self.config['model_path'] = str(self.root / 'assets/teacher_Qwen3-VL-2B-Instruct')
        self.config['yestrack_source'] = str(relocate(self.config['yestrack_source']))
        assert self.config['revision'] == REVISION and self.config['lora_path'] is None
        self.prompts = yaml.safe_load((self.root / 'configs/teacher/prompts_v1.yaml').read_text())
        self.backend = FrozenYesTrack(self.config, device=device)
        assert self.backend.weight_sha == EXPECTED_WEIGHT_SHA
        self.views = PeripheralFovealViews(videos, self.backend.upstream, periph_max_side=self.periph_max_side)
        self.cache = TeacherCache(cache_path)
        self.stats = dict(logical_calls=0, new_calls=0, cache_hits=0, forward_seconds=0.0,
                          equivalent_forward_seconds=0.0, batches=0)
        self.image_shas = {}
        self._code_sha = file_sha(Path(__file__))
        self._orig_code_sha = file_sha(self.root / 'flex_uda/teacher/decompose_inputs.py')

    def set_videos(self, videos):
        self.views = PeripheralFovealViews(videos, self.backend.upstream, periph_max_side=self.periph_max_side)
        self.image_shas = {}

    def prepare(self, request):
        target, video, t, track, text, view = [
            request[k] for k in ('target', 'video_id', 'frame_id', 'track_id', 'query_text', 'view')
        ]
        key = (target, video)
        obs = self.views.observations[key, t, track]
        images, prompt, pf_info = self.views.build_pf_inputs(
            key, t, track, text,
            orig_view=view,
            official_single_prompt=self.prompts['official_single'],
            pf_mode=self.pf_mode,
        )
        spec = self.views.video_specs[key]
        image_key = (target, video, t)
        if image_key not in self.image_shas:
            path = Path(spec['image_root']) / f"{t + spec['image_offset']:06d}{spec['extension']}"
            self.image_shas[image_key] = file_sha(path)
        is_exact_orig_crop = (pf_info.get('route') == 'FOVEAL_CLEAN')
        info = dict(
            revision=REVISION,
            weight=self.backend.weight_sha,
            code=self._orig_code_sha if is_exact_orig_crop else self._code_sha,
            target=target,
            video=video,
            frame=t,
            track=track,
            query=request['query_id'],
            image=self.image_shas[image_key],
            visual=images_sha(images),
            prompt=prompt,
            bbox=list(obs.bbox_xyxy),
            method='CROP' if is_exact_orig_crop else self.pf_mode,
        )
        return request_key(info), images, prompt, dict(
            request,
            input=info,
            clip=pf_info,
            effective_view=view,
            clip_fallback=False,
        )


class PeripheralFovealDispatcher:
    """Drop-in replacement for TeacherDispatcher keeping 100% unchanged frozen Qwen3-VL-2B-Instruct."""

    def __init__(self, root, cache_path, *, pf_mode='PF_EGO_ROUTED', periph_max_side=704):
        self.root = Path(root)
        self.cache_path = Path(cache_path)
        self.pf_mode = str(pf_mode)
        self.periph_max_side = int(periph_max_side)
        self.client = None
        self.video_key = None

    def activate(self, context):
        import json
        from scripts.active_run import video_spec
        from flex_uda.a100.mechanism import metadata

        key = (context.case['target'], context.case['evaluated_video'])
        if key == self.video_key:
            return
        spec = video_spec(*key, metadata(key[0])['videos'][key[1]])
        if self.client is None:
            self.client = PeripheralFovealTeacher(
                self.root, [spec], self.cache_path,
                pf_mode=self.pf_mode, device='cuda:0', periph_max_side=self.periph_max_side,
            )
            print(json.dumps(dict(
                status='V5_PERIPHERAL_FOVEAL_FROZEN_QWEN_LOADED',
                pf_mode=self.pf_mode,
                GPU_worker=context.gpu,
                weight_sha=self.client.backend.weight_sha,
                load_seconds=round(self.client.backend.load_seconds, 3),
            )), flush=True)
        else:
            self.client.set_videos([spec])
        self.video_key = key

    def ask(self, context, requests):
        self.activate(context)
        return self.client.ask_many(requests)

    def close(self):
        return None if self.client is None else self.client.close()
