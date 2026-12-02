"""Append current observations to the existing frozen-teacher view builder."""
from types import SimpleNamespace

from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealViews


class CausalFovealIndex(PeripheralFovealViews):
    """A single-video index over the stream's append-only observations list."""

    def __init__(self, spec, upstream, *, periph_max_side=704):
        self.video_key = spec['target'], spec['video_id']
        self.history = spec['observations']
        self.cursor = 0
        self.last_frame = None
        # Share the registered view and rendering implementations and only
        # replace construction of the progressively revealed observation index.
        super().__init__([dict(spec, observations=[])], upstream, periph_max_side=periph_max_side)
        self.extend(spec)

    def extend(self, spec):
        assert (spec['target'], spec['video_id']) == self.video_key
        assert spec['observations'] is self.history and len(self.history) >= self.cursor
        for row in self.history[self.cursor:]:
            frame, track = row['frame_id'], row['track_id']
            key = self.video_key, frame, track
            assert self.last_frame is None or frame >= self.last_frame
            assert key not in self.observations
            x, y, w, h = row['bbox_xywh']
            box = x, y, x+w, y+h
            ob = SimpleNamespace(frame_id=frame, track_id=track, bbox_xyxy=box)
            self.observations[key] = ob
            self.tracks[self.video_key, track].append(ob)
            self.frame_boxes[self.video_key, frame].append(box)
            self.last_frame = frame
        self.cursor = len(self.history)
