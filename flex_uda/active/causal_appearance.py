"""Historical 3844D appearance block reconstructed from observations available at a frame."""
import numpy as np


class PrefixAppearance:
    def __init__(self):
        self.frame = None
        self.history = {}

    def update(self, frame, track_ids, descriptors, valid):
        # A frame is delivered atomically. No video duration or terminal track list is provided.
        ids = np.asarray(track_ids, dtype=np.int64)
        raw = np.asarray(descriptors, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        assert (self.frame is None or frame > self.frame) and len(set(ids)) == len(ids)
        assert raw.shape == (len(ids), 768) and valid.shape == (len(ids),)
        self.frame = frame
        current = raw / np.sqrt(np.square(raw).mean(axis=1, keepdims=True)).clip(min=1e-8)
        current[~valid] = 0
        rows = np.zeros((len(ids), 3844), dtype=np.float32)
        for i, tid in enumerate(ids):
            seen = self.history.setdefault(int(tid), [])
            seen.append((frame, current[i].copy(), valid[i]))
            # Same first/middle/last rule as samples_for, applied to the prefix.
            indices = np.linspace(0, len(seen) - 1, min(3, len(seen))).round().astype(int)
            anchors = rows[i, :2304].reshape(3, 768)
            present = rows[i, 2304:2307]
            for slot, index in enumerate(indices):
                _, anchors[slot], present[slot] = seen[index]
            rows[i, 2307:3075] = current[i]
            rows[i, 3075] = valid[i]
            rows[i, 3076:] = anchors.sum(axis=0) / max(present.sum(), 1)
        return rows
