"""Reserve some of the existing feature budget for the lower image."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import a800_face_ground_motion_bounds as ground

OUT = Path('/dev/shm/face_road_tile_20261204')
STOCK_PLANE = ground.ground_plane
OFFSETS = np.array([(a, b) for a in range(-4, 5) for b in range(-4, 5) if a*a+b*b < 25])


def erase(mask, points):
    h, w = mask.shape
    exclusion = np.rint(points).astype(int)[:, None, :] + OFFSETS
    x, y = exclusion.reshape(-1, 2).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    mask[y[valid], x[valid]] = 0


def corners(image, mask, limit):
    result = cv2.goodFeaturesToTrack(image, limit, .01, 5, mask=mask)
    return np.empty((0, 2), np.float32) if result is None else result[:, 0]


def tiled_features(gray, boxes, positions, tracks):
    assert not tracks
    h, w = gray.shape
    mask = np.full(gray.shape, 255, np.uint8)
    for x0, y0, x1, y1 in boxes[positions].astype(int):
        mask[max(y0-2, 0):min(y1+3, h), max(x0-2, 0):min(x1+3, w)] = 0
    initial = corners(gray, mask, 120)
    erase(mask, initial)
    groups = [initial]
    left = np.linspace(0, w, 5, dtype=int)
    top = np.linspace(int(np.ceil(.45*h)), h, 3, dtype=int)
    for i, (y0, y1) in enumerate(zip(top[:-1], top[1:])):
        for x0, x1 in zip(left[:-1], left[1:]):
            found = corners(gray[y0:y1, x0:x1], mask[y0:y1, x0:x1], 13-i)
            found += np.array([x0, y0], dtype=np.float32)
            erase(mask, found)
            groups.append(found)
    all_points = np.concatenate(groups)
    return (all_points, (0, len(all_points))) if len(all_points) else (None, ())


def contract():
    rng = np.random.RandomState(31)
    w, h = 252, 160
    image = rng.randint(0, 256, (h, w), dtype=np.uint8)
    image[70:] = 110 + (image[70:] // 10)
    central = np.array([[70, 91, 100, 120]])
    ordinary, _ = ground.pair.features(image, central, [0], ())
    revised, _ = tiled_features(image, central, [0], ())
    assert len(revised) <= 220 and len(revised) == len(np.unique(revised, axis=0))
    assert ((revised[:, 1] >= .45*h).sum() > (ordinary[:, 1] >= .45*h).sum())
    x, y = revised.T
    assert not ((68 <= x) & (x < 103) & (89 <= y) & (y < 123)).any()
    distance = ((revised[:, None] - revised) ** 2).sum(2)
    assert (distance[~np.eye(len(revised), dtype=bool)] >= 25).all()
    np.testing.assert_array_equal(revised, tiled_features(image, central, [0], ())[0])
    print('PASS',len(ordinary),len(revised),(ordinary[:, 1]>=.45*h).sum(),
          (revised[:, 1]>=.45*h).sum(),flush=True)


def diagnostic_measure(*args):
    rejected = Counter()

    def audited(points, seed):
        if len(points) < 28 or (len(points)+4)//5 < 8:
            rejected['insufficient_plane_points'] += 1
        return STOCK_PLANE(points, seed)

    with patch.object(ground, 'ground_plane', audited), patch.object(ground.pair, 'features', tiled_features):
        scores, support, counts, fits = ground.measure(*args)
    counts.update(rejected)
    return scores, support, counts, fits


def generate():
    tri=ground.tri
    with patch.object(tri, 'measure', diagnostic_measure), patch.object(tri, 'OUT', OUT), \
            patch.object(tri, '__file__', __file__):
        tri.generate()


def evaluate():
    with patch.object(ground, 'OUT', OUT):
        ground.evaluate()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
