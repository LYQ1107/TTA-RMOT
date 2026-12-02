"""Attribute the sealed foveal surround panel by cue and audit the pixel samples."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_foveal_surround import ARMS, CLOCK, NAME, OUT, PAIRS, PUBLIC, bank, live
from scripts.a800_face_proxy_risk import truth


@lru_cache(None)
def target(direction, video):
    t = PAIRS[direction][1]
    md = live.subset_metadata(t, video)
    return truth(md, t, video), {tuple(p): i for i, p in enumerate(md['videos'][video]['observations'])}


def cues(text):
    sem = parse_v4_query_semantics([text])[0]
    return [k for k, valid in (
        ('all', True), ('vehicle', sem['ent'] > 0), ('pedestrian', sem['ent'] < 0),
        ('side', sem['side'] != 0 or sem['hdir'] != 0), ('motion', sem['mot'] != 0),
        ('appearance', sem['all_cols'] or sem['bri']),
        ('sports_role', re.search(r'\b(goalkeeper|libero|referee|keeper|setter|spiker|defender|captain)\b', text.lower())),
    ) if valid]


def reuse_counts():
    guard = bank.generation_guard()
    source = CLOCK / 'before_GT.json'
    counts = defaultdict(Counter)
    for name, expected in bank.read(source)['units'].items():
        path = Path(name)
        assert live.sha(path) == expected
        unit = bank.read(path)
        journal = Path(unit['journal'])
        assert live.sha(journal) == unit['journal_sha']
        answers = bank.read(journal)
        keys = Counter((r['frame_id'], r['track_id']) for r in answers)
        repeats = [n for n in keys.values() if n > 1]
        counts[unit['direction']].update(calls=len(answers), unique_frame_track=len(keys),
            reused_same_frame=sum(n-1 for n in repeats), reuse_groups=len(repeats),
            address_groups_with_reuse=sum(repeats))
    assert not guard
    return dict(directions=counts, GT_open_attempts=0, clock_sha=live.sha(source))


def main():
    seal = OUT / 'before_GT.json'
    s = bank.read(seal)
    assert not s['GT_open_attempts'] and live.sha(OUT / 'plan.json') == s['plan']
    groups, pixels = defaultdict(Counter), Counter()
    for k, digest in s['files'].items():
        path = Path(k)
        assert live.sha(path) == digest
        for row in bank.read(path)['rows']:
            d, v, f, q = (row[k] for k in ('direction', 'video', 'frame', 'q'))
            labels, positions = target(d, v)
            y = labels[q, [positions[f, tr] for tr in row['tracks']]].astype(int)
            mixed = int(y[0] != y[1])
            for m in row['render']:
                n = m['pixels']
                pixels.update(n=1, masked=int(n > 0), pixels=n)
                assert max(m['frames']) <= f
                assert len(set(m['foveal_sha'])) == (3 if n else 1)
            for tag in cues(row['text']):
                stats = groups[d + '/' + tag]
                stats.update(pairs=1, positive=int(y.sum()), mixed=mixed)
                for arm in ARMS:
                    x = np.array([a['yes_probability_fp32'] for a in row['measurements'][arm]])
                    score = .5 if x[0] == x[1] else int(y[x.argmax()])
                    stats[arm + '_rank'] += score * mixed
                    stats[arm + '_false_positive'] += int(((1-y)*(x > .5)).sum())
                    stats[arm + '_positive'] += int((y*(x > .5)).sum())
    reuse = bank.read(OUT / 'same_frame_visual_reuse.json')
    bank.atomic_json(PUBLIC / (NAME + '_slices.json'), dict(pixels=pixels, groups=dict(sorted(groups.items())),
                    reuse=reuse, raw_seal=live.sha(seal)))


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-only', action='store_true')
    if parser.parse_args().reuse_only:
        bank.atomic_json(OUT / 'same_frame_visual_reuse.json', reuse_counts())
    else:
        main()
