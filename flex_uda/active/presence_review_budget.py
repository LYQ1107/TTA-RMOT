"""Short causal edits and online allocation between first confirmation and review."""
from collections import Counter, defaultdict

import numpy as np


ROLES = ('FIRST', 'REVIEW')
MODES = (*ROLES, 'HALF', 'ONLINE')
YES, NO = .8, .2


def correction(offer, probability):
    return probability >= YES if not offer['selected'] else probability <= NO


def actions(proposals, mode):
    """Consume the chosen reply only. Log a forecast before revealing that reply."""
    numerator = np.ones(len(ROLES))
    denominator = np.full(len(ROLES), 2.)
    offers = []
    for i, row in enumerate(proposals):
        weights = numerator/denominator
        if mode in ROLES:
            arm = ROLES.index(mode)
        elif mode == 'HALF' or i % 4 == 0:
            arm = (i if mode == 'HALF' else i//4) % 2
        else:
            value = [row['offers'][key]['value'] for key in ROLES]
            arm = int(np.argmax(weights * value))
        role = ROLES[arm]
        x = row['offers'][role]
        probability = row['answers'][role]['yes_probability_fp32']
        edit = correction(x, probability)
        offers.append(dict(frame=row['frame'], role=role, answer=probability,
                           action=x, edit=edit, before=float(weights[arm])))
        numerator[arm] += edit
        denominator[arm] += 1
    return offers


def apply(base, obs, frames, protected_after, choices, horizon):
    """Apply each answer to this identity until the original state changes."""
    result = base.copy()
    used = Counter()
    covered = []
    latest = defaultdict(dict)
    for x in choices:
        if x['edit']:
            a = x['action']
            latest[x['frame']][a['q'], a['track']] = x
    held = {}
    last = None
    for f, ix in frames.items():
        if last is not None and f != last+1:
            held.clear()
        last = f
        held.update(latest.get(f, {}))
        if not held:
            continue
        where = {int(obs[k, 1]): int(k) for k in ix}
        ages = base[:,ix].sum(1)
        for (q,tr), x in list(held.items()):
            state = x['action']['selected']
            if (tr not in where or f-x['frame'] >= horizon
                or f >= protected_after.get((q,tr), np.inf)
                or bool(base[q,where[tr]]) != state
                or (ages[q] == 0) != (x['role'] == 'FIRST')):
                del held[q,tr]
                continue
            col = where[tr]
            result[q,col] = not state
            used[x['role']] += 1
            covered.append((f, q, col, x['role']))
    return result, used, covered
