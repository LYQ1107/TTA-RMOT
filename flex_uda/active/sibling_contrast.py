"""Matched differences across real referring expressions at the same observation."""
from collections import defaultdict
import re

import numpy as np
from scipy.special import expit

from flex_uda.active.foveal_foil import foil

ARMS = ('FIXED', 'SHAM', 'ONLINE')
FAMILIES = ('appearance', 'side', 'motion')


def signature(text):
    """Return template and changed predicate, preserving every other word."""
    alternative = foil(text)
    if alternative is None:
        return None
    family, other, _ = alternative
    src, dst = (re.findall(r'[a-z0-9]+', x.lower()) for x in (text, other))
    left = 0
    while left < min(len(src), len(dst)) and src[left] == dst[left]:
        left += 1
    right = 0
    while right < min(len(src), len(dst)) - left and src[-1-right] == dst[-1-right]:
        right += 1
    value = tuple(src[left:len(src)-right])
    if not value or src == dst:
        return None
    return (family, tuple(src[:left]), tuple(src[len(src)-right:])), value


def rivals(texts):
    by = defaultdict(lambda: defaultdict(list))
    for q, text in enumerate(texts):
        found = signature(text)
        if found is not None:
            skeleton, value = found
            by[skeleton][value].append(q)
    identities, alternatives, groups = [], [], []
    for (family, _, _), values in by.items():
        if len(values) < 2:
            continue
        group = FAMILIES.index(family if family in ('side','motion') else 'appearance')
        for value, queries in values.items():
            other = [indices for name,indices in values.items() if name != value]
            for q in queries:
                identities.append(q)
                alternatives.append(other)
                groups.append(group)
    return np.asarray(identities,int), alternatives, np.asarray(groups,int)


def residual(raw, alternatives):
    centered = raw - np.median(raw, axis=1, keepdims=True)
    return np.clip(np.stack([
        np.median([np.median(centered[ix],axis=0) for ix in candidates],axis=0)
        for candidates in alternatives
    ]), -2, 2)


def run(obs, native, parent, texts, journal, frames):
    """At each frame use past calibration and preserve real paid decisions."""
    q, alternatives, families = rivals(texts)
    masks = {m:parent.copy() for m in ARMS}
    rank = expit(native)
    if not len(q):
        return masks,rank,[], families
    local_id = {int(e):i for i,e in enumerate(q)}
    support, denominator = np.full(3,.5),np.ones(3)
    paid = set()
    audit = []
    for f, cols in frames.items():
        tracks = obs[cols,1]
        where = np.ix_(q,cols)
        source = native[:,cols]
        cancellation = residual(source, alternatives)
        default = parent[where]
        b = (2.*default-1) * np.maximum(np.abs(source[q]),1e-6)
        start = expit(b)
        corrected = expit(b-cancellation)
        # Permute within this same frame. The multiset of sibling differences is identical.
        permutation = np.argsort(tracks, kind='stable')
        offset = np.empty_like(permutation)
        offset[permutation] = np.roll(permutation,1)
        sham = expit(b-cancellation[:,offset])
        weight = np.clip(support/denominator,0.,1.)
        present = journal.get(f, ())
        paid.update((qi,track) for qi,track,_ in present)
        unasked = np.array([[(qi,track) not in paid for track in tracks] for qi in q],bool)
        for name, candidate, w in zip(ARMS,(corrected,sham,corrected),(.5,.5,weight[families,None]),strict=True):
            prob = start + w*(candidate-start)
            chosen = np.where(unasked,prob>.5,default)
            masks[name][where] = chosen
            if name=='ONLINE':
                rank[where] = np.where(unasked,prob,rank[where])
        columns = {int(track):i for i,track in enumerate(tracks)}
        for qi,track,y in present:
            if qi not in local_id:
                continue
            row, j = local_id[qi], columns[track]
            g = families[row]
            # Neither forecast uses the parent's same-frame (already teacher-aware) decision.
            p0 = float(expit(source[qi,j]))
            p1 = float(expit(source[qi,j]-cancellation[row,j]))
            audit.append(dict(frame=f,query=qi,column=int(cols[j]),family=int(g),target=y,
                              source=p0,corrected=p1,online=float(p0+weight[g]*(p1-p0)),weight=float(weight[g])))
            difference = p1-p0
            support[g] += difference*(y-p0)
            denominator[g] += difference*difference
    return masks,rank,audit,families
