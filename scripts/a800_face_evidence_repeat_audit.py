"""Measure conditional agreement and correction of two real paid answers."""
from collections import Counter, defaultdict
from pathlib import Path

from scripts import a800_face_evidence_survival as run
from scripts.a800_face_proxy_risk import truth


def main():
    live,bank = run.live,run.bank
    source = run.OUT / 'before_GT.json'
    sealed = bank.read(source)
    official = bank.read(run.OUT/'official.json')
    assert not sealed['gt'] and official['seal']==live.sha(source)
    journal, clock = run.pins()
    assert clock==sealed['clock']
    totals = defaultdict(lambda:defaultdict(Counter))
    units = {}
    for p,h in sealed['units'].items():
        root = Path(p)
        assert live.sha(root/'sealed.json')==h
        r = bank.read(root/'sealed.json')
        evidence = root/'forecasts.json'
        assert live.sha(evidence)==r['forecasts_sha']
        rows = bank.read(evidence)
        if not rows:
            continue
        d,v = root.parts[-2:]
        _,target = bank.PAIRS[d]
        md = live.subset_metadata(target,v)
        label = truth(md,target,v)
        ids = [q['expression_id'] for q in md['episodes']]
        obs = md['videos'][v]['observations']
        j = journal[d,v]
        actions = Path(j['journal'])
        assert live.sha(actions)==r['journal_sha']
        queries = {(a['frame_id'],a['query_id'],a['track_id']):a['view'] for a in bank.read(actions)}
        results = defaultdict(Counter)
        for a in rows:
            q,earlier,now = a['query'],a['previous'],a['column']
            frame0,track0 = obs[earlier]
            frame,track = obs[now]
            assert frame0<frame and track0==track==a['track']
            key = 'same_view' if queries[frame0,ids[q],track]==queries[frame,ids[q],track] else 'changed_view'
            stable = bool(label[q,earlier]==label[q,now])
            prior = a['previous_teacher']>.5
            later = a['answer']>.5
            previous_correct = bool(prior==label[q,now])
            current_correct = bool(later==label[q,now])
            bucket = ['all']
            if a['eligible']:
                bucket.append('eligible')
            if a['eligible'] and stable:
                bucket.extend(['eligible_stable','eligible_stable_'+key])
            for name in bucket:
                results[name].update(n=1,stable=int(stable),same_answer=int(prior==later),
                    both_correct=int(previous_correct and current_correct),both_wrong=int(not previous_correct and not current_correct),
                    recovered=int(not previous_correct and current_correct),lost=int(previous_correct and not current_correct))
        for name, row in results.items():
            assert row['n']==sum(row[k] for k in ('both_correct','both_wrong','recovered','lost'))
            totals[d][name].update(row)
        units[f'{d}/{v}'] = results
    assert sum(t['all']['n'] for t in totals.values())==459
    out = defaultdict(Counter)
    for d in totals.values():
        for k,v in d.items():
            out[k].update(v)
    bank.atomic_json(bank.PUBLIC/'face_evidence_repeat_audit_20261202.json',
        dict(prediction_seal=live.sha(source),directions=totals,pooled=out,units=units))
    print(dict(out),flush=True)


if __name__ == '__main__':
    main()
