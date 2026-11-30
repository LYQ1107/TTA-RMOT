"""Plot official paired comparisons, the ranking/count decomposition and prospective teacher calibration."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.a800_face_conditional_transfer import PUBLIC, read


def draw():
    main = read(PUBLIC/'face_parent_gaze_conclusion_20261201.json')['results']
    components = read(PUBLIC/'face_parent_gaze_error_sources_20261201.json')['results']
    feedback = read(PUBLIC/'face_parent_gaze_forecast_20261201.json')['results']
    study = read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    pairs = sorted(main)
    x = np.arange(len(pairs))
    names = ['C1\nDance','C2\nKITTI','C3\nSports','C4\nSports','C5\nKITTI','C6\nDance']
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False})
    fig,axs = plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    accent,blue,grey = '#b14624','#006e77','#626a7b'
    a,b,c=axs
    for key,label,col,sym in [('contrast_same_cost_single','Single-crop KD, equal budget',grey,'o'),
                              ('contrast_same_cost_best','Strongest KD, equal budget',blue,'s'),
                              ('contrast_full_cost_best','Strongest KD, full budget',accent,'^')]:
        a.plot(x,[main[p][key] for p in pairs],marker=sym,color=col,label=label,linewidth=1.2,markersize=5)
    a.set(ylabel='Primary minus comparator (HOTA)',title='A    Accuracy against fixed-step KD')
    a.legend(fontsize=8,frameon=False,loc='best')
    a.axhline(0,color='#777',lw=.75)
    b.bar(x-.18,[sum(components[p]['rank']) for p in pairs],width=.36,label='Ranking',color=blue)
    b.bar(x+.18,[sum(components[p]['count']) for p in pairs],width=.36,label='Count',color=accent)
    b.set(title='B    Equal-budget HOTA difference',ylabel='Contribution to pooled HOTA')
    b.axhline(0,color='#777',lw=.75)
    b.legend(frameon=False)
    for col,key,label,sym in [(grey,'forecast','Before-answer forecast','o'),(accent,'soft_teacher','Teacher probability','s'),(blue,'matched_GT','Observed GT match rate','^')]:
        c.plot(x,[feedback[p+'/active'][key] for p in pairs],marker=sym,lw=1.2,color=col,label=label)
    c.set(title='C    First checks of parent proposals',ylabel='Probability on selected checks',ylim=(-.035,1.03))
    c.legend(fontsize=8,frameon=False)
    for axis in axs:
        axis.set_xticks(x,names)
        axis.grid(axis='y',alpha=.15)
        axis.set_axisbelow(True)
    assert sum(study[p]['cost']['active']['calls'] for p in pairs)==14038
    fig.savefig(PUBLIC/'face_gaze_redesign_20261201.svg')
    plt.close(fig)


if __name__=='__main__':draw()

