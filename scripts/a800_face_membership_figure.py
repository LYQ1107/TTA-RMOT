"""Plot the isolated gaze change and the simultaneous change in purchased positive evidence."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D=Path('docs/a100_six_direction_20261122')
def draw():
    data=json.loads((D/'face_membership_value_20261201.json').read_text())['results']
    counts=json.loads((D/'face_membership_coverage_20261201.json').read_text())['total']
    keys=sorted(data);positions=np.arange(len(keys))
    fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.5),layout='constrained')
    for shift,k,caption,color in [(-.18,'VALUE/VISUAL','Change gaze only','#b55534'),(.18,'ORIGINAL/RSI','Change readout only','#34638d')]:
        values=[data[p]['metrics'][k]['HOTA']-data[p]['metrics']['ORIGINAL/VISUAL']['HOTA'] for p in keys]
        a.bar(positions+shift,values,.32,color=color,label=caption)
    a.axhline(0,color='black',lw=.7);a.legend(frameon=False,fontsize=8);a.set_ylabel('HOTA difference from original');a.set_title('Same clock and budget',loc='left',fontsize=12)
    for p in keys:
        old,new=(100*counts[p][k]['GT_positive']/counts[p][k]['calls'] for k in ('ORIGINAL','VALUE'))
        ix=keys.index(p);b.plot([ix,ix],[old,new],color='#9d9d9d',lw=1.5)
        b.scatter(ix,old,marker='o',color='#34638d',s=30,label='Original gaze' if ix==0 else None)
        b.scatter(ix,new,marker='s',color='#b55534',s=24,label='New gaze' if ix==0 else None)
    b.set_ylabel('GT-positive among paid questions (%)');b.set_ylim(0,100);b.legend(frameon=False,fontsize=8)
    b.set_title('Identity of queried candidates',loc='left',fontsize=12)
    for ax in (a,b):
        ax.set_xticks(positions,keys);ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(D/'face_membership_attribution_20261201.png',dpi=175);plt.close(fig)


if __name__=='__main__':draw()

