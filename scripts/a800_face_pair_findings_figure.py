"""Visualize separately the observer's physical invariance, its token-matched cost and downstream HOTA."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path('docs/a100_six_direction_20261122')


def dataset(name):
    return json.loads((OUT/f'face_{name}_20261201.json').read_text())


def main():
    code=dataset('pair_codebook');compact=dataset('pair_compact');active=dataset('four_state_active')
    pairs=[f'C{i}' for i in range(1,7)]
    labels=['C1  KITTI → Dance','C2  Dance → KITTI','C3  KITTI → Sports','C4  Dance → Sports','C5  LaMOT → KITTI','C6  LaMOT → Dance']
    original_code=np.array([r[2] for r in code['factors']]);original_pos=np.array([r[4] for r in code['factors']])
    small={r[0]:r for r in compact['rows'] if r[1]=='SMALL_TWO'}
    h=[active['results']['core/'+p]['policies']['FEEDBACK']['metrics']['RSI']['HOTA'] for p in pairs]
    kd=[max(active['results']['core/'+p]['input_matched'].values()) for p in pairs]
    y=np.arange(len(pairs));fig,axes=plt.subplots(1,3,figsize=(12.6,4.0),layout='constrained',gridspec_kw={'width_ratios':[1.15,1,1.1]})
    ax=axes[0]
    ax.hlines(y,100*original_pos,100*original_code,color='#a6a6a6',lw=1.4)
    ax.scatter(100*original_pos,y,color='#ad5027',label='Swap positions',zorder=2)
    ax.scatter(100*original_code,y,color='#126e79',marker='s',label='Change letters',zorder=2)
    ax.set_xlabel('Same physical decision (%)');ax.set_xlim(35,100)
    ax.legend(loc='lower left',bbox_to_anchor=(0,-.36),frameon=False,ncol=2,fontsize=8)
    ax.set_title('Observer invariance',loc='left',fontsize=11)
    ax=axes[1];delta=np.array([small[p][9] for p in pairs])*100
    for i,p in enumerate(pairs):
        ci=small[p][10]
        if ci:ax.hlines(i,ci[0]*100,ci[1]*100,color='#555',lw=1.4)
    ax.scatter(delta,y,color='#ad5027',zorder=2)
    ax.axvline(0,color='#777',linestyle='--',lw=.8);ax.set_xlabel('Δ list F1 (percentage points)')
    ax.set_title('Two panels vs two crops\n200 visual tokens each',loc='left',fontsize=11)
    ax=axes[2];delta=np.array(h)-kd
    ax.barh(y,delta,color=['#126e79' if x>0 else '#ad5027' for x in delta],height=.48)
    ax.axvline(0,color='#777',lw=.8);ax.set_xlabel('Δ official HOTA (points)')
    ax.set_title('Online feedback vs offline KD\nOne core video per direction',loc='left',fontsize=11)
    for i,ax in enumerate(axes):
        ax.set_yticks(y,labels if i==0 else ['']*len(y));ax.invert_yaxis()
        ax.grid(axis='x',color='#ddd',alpha=.65,lw=.55);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.savefig(OUT/'face_pair_findings_20261201.png',dpi=165,facecolor='white');plt.close(fig)


if __name__=='__main__':main()

