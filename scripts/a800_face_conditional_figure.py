"""Paired comparisons on the same 25% teacher budget, one point per transfer."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'docs/a100_six_direction_20261122'


def main():
    data=json.loads((ROOT/'face_conditional_transfer_full_20261201.json').read_text())['results']
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','svg.hashsalt':'face-conditional-25'})
    fig,axes=plt.subplots(1,2,figsize=(10.6,4),sharey=True)
    labels=['C1   KITTI → Dance','C2   Dance → KITTI','C3   KITTI → Sports','C4   Dance → Sports','C5   LaMOT → KITTI','C6   LaMOT → Dance']
    for idx,(ax,title) in enumerate(zip(axes,['Closed loop minus strongest matched KD','Recursive readout minus own-query readout'])):
        ax.axvline(0,color='#6b7280',linestyle='--',linewidth=1)
        ax.set_title(title,fontsize=11,pad=9)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.set_xlabel('HOTA difference (points)')
        ax.set_yticks(np.arange(6),labels)
        for i,(p,r) in enumerate(sorted(data.items())):
            h=r['HOTA']
            ref=max((k for k in h if k.startswith('FIXED4800_')),key=h.get) if idx==0 else 'SELF'
            d=h['VERIFIED']-h[ref]
            limits=(r['verified_minus_95'] or {}).get(ref)
            color='#236c80' if idx==0 else '#964d42'
            if limits:
                ax.plot(limits,[i,i],color=color,lw=1.8)
                ax.scatter(d,i,color=color,s=32,zorder=3)
            else:
                ax.scatter(d,i,facecolors='white',edgecolors=color,marker='s',s=36,zorder=3)
        ax.margins(x=.05)
    axes[0].set_ylim(5.4,-.4)
    keys=[Line2D([0],[0],marker='o',color='#374151',lw=1.4,label='95% paired video bootstrap interval'),
          Line2D([0],[0],marker='s',markerfacecolor='white',color='#374151',lw=0,label='KITTI: 4 videos, point estimate')]
    fig.legend(handles=keys,loc='lower center',bbox_to_anchor=(.53,-.015),frameon=False,ncol=2)
    fig.subplots_adjust(left=.20,right=.98,wspace=.27,bottom=.22,top=.88)
    fig.savefig(ROOT/'face_conditional_transfer_20261201.svg',metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':
    main()
