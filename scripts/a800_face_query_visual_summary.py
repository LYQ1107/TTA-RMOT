"""Display acquisition, visual sensing, and transport in their proper units."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'docs/a100_six_direction_20261122'


def data(name):
    return json.loads((ROOT/('face_'+name+'_20261201.json')).read_text())


def main(full=False):
    alloc = data('query_allocation_full' if full else 'query_allocation_panel')['directions']
    transport = data('peer_memory_panel')['directions']
    sensor = data('foveal_bandwidth')['metrics']
    directions = sorted(alloc)
    fig,axes = plt.subplots(1,3,figsize=(13.2,4.4),sharey=True)
    colors = ('#137e72','#a7502e')
    pos = np.arange(len(directions))
    def draw(ax,a,b,labels,title,xlabel):
        ax.axvline(0,color='#6b7280',ls=':',lw=1)
        for y,d in enumerate(directions):
            ax.plot([a[y],b[y]],[y-.13,y+.13],color='#cbd5e1',lw=1,zorder=1)
        ax.scatter(a,pos-.13,label=labels[0],s=32,c=colors[0],zorder=3)
        ax.scatter(b,pos+.13,label=labels[1],s=32,c=colors[1],marker='s',zorder=3)
        ax.set_title(title,fontsize=11,loc='left',fontweight='bold',pad=10)
        ax.set_xlabel(xlabel)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.22),frameon=False,fontsize=8)
        ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right','left']].set_visible(False)
    def diff(source,a,b,field):
        return [source[d]['metrics'][a][field]-source[d]['metrics'][b][field] for d in directions]
    draw(axes[0],diff(alloc,'LEARN','FIXED','HOTA'),diff(alloc,'FIXED','NO_AUDIT','HOTA'),
         ['Online weights minus fixed','Reserve check minus keep original slot'],
         'A   Randomized gaze allocation','HOTA difference · 148 units' if full else 'HOTA difference · 16 units')
    draw(axes[1],[sensor[d]['LOW']['brier']-sensor[d]['RAW']['brier'] for d in directions],
         [sensor[d]['RAW']['brier']-sensor[d]['CONTRAST']['brier'] for d in directions],
         ['Intact instead of degraded fovea','Amplify detail instead of intact answer'],
         'B   Same-frame visual evidence','Brier loss reduction · 701 pairs')
    draw(axes[2],diff(transport,'LEARN','BASE','HOTA'),diff(transport,'LEARN','HALF','HOTA'),
         ['Online transfer minus parent','Online transfer minus fixed half weight'],
         'C   Transfer to other people','HOTA difference · 40 units')
    axes[0].set_yticks(pos,['C1   KITTI → Dance','C2   Dance → KITTI','C3   KITTI → Sports','C4   Dance → Sports','C5   LaMOT → KITTI','C6   LaMOT → Dance'])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.13,right=.985,top=.88,bottom=.29,wspace=.22)
    fig.savefig(ROOT/('face_query_visual_full_20261201.png' if full else 'face_query_visual_summary_20261201.png'),dpi=170)
    plt.close(fig)


if __name__=='__main__':
    import sys
    main('--full' in sys.argv)
