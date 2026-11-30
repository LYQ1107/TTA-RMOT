"""Plot all directional HOTA changes with their preregistered paired intervals."""
import argparse
import numpy as np
from scripts.a800_face_balanced_gaze import PUBLIC,read


def main(scope):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    data=read(PUBLIC/f'face_balanced_{scope}_summary_20261201.json')['paired']
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.65),sharey=True,layout='constrained')
    names=sorted(data)
    for j,(ax,title) in enumerate(zip(axes,['Active versus uniform within band','Active versus strongest matched KD'])):
        ax.axvline(0,c='#5a6575',lw=.9)
        for i,p in enumerate(names):
            ds=data[p]['all']
            b='SURVEY_MIXED' if j==0 else ds['strongest']
            d=ds['compared']['FOCUS_MIXED minus '+b]
            x=d['delta']
            if 'CI95' in d:
                ax.plot(d['CI95'],[i,i],color='#33739c',lw=1.5)
            ax.scatter([x],[i],c='#196b80' if x>=0 else '#b14939',s=37,zorder=3)
        ax.set_title(title,fontsize=11,fontweight='bold')
        ax.set_xlabel('HOTA difference (points)')
        ax.set_yticks(np.arange(len(names)),names)
        ax.grid(axis='y',alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('Matched 25% teacher budget  ·  '+('148 streams' if scope=='full' else '12 pilot streams'),fontsize=12)
    fig.savefig(PUBLIC/f'face_balanced_{scope}_20261201.svg')
    plt.close(fig)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('scope',choices=['pilot','full'])
    main(a.parse_args().scope)

