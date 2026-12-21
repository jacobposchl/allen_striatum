"""Check the scale of the archived time course and render only from verified tables."""
import numpy as np
from PIL import Image

from .behavior import figure, save
from .eligibility import get_inputs, read


def old_limits(plt, t, blocks):
    """Reproduce the original shared axis updates, without writing another copy."""
    fig, axes = plt.subplots(11, 4, figsize=(12,13),layout='constrained',sharex=True,sharey='col')
    columns = ['median_ms','miss_pct','post_hz','win_pct']
    for i,(session, g) in enumerate(t.groupby('session')):
        b = blocks[blocks.session==session]
        for j,key in enumerate(columns):
            ax = axes[i,j]
            for x in g.loc[g.run.diff().eq(1),'minutes']:
                ax.axvline(x,lw=.5)
            ax.plot(b.minute,b[key],'.-')
            ax.set_ylim(bottom=0)
            ax.set_xlim(0,t.span.max()+.1)
    fig.canvas.draw()
    ranges = []
    for j,key in enumerate(columns):
        lo,hi = axes[0,j].get_ylim()
        values = blocks[key].dropna()
        ranges.append(dict(field=key,old_lower=lo,old_upper=hi,max_data=values.max(),
                           clipped=(~values.between(lo,hi)).sum(),total=len(values),new_clipped=0))
    plt.close(fig)
    return ranges


def paired(plt, paths, root):
    import matplotlib.lines as lines

    common = read(paths['corroborate'],'common_mice')
    extra = read(paths['corroborate'],'wider_mouse')
    colors = dict(zip(sorted(common.mouse.unique()),['#684893','#397a5a','#b55d32','#427baa']))
    fig, axes = plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    panels = [('context','Regional contrast','Original','Same schedule'),
              ('context','Regional baseline','−200 to 0 ms','−25 to 0 ms'),
              ('local_cue','ACB response contrast','Original','Same schedule')]
    for j,(task,title,a,b) in enumerate(panels):
        ax = axes[j]
        frame = common[(common.test=='adjusted') & (common.task==task)]
        assert len(frame)==(3 if task=='local_cue' else 4)
        for r in frame.itertuples():
            values = [r.archived,r.now]
            if j==1:
                edge = extra[(extra.mouse==r.mouse) & (extra.endpoint=='after_edge')]
                assert len(edge)==1
                values = [r.now,edge.hz.iloc[0]]
            ax.plot([0,1],values,lw=.9,color='#9aaab6')
            ax.scatter([0,1],values,color=colors[r.mouse],s=39,lw=0,zorder=3)
        ax.set_xlim(-.28,1.28)
        ax.set_ylim(-5,3) if j<2 else ax.set_ylim(-.2,3)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_xticks([0,1],[a,b])
        ax.set_ylabel('ACB − CP, fast − slow (Hz)' if j<2 else 'Response − miss (Hz)')
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.6)
        ax.axhline(0,color='#46596a',lw=.8)
    handles = [lines.Line2D([],[],marker='o',ls='',color=c,label=m) for m,c in colors.items()]
    fig.legend(handles=handles,loc='outside upper center',frameon=False,ncol=4)
    fig.canvas.draw()
    for ax in axes:
        for dots in ax.collections:
            assert all(ax.bbox.contains(*v) for v in ax.transData.transform(dots.get_offsets()))
        boxes = [l.get_window_extent() for l in ax.get_xticklabels()]
        assert not boxes[0].overlaps(boxes[1])
    with (root/'paired_mice.png').open('xb') as f:
        fig.savefig(f,format='png',dpi=175)
    plt.close(fig)


def verify(args, root, guard):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    paths = get_inputs(args.jobs)
    assert set(paths)=={'behavior','corroborate'}
    t = read(paths['behavior'])
    blocks = read(paths['behavior'],'five_min')
    assert len(blocks)==156 and blocks.n.sum()==len(t)==5196
    assert blocks.median_ms.isna().sum()==blocks.win_pct.isna().sum()==2
    ranges = old_limits(plt,t,blocks)
    guard(root,args.reserve)
    figure(root,t,blocks,output='time_course_checked.png')
    paired(plt,paths,root)
    save(root,'range_check',ranges)
    print('Font',font_manager.findfont(plt.rcParams['font.family'][0]),flush=True)
    for path in root.glob('*.png'):
        with Image.open(path) as im:
            im.load()
            assert np.asarray(im).std()>1
            print(path.name,im.size,flush=True)
