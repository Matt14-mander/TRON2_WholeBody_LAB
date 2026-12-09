"""Summarize saved pair logs, including path error after the follower reaches the leader start."""
import csv
from pathlib import Path
import sys
import numpy as np


def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    cases = [c for c in ('idle','straight','left','right') if (out/f'{c}_steps.csv').exists()]
    if not cases:
        return
    fig, axes = plt.subplots(2,len(cases),figsize=(5*len(cases),7),squeeze=False,layout='constrained')
    for j, case in enumerate(cases):
        z = np.loadtxt(out/f'{case}_steps.csv',delimiter=',',skiprows=1,ndmin=2)
        f = np.loadtxt(out/f'{case}_force.csv',delimiter=',',skiprows=1,ndmin=2)
        z = z[z[:,0]>=3-1e-7]
        f = f[f[:,0]>3+1e-7]
        if not len(f) or not len(z):
            continue
        leader, follower = z[:,10:12],z[:,17:19]
        yaw = np.rad2deg(np.unwrap(z[:,[12,19]],axis=0))
        # World X is the initial forward direction. Only score overlapping travel.
        start = np.flatnonzero(follower[:,0]>=leader[0,0])
        errors = []
        if start.size:
            for i in range(start[0],len(z),5):
                errors.append(np.min(np.linalg.norm(leader[:i+1]-follower[i],axis=1)))
        peak = f[np.argmax(f[:,6])]
        row = dict(case=case,end_s=z[-1,0],leader_dx=leader[-1,0]-leader[0,0],
                   follower_dx=follower[-1,0]-follower[0,0],leader_dy=leader[-1,1]-leader[0,1],
                   follower_dy=follower[-1,1]-follower[0,1],
                   leader_deg=yaw[-1,0]-yaw[0,0],follower_deg=yaw[-1,1]-yaw[0,1],
                   overlap_s=(len(errors)*.1),path_p95_m=np.percentile(errors,95) if errors else np.nan,
                   spacing_min=z[:,-1].min(),spacing_max=z[:,-1].max(),
                   grip_gap_max_m=f[:,7:9].max(),horizontal_p95_N=np.percentile(f[:,5],95),
                   force_p95_N=np.percentile(f[:,6],95),peak_N=peak[6],peak_s=peak[0],
                   above200_pct=100*np.mean(f[:,6]>200),above8x_pct=100*np.mean(abs(z[:,4])>8))
        rows.append({k:round(float(v),4) if k!='case' else v for k,v in row.items()})
        ax = axes[0,j]
        for a,color,label in ((leader,'#126b87','Leader'),(follower,'#d45529','Follower')):
            ax.plot(*a.T,color=color,label=label)
            ax.scatter(*a[-1],color=color,s=24)
        for i in range(0,len(z),200):
            ax.plot(*np.vstack([leader[i],follower[i]]).T,color='gray',lw=.7,alpha=.45)
        ax.set(title=case.title(),xlabel='World X (m)',ylabel='World Y (m)')
        ax.axis('equal')
        ax.legend()
        ax = axes[1,j]
        ax.plot(f[:,0],f[:,6],color='#126b87',lw=.45)
        ax.axhline(8,color='#d45529',ls='--',label='8 N reference')
        ax.set(xlabel='Time (s)',ylabel='Grip force norm (N)',ylim=(0,None))
        ax.legend()
        for ax in axes[:,j]:
            ax.grid(alpha=.2)
    if rows:
        with (out/'summary.csv').open('w',newline='') as fp:
            w = csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        fig.savefig(out/'paths.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    for folder in sys.argv[1:]:
        summarize(Path(folder))
