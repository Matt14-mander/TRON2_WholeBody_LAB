"""Compare equal-duration pair probes. Arguments are A, B, C run folders."""
import csv
from pathlib import Path
import sys
import numpy as np


def compare(folders):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = ["idle", "straight", "left", "right"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), layout="constrained")
    rows = []
    for j, (label, folder) in enumerate(zip(["A ball", "B spring", "C filtered"], folders)):
        with (folder/"summary.csv").open() as fp:
            metrics = {r["case"]:r for r in csv.DictReader(fp)}
        for i, case in enumerate(cases):
            m = metrics[case]
            z = np.loadtxt(folder/f"{case}_steps.csv", delimiter=",", skiprows=1)
            f = np.loadtxt(folder/f"{case}_force.csv", delimiter=",", skiprows=1)
            assert np.isfinite(z).all() and np.isfinite(f).all()
            z = z[z[:,0]>=3-1e-6]
            f = f[f[:,0]>3+1e-6]
            leader, follower = z[:,10:12], z[:,17:19]
            yaw = np.rad2deg(np.unwrap(z[:,[12,19]], axis=0))
            turn = yaw[(z[:,0]>=7-1e-6)&(z[:,0]<=11+1e-6)]
            tail = z[z[:,0]>=37-1e-6]
            def rms(x):
                return np.sqrt(np.mean(np.square(x))) if len(x) else np.nan
            row = dict(group=label, case=case, seconds=z[-1,0],
                       path95_m=float(m["path_p95_m"]), F95_N=float(m["force_p95_N"]),
                       peak_N=float(m["peak_N"]), gap_cm=100*f[:,7:9].max(),
                       arm_speed95_rad_s=np.percentile(f[:,9],95),
                       turnL_deg=turn[-1,0]-turn[0,0] if len(turn) else np.nan,
                       turnF_deg=turn[-1,1]-turn[0,1] if len(turn) else np.nan,
                       tail_speed_rms=rms(np.linalg.norm(tail[:,20:22],axis=1)),
                       tail_wz_rms=rms(tail[:,22]),
                       displacement_m=np.linalg.norm(follower[-1]-follower[0]),
                       max_excursion_m=np.linalg.norm(follower-follower[0],axis=1).max(),
                       yaw_deg=yaw[-1,1]-yaw[0,1])
            rows.append({k:round(v,4) if not isinstance(v,str) else v for k,v in row.items()})
            ax = axes[j,i]
            for path,color,name in [(leader,"#126b87","Leader"),(follower,"#d45529","Follower")]:
                ax.plot(*path.T,color=color,label=name)
                ax.scatter(*path[-1],color=color,s=17)
            for n in range(0,len(z),250):
                ax.plot(*np.vstack([leader[n],follower[n]]).T,color="gray",lw=.7,alpha=.45)
            ax.set_title(f"{case.title()}   {row['peak_N']:.1f} N peak   {row['gap_cm']:.1f} cm gap",fontsize=10)
            if i==0:
                ax.set_ylabel(label+"  /  Y (m)")
                ax.legend()
            if j==2:
                ax.set_xlabel("X (m)")
            ax.axis("equal")
            ax.grid(alpha=.2)
    out = folders[-1]
    with (out/"comparison.csv").open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig.savefig(out/"comparison.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("Expected folders: ball spring filtered")
    compare(list(map(Path,sys.argv[1:])))
