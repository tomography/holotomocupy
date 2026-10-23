#!/usr/bin/env python3
"""Y350c bin-0 convergence for the psf12 arms, across the 1536 resume.

    # on Polaris, in experimental/Y350c:
    for f in slurm-*.out; do jid=${f#slurm-}; jid=${jid%%.*}; \
      grep -hE "path_out|detector pixel size|iter=[0-9]+:" "$f" \
      | sed "s/\\x1b\\[[0-9;]*m//g" | sed "s|^|$jid |"; done \
      | grep -v "rank=[1-9]" > y350c_conv.txt
    # then, anywhere:
    python plot_conv_bin0.py y350c_conv.txt -o figures/conv_bin0_psf12.png

The PBS logs are the record, not conv_bin{N}.csv: Rec.error_debug rewrites the
CSV from the running process's own table, so a resume erases the history.
"""
import argparse
import collections
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RE_PATH = re.compile(r'path_out\s*:\s*(\S+)')
RE_BIN = re.compile(r'detector pixel size.*\(bin=(\d+)\)')
RE_CONV = re.compile(r'iter=(\d+):\s+[\d.]+sec\s+\(-min=[^)]*\)\s+err=([\d.eE+-]+)')

ARMS = [('Y350c_rec6_psf12', 'psf12 full (3000 angles)', 'tab:blue'),
        ('Y350c_rec6_psf12_p0', 'psf12 p0 (even angles)', 'tab:orange'),
        ('Y350c_rec6_psf12_p1', 'psf12 p1 (odd angles)', 'tab:green')]

ap = argparse.ArgumentParser()
ap.add_argument('logfile')
ap.add_argument('-o', '--out', default='figures/conv_bin0_psf12.png')
args = ap.parse_args()

keep = {a for a, _, _ in ARMS}
best = {}
job = path = bin_ = None
for line in open(args.logfile):
    j = line.split()[0]
    if j != job:
        job, path, bin_ = j, None, None
    if m := RE_PATH.search(line):
        path = m.group(1).rsplit('/', 1)[-1]
    elif m := RE_BIN.search(line):
        bin_ = int(m.group(1))
    elif (m := RE_CONV.search(line)) and bin_ == 0 and path in keep:
        it = int(m.group(1))
        # A later job supersedes an earlier one at the same iteration.
        best[(path, it)] = max(best.get((path, it), (0, 0.0)),
                               (int(job), float(m.group(2))))

series = collections.defaultdict(list)
for (arm, it), (j, err) in best.items():
    series[arm].append((it, err, j))

fig, ax = plt.subplots(figsize=(8, 5))
for arm, label, c in ARMS:
    pts = sorted(series.get(arm, []))
    if not pts:
        continue
    jobs = sorted({j for _, _, j in pts})
    # p0 and p1 agree to ~1e-8 before the resume, so draw the first arm fat and
    # the next one thin on top instead of letting one hide the other.
    lw = 3.5 if arm.endswith('_p0') else 1.5
    al = 0.45 if arm.endswith('_p0') else 1.0
    old = [(i, e) for i, e, j in pts if j == jobs[0]]
    new = [(i, e) for i, e, j in pts if j != jobs[0]]
    ax.plot(*zip(*old), 'o-', color=c, ms=4, lw=lw, alpha=al,
            label=f'{label}  [{jobs[0]}]')
    if new:
        ax.plot(*zip(*(old[-1:] + new)), 's--', color=c, ms=4, mfc='white',
                lw=lw, alpha=al, label=f'{label}  cont [{jobs[-1]}]')

# iter 1280 is the bin-1 -> bin-0 level change (err ~2.2e-3); leaving it in the
# y-range flattens everything after it, so scale on 1312 onwards.
tail = [e for pts in series.values() for i, e, _ in pts if i >= 1312]
lo, hi = min(tail), max(tail)
pad = 0.08 * (hi - lo)
ax.set_ylim(lo - pad, hi + 2.5 * pad)
ax.set_xlim(1295, None)
ax.annotate('iter 1280 = bin1->bin0 level change, err 2.19e-3 (off scale)',
            xy=(0.02, 0.97), xycoords='axes fraction', fontsize=8,
            color='0.35', va='top')
ax.axvline(1536, color='0.6', lw=1, ls=':')
ax.annotate('resume at 1536\ndataset regenerated 10-17:\nerr matches to 0.02%',
            xy=(1536, 0.72), xycoords=('data', 'axes fraction'), ha='center',
            va='top', fontsize=8, color='0.35')
ax.set_xlabel('iteration')
ax.set_ylabel('err  (intensity misfit)')
ax.set_title('Y350c HT 015nm — bin 0 convergence, psf12 arms')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
for arm, label, _ in ARMS:
    pts = sorted(series.get(arm, []))
    if pts:
        print(f'{label:28s} {pts[0][0]:5d} err={pts[0][1]:.5e}  ->  '
              f'{pts[-1][0]:5d} err={pts[-1][1]:.5e}  ({len(pts)} pts)')
