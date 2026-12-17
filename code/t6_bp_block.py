"""Bai–Perron supF(1|0) 부트스트랩 p 민감도: 블록 길이 L=1(기존 wild), 6, 12개월.
 (a) 블록 wild: 같은 블록 안에서 Rademacher 부호를 공유  (b) 이동블록: 귀무(분기 0) 잔차를 블록 단위로 재표집
 출력: ../results/G6_bp_block.csv"""
import numpy as np, pandas as pd, os, re, sys
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); D = os.path.join(H, '..', 'data')
src = open(os.path.join(H, 't1_trackA.py'), encoding='utf-8').read()
i0, i1 = src.index('def ssr_mat'), src.index('def bp_boot'); exec(src[i0:i1])
d = pd.read_csv(os.path.join(D, 'data_merged.csv'), index_col=0, parse_dates=True)
m = pd.DataFrame(index=d.index); m['g'] = 100*np.log(d.GOLD).diff(); m['dr'] = d.REAL.diff(); m['usd'] = 100*np.log(d.USD).diff(); m['dvix'] = d.VIX.diff(); m = m.dropna()
X3 = ['dr', 'usd', 'dvix']; B = int(sys.argv[1]) if len(sys.argv) > 1 else 999
rows = []
for tag, s in [('2017.01-2026.09 (N=117)', m.loc['2017-01':'2026-09']), ('2009.02-2026.09 (N=212)', m)]:
    y = s.g.values; X = sm.add_constant(s[X3]).values; T = len(y)
    r, supF, *_ = bp_stats(y, X, 1, 0.15); F0 = supF[1]
    bb, *_ = np.linalg.lstsq(X, y, rcond=None); fit = X@bb; res = y-fit
    lb = acorr_ljungbox(res, lags=[6, 12], return_df=True).lb_pvalue.values
    ac1 = np.corrcoef(res[1:], res[:-1])[0, 1]
    for L in [1, 3, 6, 12]:
        for kind in ['block wild', 'moving block']:
            if kind == 'moving block' and L == 1: kind = 'iid resample'
            rng = np.random.default_rng(100+L); cnt = 0
            for b in range(B):
                if kind == 'block wild':
                    w = np.repeat(rng.choice([-1., 1.], T//L+1), L)[:T]; yb = fit+res*w
                else:
                    st = rng.integers(0, T-L+1, T//L+1); ii = (st[:, None]+np.arange(L)).ravel()[:T]; yb = fit+res[ii]
                _, sb, *_ = bp_stats(yb, X, 1, 0.15); cnt += sb[1] >= F0
            rows.append(dict(sample=tag, supF=F0, break_=str(s.index[r[1][1][0]+1].date())[:7], block_len=L, method=kind, B=B, p=(cnt+1)/(B+1),
                             resid_ac1=ac1, LB6_p=lb[0], LB12_p=lb[1]))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(R, 'G6_bp_block.csv'), index=False)
