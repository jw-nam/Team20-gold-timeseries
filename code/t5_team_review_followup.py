"""팀원 v4 검토 후속(2026-12-12). 결과는 ../results/G*.csv
 G1 Clark–West: 월평균·월말 × 확장·60·120개월 창, 시차 거시변수·AR(1) vs 역사적 평균 (117개월, 2022+)
 G2 1표준편차 충격 민감도(2017.01–2026.09 공통 표준편차)
 G3 Johansen·VECM 설정 통일(k=2, 제한 상수 'ci') + β=(1,−1) LR 제약검정, 자료 출처별 구간
 G4 괴리 표본외 예측: 전체(2022-01~) vs 실제 USDT(2023-12-07~) vs BTC 대용(2022-01~2023-12-06), VECM vs AR(1) 직접 DM
"""
import numpy as np, pandas as pd, os, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.vector_ar.vecm import VECM
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); D = os.path.join(H, '..', 'data')
d = pd.read_csv(os.path.join(D, 'data_merged.csv'), index_col=0, parse_dates=True)
m = pd.DataFrame(index=d.index); m['g'] = 100*np.log(d.GOLD).diff(); m['dr'] = d.REAL.diff(); m['usd'] = 100*np.log(d.USD).diff(); m['dvix'] = d.VIX.diff(); m = m.dropna()
X3 = ['dr', 'usd', 'dvix']
e = pd.read_csv(os.path.join(D, 'gold_monthend_investing.csv'), encoding='utf-8-sig')
e['m'] = pd.to_datetime(e['날짜'].str.replace(' ', '')); e['c'] = e['종가'].str.replace(',', '').astype(float)
gme = (100*np.log(e.set_index('m').c.sort_index()).diff()).dropna()
def cw(e_s, e_b, f_s, f_b):
    adj = e_s**2-(e_b**2-(f_s-f_b)**2); T = len(adj); t = adj.mean()/np.sqrt(np.var(adj, ddof=1)/T); return t, 1-stats.norm.cdf(t)
# ---------- G1 ----------
rows = []
for nm, y in [('월평균', m.g), ('월말', gme)]:
    Z = pd.DataFrame({'g': y}).join(m[X3].shift(1).add_suffix('_l1')).dropna(); idx = Z.loc['2017-01':'2026-09'].index
    for W in [None, 60, 120]:
        A, Fm, Fx, Fa = [], [], [], []
        for t in idx:
            tr = Z.loc[:t-pd.offsets.MonthBegin(1)]; tr = tr.iloc[-W:] if W else tr; te = Z.loc[t]; A.append(te.g); Fm.append(tr.g.mean())
            L = [v+'_l1' for v in X3]; bb = sm.OLS(tr.g, sm.add_constant(tr[L])).fit().params; Fx.append(bb['const']+(bb[L]*te[L]).sum())
            b = np.polyfit(tr.g.values[:-1], tr.g.values[1:], 1); Fa.append(b[1]+b[0]*tr.g.values[-1])
        A, Fm, Fx, Fa = map(np.array, (A, Fm, Fx, Fa))
        for per, sel in [('117', np.ones(len(idx), bool)), ('2022+', idx >= '2022-01-01')]:
            a = A[sel]; em = a-Fm[sel]
            for k, F in [('OLS 시차X', Fx), ('AR(1)', Fa)]:
                eb = a-F[sel]; t, p = cw(em, eb, Fm[sel], F[sel])
                rows.append(dict(price=nm, window='확장' if W is None else f'이동{W}', period=per, model=k, CW_t=t, CW_p=p, R2oos_vs_mean=1-eb@eb/(em@em)))
G1 = pd.DataFrame(rows); G1.to_csv(os.path.join(R, 'G1_clark_west.csv'), index=False); print(G1.round(3).to_string())
# ---------- G2 ----------
S = m.loc['2017-01':'2026-09']; A1 = pd.read_csv(os.path.join(R, 'A1_reproduce.csv')).set_index('sample')
sd = S[X3].std(); rows = []
for v, nm in [('dr', '실질금리 +1sd'), ('usd', '달러 +1sd'), ('dvix', 'VIX +1sd')]:
    rows.append(dict(shock=nm, sd=sd[v], max_abs=S[v].abs().max(), pre=A1.loc['2017-21', 'b_'+v]*sd[v], post=A1.loc['2022-26', 'b_'+v]*sd[v],
                     sd_pre=S.loc[:'2021-12', v].std(), sd_post=S.loc['2022-01':, v].std()))
G2 = pd.DataFrame(rows); G2.to_csv(os.path.join(R, 'G2_sensitivity_1sd.csv'), index=False); print(G2.round(3).to_string())
# ---------- G3 ----------
b = pd.read_csv(os.path.join(D, 'b0_daily_panel_2020-2026.csv'), parse_dates=['date']).set_index('date'); b['lk'] = np.log(b.krx); b['lw'] = np.log(b.w)
def johansen_ci(Yv, k):
    """Johansen with restricted constant (case 2, = VECM deterministic='ci'). Returns trace stats, β=(1,−1) LR, p."""
    dY = np.diff(Yv, axis=0); Z0 = dY[k:]; Z1 = np.column_stack([Yv[k:-1], np.ones(len(Z0))])
    Z2 = np.column_stack([dY[k-i-1:len(dY)-i-1] for i in range(k)]) if k else np.empty((len(Z0), 0))
    res = lambda A: A - Z2@np.linalg.lstsq(Z2, A, rcond=None)[0] if Z2.shape[1] else A
    R0, R1 = res(Z0), res(Z1); n = len(R0); S00, S01, S11 = R0.T@R0/n, R0.T@R1/n, R1.T@R1/n; S10 = S01.T
    ev = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S10@np.linalg.solve(S00, S01))).real)[::-1][:2]
    tr = [-n*np.log(1-ev).sum(), -n*np.log(1-ev[1])]
    Hm = np.array([[1, 0], [-1, 0], [0, 1]])
    evh = np.sort(np.linalg.eigvals(np.linalg.solve(Hm.T@S11@Hm, Hm.T@S10@np.linalg.solve(S00, S01@Hm))).real)[::-1][0]
    LR = n*(np.log(1-evh)-np.log(1-ev[0])); return tr, LR, 1-stats.chi2.cdf(LR, 1)
SUBS = [('전체 2020-09~2026-12', None, None), ('BTC 대용 2020-09~2023-12-06', None, '2023-12-06'), ('  2020-09~2022-02', None, '2022-02'),
        ('  2022-03~2023-12-06', '2022-03', '2023-12-06'), ('실제 USDT 2023-12-07~2026-12', '2023-12-07', None), ('  빗썸 2023-12-07~2024-06-06', '2023-12-07', '2024-06-06'),
        ('  업비트 2024-06-07~', '2024-06-07', None), ('(v4 구간) 2022-03~2024-06-06', '2022-03', '2024-06-06')]
rows = []
for nm, lo, hi in SUBS:
    s = b.loc[lo:hi]; Y = s[['lk', 'lw']].values*100; tr, LR, p = johansen_ci(Y, 2)
    v = VECM(Y, k_ar_diff=2, coint_rank=1, deterministic='ci').fit(); be = v.beta[:, 0]/v.beta[0, 0]; lam = 1+float(v.beta[:, 0]@v.alpha[:, 0])
    rows.append(dict(sample=nm, N=len(s), trace_r0=tr[0], trace_r1=tr[1], cv95_r0=20.26, cv95_r1=9.16, beta=-be[1], LR_beta1=LR, p_beta1=p,
                     a_KRX=v.alpha[0, 0], t_KRX=v.tvalues_alpha[0, 0], a_W=v.alpha[1, 0], t_W=v.tvalues_alpha[1, 0],
                     half_life=np.log(.5)/np.log(lam) if 0 < lam < 1 else np.nan))
G3 = pd.DataFrame(rows); G3.to_csv(os.path.join(R, 'G3_johansen_vecm_by_source.csv'), index=False); print(G3.round(3).to_string())
# ---------- G4 ----------
FC = pd.read_csv(os.path.join(R, 'B3_gap_forecasts.csv'), parse_dates=['date'])
def dm_hac(e1, e2, h):
    dd = e1**2-e2**2; T = len(dd); L = max(h-1, 0); g0 = np.mean((dd-dd.mean())**2)
    v = g0+2*sum((1-l/(L+1))*np.mean((dd[l:]-dd.mean())*(dd[:-l]-dd.mean())) for l in range(1, L+1)) if L else g0
    st = dd.mean()/np.sqrt(v/T)*np.sqrt((T+1-2*h+h*(h-1)/T)/T); return st, 2*(1-stats.t.cdf(abs(st), T-1))
rows = []
for nm, lo, hi in [('전체 2022-01~', '2022-01-01', '2027'), ('실제 USDT 2023-12-07~', '2023-12-07', '2027'), ('BTC 대용 2022-01~2023-12-06', '2022-01-01', '2023-12-07')]:
    for h in [1, 5, 10]:
        F = FC[(FC.h == h) & (FC.date >= lo) & (FC.date < hi)].dropna(); a = F.actual.values; erw = a-F.RW.values
        for mdl in ['VECM750', 'TAR150', 'AR1']:
            ee = a-F[mdl].values; st, p = dm_hac(ee, erw, h); r = dict(sample=nm, h=h, N=len(F), model=mdl, ratio_RW=np.sqrt(np.mean(ee**2)/np.mean(erw**2)), p_vs_RW=p)
            if mdl == 'VECM750': r['p_vs_AR1'] = dm_hac(ee, a-F.AR1.values, h)[1]
            rows.append(r)
G4 = pd.DataFrame(rows); G4.to_csv(os.path.join(R, 'G4_gap_oos_by_source.csv'), index=False); print(G4.round(3).to_string())
