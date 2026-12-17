"""Track B(일별 KRX금 vs PAXG×USDT 괴리) 시계열 확장.
 B1 Johansen 공적분 + VECM(조정계수 α, 약외생성 t), 2변수(lnKRX, lnW) / 3변수(lnKRX, ln국제금원화, ln김프)
 B2 VECM 충격반응(IRF) 반감기
 B3 괴리 표본외 예측: h=1,5,10일, RW·20일 중앙값·AR(1)·ECM(VECM)·TAR 밴드, DM-HLN(HAC), 확장창
 B4 잔차 진단(LB, ARCH-LM, JB) + GARCH(1,1)-t on Δgap, 업비트 USDT 전후
입력: ../data/b0_daily_panel_2020-2026.csv (gap = krx_prem − kimchi, bp)
"""
import numpy as np, pandas as pd, os, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM, select_order
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy import stats
from arch import arch_model
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); DD = os.path.join(H, '..', 'data')
d = pd.read_csv(os.path.join(DD, 'b0_daily_panel_2020-2026.csv'), parse_dates=['date']).set_index('date')
d['lk'] = np.log(d.krx); d['lw'] = np.log(d.w); d['lg'] = np.log(d.paxg*d.fx/31.1035); d['lu'] = np.log(d.usdt/d.fx)
UP = '2024-06-07'
subs = {'전체 2020-09~2026-12': d, '업비트USDT 전 ~2024-06-06': d.loc[:'2024-06-06'], '업비트USDT 후 2024-06-07~': d.loc[UP:]}

# ---------- B1 Johansen / VECM ----------
jr, vr = [], []
for nm, s in subs.items():
    for vars_ in [['lk', 'lw'], ['lk', 'lg', 'lu']]:
        Y = s[vars_]*100
        p = select_order(Y, maxlags=10, deterministic='ci').aic; p = max(int(p), 1)
        j = coint_johansen(Y, det_order=0, k_ar_diff=p)
        for r_ in range(len(vars_)):
            jr.append(dict(sample=nm, vars='+'.join(vars_), k_ar_diff=p, H0_rank_le=r_, trace=j.lr1[r_], cv95=j.cvt[r_, 1],
                           reject=j.lr1[r_] > j.cvt[r_, 1], maxeig=j.lr2[r_], cv95_max=j.cvm[r_, 1]))
        rank = int(sum(j.lr1 > j.cvt[:, 1])) if j.lr1[0] > j.cvt[0, 1] else 0
        rk = max(rank, 1) if len(vars_) == 2 else max(min(rank, 2), 1)
        m = VECM(Y, k_ar_diff=p, coint_rank=rk, deterministic='ci').fit()
        beta = m.beta / m.beta[0]
        for i, v in enumerate(vars_):
            for c in range(rk):
                vr.append(dict(sample=nm, vars='+'.join(vars_), rank_used=rk, eq=v, ce=c+1, alpha=m.alpha[i, c],
                               t_alpha=m.tvalues_alpha[i, c], p_alpha=m.pvalues_alpha[i, c],
                               beta=';'.join(f'{b:.3f}' for b in (m.beta[:, c]/m.beta[0, c]))))
        if vars_ == ['lk', 'lw']:
            a = m.alpha[:, 0]; b = m.beta[:, 0]
            # 오차수정 속도: ECT 변화 = (β'α) → 반감기
            lam = 1 + float(b@a)
            vr.append(dict(sample=nm, vars='+'.join(vars_), eq='half-life(days, β\'α)', alpha=lam, t_alpha=np.log(0.5)/np.log(abs(lam)) if 0 < abs(lam) < 1 else np.nan))
            # 게이트: KRX 쪽 조정 비중(Gonzalo–Granger 공통요인 가중: α⊥ 정규화)
            ap = np.array([-a[1], a[0]]); ap = ap/ap.sum()
            vr.append(dict(sample=nm, vars='lk+lw', eq='GG 공통요인 가중(KRX, W)', alpha=ap[0], t_alpha=ap[1]))
pd.DataFrame(jr).to_csv(os.path.join(R, 'B1_johansen.csv'), index=False)
V = pd.DataFrame(vr); V.to_csv(os.path.join(R, 'B1_vecm_alpha.csv'), index=False)
print(pd.DataFrame(jr).round(2).to_string()); print(V.round(4).to_string())

# ---------- B2 IRF ----------
ir = []
for nm, s in subs.items():
    Y = s[['lk', 'lw']]*100; p = max(int(select_order(Y, maxlags=10, deterministic='ci').aic), 1)
    m = VECM(Y, k_ar_diff=p, coint_rank=1, deterministic='ci').fit()
    irf = m.irf(30).orth_irfs   # (h, response, shock)
    for k, sh in enumerate(['KRX 충격', 'W(PAXG×USDT) 충격']):
        gap_resp = (irf[:, 0, k] - irf[:, 1, k])*100   # bp (변수 ×100 → 곱 100 = bp)
        g0 = gap_resp[0]; hl = next((h for h in range(1, 31) if abs(gap_resp[h]) <= abs(g0)/2), np.nan)
        ir.append(dict(sample=nm, shock=sh, gap_h0_bp=g0, gap_h5=gap_resp[5], gap_h10=gap_resp[10], gap_h30=gap_resp[30], half_life_days=hl,
                       KRX_perm=irf[30, 0, k]*100, W_perm=irf[30, 1, k]*100))
IR = pd.DataFrame(ir); IR.to_csv(os.path.join(R, 'B2_irf.csv'), index=False); print(IR.round(1).to_string())

# ---------- B3 괴리 표본외 예측 ----------
g = d.gap.copy(); n = len(g); start = d.index.get_loc(d.loc['2022-01-01':].index[0])
def ar_fc(x, h):
    y, xl = x[1:], x[:-1]; b = np.polyfit(xl, y, 1); f = x[-1]
    for _ in range(h): f = b[1] + b[0]*f
    return f
def tar_fc(x, h, th=150):
    # 밴드 TAR: |dev|>th 일 때만 평균회귀(기준선=직전 20일 중앙값), 안이면 RW
    med = np.median(x[-21:-1]); dev = x - pd.Series(x).rolling(20).median().shift(1).values
    ok = ~np.isnan(dev[:-1]); dv = dev[:-1][ok]; dy = np.diff(x)[ok]
    out = np.abs(dv) > th
    rho = np.polyfit(dv[out], dy[out], 1)[0] if out.sum() > 20 else 0
    f = x[-1]; cur = x[-1] - med
    for _ in range(h):
        step = rho*cur if abs(cur) > th else 0; f += step; cur += step
    return f
rows = []; fcs = []
for h in [1, 5, 10]:
    for t in range(start, n-h):
        x = g.values[:t+1]
        Y = d[['lk', 'lw']].iloc[:t+1]*100
        rec = dict(date=g.index[t], h=h, actual=g.values[t+h], RW=x[-1], MED20=np.median(x[-20:]), AR1=ar_fc(x, h),
                   AR1_roll250=ar_fc(x[-250:], h), TAR150=tar_fc(x, h))
        if (t - start) % 5 == 0 or True:
            try:
                vm = VECM(Y.values[-750:], k_ar_diff=2, coint_rank=1, deterministic='ci').fit()
                f = vm.predict(steps=h)[-1]; rec['VECM750'] = (f[0]-f[1])*100
            except Exception: rec['VECM750'] = np.nan
        fcs.append(rec)
FC = pd.DataFrame(fcs); FC.to_csv(os.path.join(R, 'B3_gap_forecasts.csv'), index=False)
def dm_hac(e1, e2, h):
    dd = e1**2 - e2**2; T = len(dd); L = max(h-1, 0)
    g0 = np.mean((dd-dd.mean())**2); v = g0 + 2*sum((1-l/(L+1))*np.mean((dd[l:]-dd.mean())*(dd[:-l]-dd.mean())) for l in range(1, L+1)) if L else g0
    st = dd.mean()/np.sqrt(v/T)*np.sqrt((T+1-2*h+h*(h-1)/T)/T); return st, 2*(1-stats.t.cdf(abs(st), T-1))
models = ['RW', 'MED20', 'AR1', 'AR1_roll250', 'TAR150', 'VECM750']
for h in [1, 5, 10]:
    for per, lo, hi in [('2022-01~2026-12', '2022-01-01', '2027-01-01'), ('2022-01~2024-06-06', '2022-01-01', '2024-06-07'), ('2024-06-07~', '2024-06-07', '2027-01-01')]:
        F = FC[(FC.h == h) & (FC.date >= lo) & (FC.date < hi)].dropna(); a = F.actual.values; erw = a - F.RW.values
        for mdl in models:
            e = a - F[mdl].values; st, p = dm_hac(e, erw, h)
            dirn = np.mean(np.sign(F[mdl].values - F.RW.values) == np.sign(a - F.RW.values)) if mdl != 'RW' else np.nan
            rows.append(dict(h=h, period=per, N=len(F), model=mdl, RMSE_bp=np.sqrt(np.mean(e**2)), ratio_RW=np.sqrt(np.mean(e**2))/np.sqrt(np.mean(erw**2)),
                             DM=st, p=p, direction_hit=dirn))
O = pd.DataFrame(rows); O.to_csv(os.path.join(R, 'B3_gap_oos_table.csv'), index=False); print(O.round(3).to_string())

# ---------- B4 잔차 진단 + GARCH ----------
dg = d.gap.diff().dropna(); dg_s = dg/100   # 단위 %
diag = []
for nm, lo, hi in [('전체', None, None), ('업비트 전', None, '2024-06-06'), ('업비트 후', UP, None)]:
    x = g.loc[lo:hi]
    sel = ar_select_order(x.values, maxlag=10, ic='bic').ar_lags; ar = AutoReg(x.values, lags=int(sel[-1]) if sel else 1, trend='c').fit()
    e = ar.resid
    lb = acorr_ljungbox(e, lags=[10], return_df=True); lb2 = acorr_ljungbox(e**2, lags=[10], return_df=True)
    al = het_arch(e, nlags=5); jb = stats.jarque_bera(e)
    y = dg_s.loc[lo:hi]
    gm = arch_model(y, mean='Constant', vol='GARCH', p=1, q=1, dist='t').fit(disp='off')
    gm_e = gm.std_resid.dropna()
    diag.append(dict(sample=nm, N=len(x), AR_lags=len(ar.params)-1, AR1_coef=ar.params[1], LB10_p=float(lb.lb_pvalue.iloc[0]), LB10_sq_p=float(lb2.lb_pvalue.iloc[0]),
                     ARCH_LM5_p=al[1], JB_p=jb.pvalue, kurt=stats.kurtosis(e),
                     garch_omega=gm.params['omega'], garch_alpha=gm.params['alpha[1]'], garch_beta=gm.params['beta[1]'],
                     persistence=gm.params['alpha[1]']+gm.params['beta[1]'], nu=gm.params['nu'],
                     uncond_sd_bp=100*np.sqrt(gm.params['omega']/max(1e-9, 1-gm.params['alpha[1]']-gm.params['beta[1]'])),
                     post_garch_LB10_sq_p=float(acorr_ljungbox(gm_e**2, lags=[10], return_df=True).lb_pvalue.iloc[0]),
                     post_garch_ARCH_p=het_arch(gm_e.values, nlags=5)[1]))
DG = pd.DataFrame(diag); DG.to_csv(os.path.join(R, 'B4_diag_garch.csv'), index=False); print(DG.round(4).to_string())
# GARCH 조건부 변동성 연평균
gm = arch_model(dg_s, mean='Constant', vol='GARCH', p=1, q=1, dist='t').fit(disp='off')
cv = (gm.conditional_volatility*100).rename('cond_sd_bp'); cv.to_csv(os.path.join(R, 'B4_garch_condvol.csv'))
print(cv.groupby(cv.index.year).mean().round(1))
