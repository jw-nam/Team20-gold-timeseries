"""강건성 점검 (외부 검토 1차 의견 후속).
 F1 R² 변화의 분산 분해(Shapley 2요인: 계수 vs X공분산) + 공분산 항 + 사전계수 사후 적용 진짜 R²(1−SSR/SST)
 F2 이동창(60/120개월) 표본외: 월말·월평균
 F3 Gregory–Hansen(1996) 구조변화 공적분 (lnKRX ~ lnW), C / C/S
 F4 VECM α Wald + 부트스트랩 GG 가중치 구간, 업비트 USDT 후
 F5 월간 이동창 GARCH 95% 구간(120개월), 일별 GARCH 분산 더미 대신 구간별 지속성 비교(B4 참조)
"""
import numpy as np, pandas as pd, os, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm; from scipy import stats; from arch import arch_model
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.tsa.stattools import adfuller
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); D = os.path.join(H, '..', 'data')
rng = np.random.default_rng(7)
d = pd.read_csv(os.path.join(D, 'data_merged.csv'), index_col=0, parse_dates=True)
m = pd.DataFrame(index=d.index); m['g'] = 100*np.log(d.GOLD).diff(); m['dr'] = d.REAL.diff(); m['usd'] = 100*np.log(d.USD).diff(); m['dvix'] = d.VIX.diff(); m = m.dropna()
X3 = ['dr', 'usd', 'dvix']; S = m.loc['2017-01':'2026-09']; pre, post = S.loc[:'2021-12'], S.loc['2022-01':]

# ---------- F1 ----------
f0 = sm.OLS(pre.g, sm.add_constant(pre[X3])).fit(); f1 = sm.OLS(post.g, sm.add_constant(post[X3])).fit()
b0, b1 = f0.params[X3].values, f1.params[X3].values
S0, S1 = np.cov(pre[X3].T, ddof=0), np.cov(post[X3].T, ddof=0)
q = lambda b, Sg: float(b@Sg@b)
E0, E1 = q(b0, S0), q(b1, S1); s0, s1 = np.var(f0.resid), np.var(f1.resid)
coef_eff = 0.5*((q(b1, S0)-q(b0, S0)) + (q(b1, S1)-q(b0, S1)))
x_eff = 0.5*((q(b0, S1)-q(b0, S0)) + (q(b1, S1)-q(b1, S0)))
rows = [dict(item='Var(금) 사전', v=np.var(pre.g)), dict(item='Var(금) 사후', v=np.var(post.g)),
        dict(item='설명분산 사전 β\'Σβ', v=E0), dict(item='설명분산 사후', v=E1),
        dict(item='ΔVar(금) 총', v=np.var(post.g)-np.var(pre.g)),
        dict(item='  ├ 계수 변화 효과(Shapley)', v=coef_eff), dict(item='  ├ X 공분산 변화 효과(Shapley)', v=x_eff),
        dict(item='  └ 잔차분산 변화', v=s1-s0)]
names = X3
for tag, b, Sg in [('사전', b0, S0), ('사후', b1, S1)]:
    for i in range(3): rows.append(dict(item=f'{tag} 개별 β²Var({names[i]})', v=b[i]**2*Sg[i, i]))
    cov = sum(2*b[i]*b[j]*Sg[i, j] for i in range(3) for j in range(i+1, 3)); rows.append(dict(item=f'{tag} 공분산 항 합', v=cov))
    rows.append(dict(item=f'{tag} 공분산 항 2βrβd Cov(실질금리,달러)', v=2*b[0]*b[1]*Sg[0, 1]))
    rows.append(dict(item=f'{tag} Corr(Δ실질금리, 달러)', v=Sg[0, 1]/np.sqrt(Sg[0, 0]*Sg[1, 1])))
yhat = f0.predict(sm.add_constant(post[X3])); r2true = 1 - np.sum((post.g-yhat)**2)/np.sum((post.g-post.g.mean())**2)
rows.append(dict(item='사전 계수를 사후에 그대로 적용한 R²(1−SSR/SST)', v=r2true))
yhat2 = f0.params['const'] + post[X3]@b0; rows.append(dict(item='  (상수만 사후 평균에 맞춘 경우)', v=1-np.sum((post.g-post.g.mean()-(post[X3]@b0-(post[X3]@b0).mean()))**2)/np.sum((post.g-post.g.mean())**2)))
F1 = pd.DataFrame(rows); F1.to_csv(os.path.join(R, 'F1_variance_decomp.csv'), index=False); print(F1.round(3).to_string())

# ---------- F2 이동창 표본외 ----------
e = pd.read_csv(os.path.join(D, 'gold_monthend_investing.csv'), encoding='utf-8-sig')
e['m'] = pd.to_datetime(e['날짜'].str.replace(' ', '')); e['c'] = e['종가'].str.replace(',', '').astype(float)
gme = (100*np.log(e.set_index('m').c.sort_index()).diff()).dropna()
def dm(e1, e2):
    dd = e1**2-e2**2; T = len(dd); s = dd.mean()/np.sqrt(np.var(dd)/T)*np.sqrt((T-1)/T); return s, 2*(1-stats.t.cdf(abs(s), T-1))
rows = []
for nm, y in [('월말', gme), ('월평균', m.g)]:
    Z = pd.DataFrame({'g': y}); Z = Z.join(m[X3].shift(1).add_suffix('_l1')).dropna()
    for W in [None, 60, 120]:
        A, F = [], {'RW': [], '평균': [], 'AR(1)': [], 'OLS 시차X': []}
        for t in Z.loc['2017-01':'2026-09'].index:
            tr = Z.loc[:t-pd.offsets.MonthBegin(1)]; tr = tr.iloc[-W:] if W else tr; te = Z.loc[t]; A.append(te.g)
            F['RW'].append(0.); F['평균'].append(tr.g.mean())
            b = np.polyfit(tr.g.values[:-1], tr.g.values[1:], 1); F['AR(1)'].append(b[1]+b[0]*tr.g.values[-1])
            L = [v+'_l1' for v in X3]; bb = sm.OLS(tr.g, sm.add_constant(tr[L])).fit().params; F['OLS 시차X'].append(bb['const']+(bb[L]*te[L]).sum())
        A = np.array(A); idx = Z.loc['2017-01':'2026-09'].index
        for per, sel in [('117', np.ones(len(idx), bool)), ('2022+', idx >= '2022-01-01')]:
            a = A[sel]; erw = a; ehm = a-np.array(F['평균'])[sel]
            for k in F:
                ee = a-np.array(F[k])[sel]; s, p = dm(ee, erw)
                rows.append(dict(price=nm, window='확장' if W is None else f'이동{W}', period=per, model=k, ratio_RW=np.sqrt(np.mean(ee**2)/np.mean(erw**2)), DM=s, p=p, R2oos_vs_mean=1-ee@ee/(ehm@ehm)))
F2 = pd.DataFrame(rows); F2.to_csv(os.path.join(R, 'F2_rolling_oos.csv'), index=False)
print(F2[F2.model != 'RW'].round(3).to_string())

# ---------- F3 Gregory–Hansen ----------
p = pd.read_csv(os.path.join(D, 'b0_daily_panel_2020-2026.csv'), parse_dates=['date']).set_index('date')
yk, yw = np.log(p.krx).values, np.log(p.w).values; T = len(yk); lo, hi = int(.15*T), int(.85*T)
def adf_stat(res):
    return adfuller(res, maxlag=10, autolag='AIC', regression='n')[0]
gh = []
for model in ['C', 'C/S']:
    best = (np.inf, None)
    for tb in range(lo, hi, 2):
        Dm = (np.arange(T) >= tb).astype(float)
        Xm = np.column_stack([np.ones(T), Dm, yw] + ([Dm*yw] if model == 'C/S' else []))
        res = yk - Xm@np.linalg.lstsq(Xm, yk, rcond=None)[0]; s = adf_stat(res)
        if s < best[0]: best = (s, tb)
    Dm = (np.arange(T) >= best[1]).astype(float); Xm = np.column_stack([np.ones(T), Dm, yw] + ([Dm*yw] if model == 'C/S' else []))
    bb = np.linalg.lstsq(Xm, yk, rcond=None)[0]
    gh.append(dict(model=model, ADF_star=best[0], break_date=str(p.index[best[1]].date()), cv5=-4.61 if model == 'C' else -4.95, cv1=-5.13 if model == 'C' else -5.47,
                   coefs=';'.join(f'{v:.4f}' for v in bb)))
eg = adfuller(yk - np.column_stack([np.ones(T), yw])@np.linalg.lstsq(np.column_stack([np.ones(T), yw]), yk, rcond=None)[0], maxlag=10, autolag='AIC', regression='n')[0]
gh.append(dict(model='Engle–Granger(분기 없음)', ADF_star=eg, cv5=-3.34))
# 구간별 β
for nm, s in [('업비트 전', p.loc[:'2024-06-06']), ('업비트 후', p.loc['2024-06-07':])]:
    Xm = sm.add_constant(np.log(s.w)); f = sm.OLS(np.log(s.krx), Xm).fit()
    gh.append(dict(model=f'OLS β {nm}', ADF_star=f.params.iloc[1], coefs=f'절편 {f.params.iloc[0]:.4f}'))
F3 = pd.DataFrame(gh); F3.to_csv(os.path.join(R, 'F3_gregory_hansen.csv'), index=False); print(F3.round(4).to_string())

# ---------- F4 α Wald + 부트스트랩 GG ----------
rows = []
for nm, s in [('업비트 전', p.loc[:'2024-06-06']), ('업비트 후', p.loc['2024-06-07':]), ('전체', p)]:
    Y = np.log(s[['krx', 'w']].values)*100; k = 2
    vm = VECM(Y, k_ar_diff=k, coint_rank=1, deterministic='ci').fit()
    a = vm.alpha[:, 0]; gg = a[1]/(a[1]-a[0])
    # 잔차 i.i.d. 블록 부트스트랩(20일)으로 GG 구간
    ggs = []; n = len(Y)
    resid = vm.resid; fitted = Y[k+1:] - resid
    for b in range(300):
        idx = np.concatenate([np.arange(st, st+20) for st in rng.integers(0, len(resid)-20, len(resid)//20+1)])[:len(resid)]
        Yb = Y.copy();
        # 간이: 차분 재구성(고정 적합 + 재표본 잔차)
        dY = np.diff(Y, axis=0); dYb = dY.copy(); dYb[k:] = (dY[k:] - resid) + resid[idx]
        Yb = np.vstack([Y[:1], Y[0] + np.cumsum(dYb, axis=0)])
        try:
            ab = VECM(Yb, k_ar_diff=k, coint_rank=1, deterministic='ci').fit().alpha[:, 0]; ggs.append(ab[1]/(ab[1]-ab[0]))
        except Exception: pass
    ggs = np.array(ggs)
    rows.append(dict(sample=nm, alpha_KRX=a[0], t_KRX=vm.tvalues_alpha[0, 0], p_KRX=vm.pvalues_alpha[0, 0], alpha_W=a[1], t_W=vm.tvalues_alpha[1, 0], p_W=vm.pvalues_alpha[1, 0],
                     GG_KRX=gg, GG_5=np.nanpercentile(ggs, 5), GG_95=np.nanpercentile(ggs, 95), share_boot_GG_below_0_5=np.mean(ggs < .5)))
F4 = pd.DataFrame(rows); F4.to_csv(os.path.join(R, 'F4_alpha_GG_boot.csv'), index=False); print(F4.round(3).to_string())

# ---------- F5 월간 이동창 GARCH ----------
rows = []
for nm, y in [('월평균', m.g), ('월말', gme)]:
    for W in [None, 120]:
        br = []
        for t in y.loc['2017-01':'2026-09'].index:
            tr = y.loc[:t-pd.offsets.MonthBegin(1)]; tr = tr.iloc[-W:] if W else tr
            am = arch_model(tr, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
            sd = np.sqrt(am.forecast(horizon=1).variance.values[-1, 0]); br.append((t, abs(y.loc[t]-am.params['mu']) > 1.96*sd))
        x = pd.Series(dict(br)).astype(int)
        for per, sel in [('117', slice(None)), ('2022+', slice('2022-01', None))]:
            xx = x.loc[sel]; n = len(xx); kk = xx.sum(); ph = kk/n
            lr = -2*((n-kk)*np.log(.95)+kk*np.log(.05)-((n-kk)*np.log(1-ph)+kk*np.log(ph))) if kk > 0 else np.nan
            rows.append(dict(price=nm, window='확장' if W is None else f'이동{W}', period=per, N=n, breaches=kk, expected=.05*n, kupiec_p=1-stats.chi2.cdf(lr, 1)))
F5 = pd.DataFrame(rows); F5.to_csv(os.path.join(R, 'F5_rolling_garch.csv'), index=False); print(F5.round(3).to_string())
