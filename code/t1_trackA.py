"""Track A (월간 거시) 피드백 보강.
 (1) 기본 회귀 재현(2017.01–2026.09, 2022 전후)
 (2) Bai–Perron 다중 분기(동적계획, 최대 3~4개, 절단 15%) + wild 고정회귀 부트스트랩 p값 + 분기일 신뢰구간
 (3) 표본외 1개월 앞 예측: 2017.01–2026.09(117개월) 확장창, RW·역사적평균 기준, DM-HLN, Clark–West
 (4) R² 하락 분해(계수 변화 vs X 분산 vs 잔차 분산) + 중앙은행 매입(WGC 연간) + GPR(있으면)
 (5) 실용: GARCH(1,1) 변동성 예측 구간 검정, 실질금리 100bp 충격 민감도
입력: ../data/data_merged.csv (Team20_EDA, World Bank 월평균 금 + FRED 월평균)
"""
import numpy as np, pandas as pd, os, sys, warnings
from scipy import stats
import statsmodels.api as sm
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); D = os.path.join(H, '..', 'data')
os.makedirs(R, exist_ok=True)
rng = np.random.default_rng(20261211)

d = pd.read_csv(os.path.join(D, 'data_merged.csv'), index_col=0, parse_dates=True)
m = pd.DataFrame(index=d.index)
m['g'] = 100*np.log(d.GOLD).diff(); m['dr'] = d.REAL.diff(); m['usd'] = 100*np.log(d.USD).diff(); m['dvix'] = d.VIX.diff()
m = m.dropna()
X3 = ['dr', 'usd', 'dvix']
out = {}

def ols(y, X, hac=True):
    Xc = sm.add_constant(X)
    f = sm.OLS(y, Xc).fit(cov_type='HAC', cov_kwds={'maxlags': 3}) if hac else sm.OLS(y, Xc).fit()
    return f

# ---------- (1) 재현 ----------
S = m.loc['2017-01':'2026-09']
pre, post = S.loc[:'2021-12'], S.loc['2022-01':]
rows = []
for nm, s in [('2017-21', pre), ('2022-26', post), ('2009-21', m.loc[:'2021-12']), ('2009-26', m)]:
    f = ols(s.g, s[X3])
    rows.append(dict(sample=nm, N=len(s), const=f.params['const'], t_const=f.tvalues['const'],
                     b_dr=f.params['dr'], t_dr=f.tvalues['dr'], b_usd=f.params['usd'], t_usd=f.tvalues['usd'],
                     b_dvix=f.params['dvix'], t_dvix=f.tvalues['dvix'], R2=f.rsquared))
rep = pd.DataFrame(rows); rep.to_csv(os.path.join(R, 'A1_reproduce.csv'), index=False)
print(rep.round(3).to_string())

# ---------- (2) Bai–Perron ----------
def ssr_mat(y, X, h):
    T, q = X.shape
    CXX = np.concatenate([np.zeros((1, q, q)), np.cumsum(X[:, :, None]*X[:, None, :], 0)])
    CXy = np.concatenate([np.zeros((1, q)), np.cumsum(X*y[:, None], 0)]); Cyy = np.concatenate([[0.], np.cumsum(y*y)])
    I, J = np.triu_indices(T, h-1); keep = (J - I + 1) >= h; I, J = I[keep], J[keep]
    A = CXX[J+1]-CXX[I]; b = CXy[J+1]-CXy[I]; c = Cyy[J+1]-Cyy[I]
    sol = np.linalg.solve(A + 1e-10*np.eye(q), b[:, :, None])[:, :, 0]
    M = np.full((T, T), np.inf); M[I, J] = c - (b*sol).sum(1)
    return M

def bp_dp(M, T, mmax, h):
    # best[k][j]: 최소 SSR, 0..j 구간을 k개 분기로
    best = {0: M[0, :].copy()}; arg = {}
    for k in range(1, mmax+1):
        b = np.full(T, np.inf); a = np.full(T, -1)
        for j in range((k+1)*h-1, T):
            cands = [(best[k-1][t] + M[t+1, j], t) for t in range(k*h-1, j-h+1)]
            if cands:
                v, t = min(cands); b[j] = v; a[j] = t
        best[k] = b; arg[k] = a
    res = {}
    for k in range(0, mmax+1):
        ssr = best[k][T-1]; brk = []; j = T-1
        for kk in range(k, 0, -1):
            t = arg[kk][j]; brk.append(t); j = t
        res[k] = (ssr, sorted(brk))
    return res

def bp_stats(y, X, mmax, eps=0.15):
    T, q = X.shape; h = int(np.floor(eps*T)); M = ssr_mat(y, X, h); r = bp_dp(M, T, mmax, h)
    ssr0 = r[0][0]
    supF = {k: ((ssr0 - r[k][0])/(k*q)) / (r[k][0]/(T-(k+1)*q)) for k in range(1, mmax+1)}
    # 순차 sup F(l+1|l): 각 구간에 분기 1개 추가 시 최대 감소
    seq = {}
    for l in range(0, mmax):
        brk = r[l][1]; edges = [-1] + brk + [T-1]; bestgain = 0
        for a, b in zip(edges[:-1], edges[1:]):
            s0 = M[a+1, b]
            for t in range(a+h, b-h+1):
                g = s0 - (M[a+1, t] + M[t+1, b]); bestgain = max(bestgain, g)
        seq[l+1] = (bestgain/q) / (r[l][0]/(T-(l+1)*q))
    bic = {k: T*np.log(r[k][0]/T) + (k+1)*q*np.log(T) + k*np.log(T) for k in r}
    lwz = {k: np.log(r[k][0]/(T-(k+1)*q-k)) + ((k+1)*q+k)*0.299*np.log(T)**2.1/T for k in r}
    return r, supF, seq, bic, lwz, M, h

def bp_boot(y, X, mmax, eps, B=499):
    # wild(Rademacher) 고정회귀 부트스트랩: 귀무=분기 l개(순차 검정)는 l=0만 부트스트랩하고 나머지는 귀무 l 모형 잔차로
    T, q = X.shape
    r, supF, seq, bic, lwz, M, h = bp_stats(y, X, mmax, eps)
    pv_sup = {k: 0 for k in supF}; pv_seq = {k: 0 for k in seq}
    # 귀무 모형별 적합값·잔차
    fits = {}
    for l in range(0, mmax):
        brk = r[l][1]; edges = [-1]+brk+[T-1]; fit = np.zeros(T); res = np.zeros(T)
        for a, b in zip(edges[:-1], edges[1:]):
            Xi, yi = X[a+1:b+1], y[a+1:b+1]; bb, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
            fit[a+1:b+1] = Xi@bb; res[a+1:b+1] = yi - Xi@bb
        fits[l] = (fit, res)
    for bi in range(B):
        w = rng.choice([-1., 1.], T)
        for l in range(0, mmax):
            fit, res = fits[l]; yb = fit + res*w
            rb, sb, qb, *_ = bp_stats(yb, X, l+1, eps)
            if qb[l+1] >= seq[l+1]: pv_seq[l+1] += 1
            if l == 0:
                for k in supF:
                    pass
        # supF(k|0): 귀무 0분기
        fit, res = fits[0]; yb = fit + res*w
        rb, sb, *_ = bp_stats(yb, X, mmax, eps)
        for k in supF:
            if sb[k] >= supF[k]: pv_sup[k] += 1
    pv_sup = {k: (v+1)/(B+1) for k, v in pv_sup.items()}; pv_seq = {k: (v+1)/(B+1) for k, v in pv_seq.items()}
    return r, supF, seq, bic, lwz, pv_sup, pv_seq, h

def bai_ci(y, X, brk_list, alpha=0.05):
    # Bai(1997) 이분산 허용 근사: 분기 j의 95% 구간 = ± c * (σ²/(δ'Qδ)) 개월, c=11.0 (95%, Bai 분포 2.5%/97.5% 분위수 ≈ ±11.0)
    T = len(y); edges = [-1]+brk_list+[T-1]; betas = []; sig = []
    for a, b in zip(edges[:-1], edges[1:]):
        Xi, yi = X[a+1:b+1], y[a+1:b+1]; bb, *_ = np.linalg.lstsq(Xi, yi, rcond=None); betas.append(bb); e = yi-Xi@bb; sig.append(e@e/len(e))
    out = []
    for j, t in enumerate(brk_list):
        dlt = betas[j+1]-betas[j]; Q = X.T@X/T; s2 = (sig[j]+sig[j+1])/2
        L = s2/(dlt@Q@dlt); w = int(np.ceil(11.0*L))
        out.append((t, w))
    return out

bp_rows = []
for tag, s, mmax in [('2017.01-2026.09 (N=117)', S, 3), ('2009.02-2026.09 (N=212)', m, 4)]:
    y = s.g.values; X = sm.add_constant(s[X3]).values
    r, supF, seq, bic, lwz, pv_sup, pv_seq, h = bp_boot(y, X, mmax, 0.15, B=999)
    kb = min(bic, key=bic.get); kl = min(lwz, key=lwz.get)
    # 순차 선택(5%)
    ks = 0
    for l in range(1, mmax+1):
        if pv_seq[l] < 0.05: ks = l
        else: break
    for k in range(1, mmax+1):
        brks = r[k][1]; ci = bai_ci(y, X, brks)
        bp_rows.append(dict(sample=tag, h_min_seg=h, k=k, breaks=';'.join(str(s.index[t].date())[:7] for t in brks),
                            ci95_months=';'.join(f'±{w}' for _, w in ci), supF_k=supF[k], p_supF_k_boot=pv_sup[k],
                            seqF=seq[k], p_seqF_boot=pv_seq[k], BIC=bic[k], LWZ=lwz[k],
                            chosen_BIC=k == kb, chosen_LWZ=k == kl, chosen_seq5=k == ks))
    # 분기 구간별 계수
    kk = max(ks, 1); brks = r[kk][1]; edges = [-1]+brks+[len(y)-1]
    for a, b in zip(edges[:-1], edges[1:]):
        ss = s.iloc[a+1:b+1]; f = ols(ss.g, ss[X3])
        bp_rows.append(dict(sample=tag, k=f'regime {str(ss.index[0].date())[:7]}~{str(ss.index[-1].date())[:7]} (N={len(ss)})',
                            breaks=f"const {f.params['const']:.2f}({f.tvalues['const']:.1f}) dr {f.params['dr']:.2f}({f.tvalues['dr']:.1f}) usd {f.params['usd']:.2f}({f.tvalues['usd']:.1f}) dvix {f.params['dvix']:.2f}({f.tvalues['dvix']:.1f}) R2 {f.rsquared:.2f}"))
bp = pd.DataFrame(bp_rows); bp.to_csv(os.path.join(R, 'A2_bai_perron.csv'), index=False)
print(bp.to_string())

# 상수(평균)만 분기 vs 기울기만 분기: 2022.01 고정 Chow 분리 검정(HAC)
s = S.copy(); s['D'] = (s.index >= '2022-01-01').astype(float)
for v in X3: s['D_'+v] = s.D*s[v]
f_full = ols(s.g, s[X3+['D']+['D_'+v for v in X3]])
wc = f_full.wald_test('D = 0', scalar=True); ws = f_full.wald_test('D_dr = 0, D_usd = 0, D_dvix = 0', scalar=True)
wdr = f_full.wald_test('D_dr = 0', scalar=True)
chow = pd.DataFrame([dict(test='상수 이동(2022.01)', coef=f_full.params['D'], stat=float(wc.statistic), p=float(wc.pvalue)),
                     dict(test='기울기 3개 동시 이동', coef=np.nan, stat=float(ws.statistic), p=float(ws.pvalue)),
                     dict(test='실질금리 기울기 이동', coef=f_full.params['D_dr'], stat=float(wdr.statistic), p=float(wdr.pvalue))])
chow.to_csv(os.path.join(R, 'A2b_chow_split_HAC.csv'), index=False); print(chow.round(4))

# ---------- (3) 표본외 예측 ----------
def dm_hln(e1, e2, h=1):
    d_ = e1**2 - e2**2; T = len(d_); db = d_.mean()
    g0 = np.var(d_, ddof=0); v = g0/T
    stat = db/np.sqrt(v); stat *= np.sqrt((T+1-2*h+h*(h-1)/T)/T)
    return stat, 2*(1-stats.t.cdf(abs(stat), T-1))

def clark_west(e_small, e_big, f_small, f_big):
    adj = e_small**2 - (e_big**2 - (f_small-f_big)**2); T = len(adj)
    t = adj.mean()/np.sqrt(np.var(adj, ddof=1)/T); return t, 1-stats.norm.cdf(t)

def arma11_fc(y):
    from statsmodels.tsa.arima.model import ARIMA
    try:
        f = ARIMA(y, order=(0, 0, 1), trend='c').fit(); return float(f.forecast(1)[0])
    except Exception: return np.nan

Z = m.copy()
for v in X3: Z[v+'_l1'] = Z[v].shift(1)
Z['g_l1'] = Z.g.shift(1)
Z = Z.dropna()
oos_idx = Z.loc['2017-01':'2026-09'].index
fc = {k: [] for k in ['RW(0)', '역사적평균', '롤링36평균', 'AR(1)', 'MA(1)', 'OLS 시차X', 'OLS 시차X+AR', '조건부(동시X, 상한)']}
act = []
for t in oos_idx:
    tr = Z.loc[:t - pd.offsets.MonthBegin(1)]; te = Z.loc[t]
    act.append(te.g)
    fc['RW(0)'].append(0.0)
    fc['역사적평균'].append(tr.g.mean())
    fc['롤링36평균'].append(tr.g.iloc[-36:].mean())
    b = sm.OLS(tr.g, sm.add_constant(tr.g_l1)).fit().params; fc['AR(1)'].append(b['const']+b['g_l1']*te.g_l1)
    fc['MA(1)'].append(arma11_fc(tr.g.values))
    L = [v+'_l1' for v in X3]
    b = sm.OLS(tr.g, sm.add_constant(tr[L])).fit().params; fc['OLS 시차X'].append(b['const']+(b[L]*te[L]).sum())
    b = sm.OLS(tr.g, sm.add_constant(tr[L+['g_l1']])).fit().params; fc['OLS 시차X+AR'].append(b['const']+(b[L+['g_l1']]*te[L+['g_l1']]).sum())
    b = sm.OLS(tr.g, sm.add_constant(tr[X3])).fit().params; fc['조건부(동시X, 상한)'].append(b['const']+(b[X3]*te[X3]).sum())
act = np.array(act); F = pd.DataFrame(fc, index=oos_idx); F['actual'] = act
F.to_csv(os.path.join(R, 'A3_oos_forecasts.csv'))
rows = []
for per, sel in [('2017.01-2026.09 (117)', slice(None)), ('2017.01-2021.12 (60)', slice('2017-01', '2021-12')), ('2022.01-2026.09 (57)', slice('2022-01', '2026-09'))]:
    FF = F.loc[sel]; a = FF.actual.values; e_rw = a - FF['RW(0)'].values; e_hm = a - FF['역사적평균'].values
    for k in fc:
        e = a - FF[k].values; st, p = dm_hln(e, e_rw); st2, p2 = dm_hln(e, e_hm)
        r2 = 1 - (e@e)/(e_hm@e_hm)
        cw = clark_west(e_hm, e, FF['역사적평균'].values, FF[k].values) if k not in ('RW(0)', '역사적평균') else (np.nan, np.nan)
        hit = np.mean(np.sign(FF[k].values) == np.sign(a)) if k != 'RW(0)' else np.nan
        rows.append(dict(period=per, model=k, RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(abs(e)), RMSE_ratio_RW=np.sqrt(np.mean(e**2))/np.sqrt(np.mean(e_rw**2)),
                         DM_vs_RW=st, p_vs_RW=p, DM_vs_mean=st2, p_vs_mean=p2, R2oos_vs_mean=r2, CW_t=cw[0], CW_p=cw[1], hit_rate=hit))
oos = pd.DataFrame(rows); oos.to_csv(os.path.join(R, 'A3_oos_table.csv'), index=False)
print(oos.round(3).to_string())

# ---------- (4) R² 하락 분해 ----------
fpre = sm.OLS(pre.g, sm.add_constant(pre[X3])).fit(); fpost = sm.OLS(post.g, sm.add_constant(post[X3])).fit()
def r2_of(beta, Xd, y):
    fit = Xd@beta; return np.var(fit)/np.var(y), np.var(fit), np.var(y)
bpre = fpre.params[X3].values; bpost = fpost.params[X3].values
Xpre = pre[X3].values; Xpost = post[X3].values
dec = []
dec.append(dict(item='사전 R²', value=fpre.rsquared)); dec.append(dict(item='사후 R²', value=fpost.rsquared))
dec.append(dict(item='사전 금 수익률 분산', value=np.var(pre.g))); dec.append(dict(item='사후 금 수익률 분산', value=np.var(post.g)))
dec.append(dict(item='사전 잔차 분산', value=np.var(fpre.resid))); dec.append(dict(item='사후 잔차 분산', value=np.var(fpost.resid)))
dec.append(dict(item='사전 설명 분산', value=np.var(fpre.fittedvalues))); dec.append(dict(item='사후 설명 분산', value=np.var(fpost.fittedvalues)))
for v in X3:
    dec.append(dict(item=f'Var({v}) 사전', value=np.var(pre[v]))); dec.append(dict(item=f'Var({v}) 사후', value=np.var(post[v])))
# 반사실: 사후 X 분산 + 사전 계수 + 사전 잔차분산
cf1 = np.var(Xpost@bpre); dec.append(dict(item='반사실 R²: 사전 계수 × 사후 X, 사전 잔차분산', value=cf1/(cf1+np.var(fpre.resid))))
cf2 = np.var(Xpost@bpost); dec.append(dict(item='반사실 R²: 사후 계수 × 사후 X, 사전 잔차분산', value=cf2/(cf2+np.var(fpre.resid))))
cf3 = np.var(Xpre@bpost); dec.append(dict(item='반사실 R²: 사후 계수 × 사전 X, 사전 잔차분산', value=cf3/(cf3+np.var(fpre.resid))))
cf4 = np.var(Xpost@bpre); dec.append(dict(item='반사실 R²: 사전 계수 × 사후 X, 사후 잔차분산', value=cf4/(cf4+np.var(fpost.resid))))
dec.append(dict(item='실질금리 기여 분산(β²Var) 사전', value=bpre[0]**2*np.var(pre.dr)))
dec.append(dict(item='실질금리 기여 분산(β²Var) 사후', value=bpost[0]**2*np.var(post.dr)))
dec.append(dict(item='달러 기여 분산(β²Var) 사전', value=bpre[1]**2*np.var(pre.usd)))
dec.append(dict(item='달러 기여 분산(β²Var) 사후', value=bpost[1]**2*np.var(post.usd)))
# 잔차분산 동일성 검정 (Levene/Brown-Forsythe)
lv = stats.levene(fpre.resid, fpost.resid, center='median'); dec.append(dict(item='잔차분산 동일성 Brown-Forsythe p', value=lv.pvalue))
dd = pd.DataFrame(dec); dd.to_csv(os.path.join(R, 'A4_r2_decomposition.csv'), index=False); print(dd.round(4).to_string())

# 중앙은행 매입(WGC 연간 톤, Gold Demand Trends; 2014–2024 = Visual Capitalist 인용 WGC Q1'25 GDT, 2025 = WGC FY2025 GDT)
cb = pd.Series({2014: 601.2, 2015: 579.6, 2016: 394.9, 2017: 378.6, 2018: 656.2, 2019: 605.4, 2020: 254.9, 2021: 450.1,
                2022: 1080.0, 2023: 1050.8, 2024: 1092.4, 2025: 863.3})
cb.to_csv(os.path.join(D, 'wgc_central_bank_annual_tonnes.csv'), header=['tonnes'])
full = m.loc['2014-01':'2025-12'].copy(); full['yr'] = full.index.year
f9 = sm.OLS(m.loc[:'2021-12'].g, sm.add_constant(m.loc[:'2021-12'][X3])).fit()   # 2009–21 계수로 고정
full['resid_fixed'] = full.g - f9.predict(sm.add_constant(full[X3]))
ann = full.groupby('yr').agg(g=('g', 'sum'), resid=('resid_fixed', 'sum'))
ann['cb_t'] = cb; ann['cb_100t'] = ann.cb_t/100
cbr = []
for yv in ['g', 'resid']:
    f = sm.OLS(ann[yv], sm.add_constant(ann.cb_100t)).fit(cov_type='HC1')
    cbr.append(dict(level='연간(2014–2025, N=12)', dep=yv, b_per100t=f.params['cb_100t'], t=f.tvalues['cb_100t'], R2=f.rsquared, corr=np.corrcoef(ann[yv], ann.cb_t)[0, 1]))
    # 2022 더미와 경쟁
    ann['D22'] = (ann.index >= 2022).astype(float)
    f2 = sm.OLS(ann[yv], sm.add_constant(ann[['cb_100t', 'D22']])).fit(cov_type='HC1')
    cbr.append(dict(level='연간 + 2022더미', dep=yv, b_per100t=f2.params['cb_100t'], t=f2.tvalues['cb_100t'], R2=f2.rsquared, corr=f2.params['D22']))
# 월간: 기본 회귀에 연간 매입량(해당 연도 값) 추가 → 상수 이동 흡수 여부 (2014.01–2025.12)
mm = m.loc['2014-01':'2025-12'].copy(); mm['cb_100t'] = cb.reindex(mm.index.year).values/100; mm['D'] = (mm.index >= '2022-01-01').astype(float)
for spec in [['D'], ['cb_100t'], ['cb_100t', 'D']]:
    f = ols(mm.g, mm[X3+spec])
    cbr.append(dict(level='월간 2014–2025 ' + '+'.join(spec), dep='g', b_per100t=f.params.get('cb_100t', np.nan), t=f.tvalues.get('cb_100t', np.nan),
                    R2=f.rsquared, corr=f.params.get('D', np.nan), t_D=f.tvalues.get('D', np.nan), const=f.params['const']))
ann.to_csv(os.path.join(R, 'A4b_cb_annual_panel.csv'))
cbr = pd.DataFrame(cbr); cbr.to_csv(os.path.join(R, 'A4b_central_bank.csv'), index=False); print(ann.round(2)); print(cbr.round(3).to_string())

# GPR (Caldara–Iacoviello, data/gpr_monthly_1985plus.csv)
gp = os.path.join(D, 'gpr_monthly_1985plus.csv')
if os.path.exists(gp):
    G = pd.read_csv(gp)
    dc = [c for c in G.columns if c.lower() in ('month', 'date')][0]; G[dc] = pd.to_datetime(G[dc]); G = G.set_index(dc)
    G.index = G.index.to_period('M').to_timestamp()
    gr = []
    for col in [c for c in ['GPR', 'GPRT', 'GPRA', 'GPRH'] if c in G.columns]:
        for form in ['level', 'dlog']:
            x = G[col] if form == 'level' else 100*np.log(G[col]).diff()
            s = S.join(x.rename('gpr'), how='left').dropna(); s['D'] = (s.index >= '2022-01-01').astype(float)
            for spec in [['gpr'], ['gpr', 'D']]:
                f = ols(s.g, s[X3+spec])
                gr.append(dict(index=col, form=form, spec='+'.join(spec), N=len(s), b_gpr=f.params['gpr'], t_gpr=f.tvalues['gpr'],
                               const=f.params['const'], t_const=f.tvalues['const'], D=f.params.get('D', np.nan), t_D=f.tvalues.get('D', np.nan), R2=f.rsquared))
            # 사후 구간만
            sp = s.loc['2022-01':]; f = ols(sp.g, sp[X3+['gpr']])
            gr.append(dict(index=col, form=form, spec='사후만', N=len(sp), b_gpr=f.params['gpr'], t_gpr=f.tvalues['gpr'], const=f.params['const'],
                           t_const=f.tvalues['const'], R2=f.rsquared, R2_without=sm.OLS(sp.g, sm.add_constant(sp[X3])).fit().rsquared))
    gr = pd.DataFrame(gr); gr.to_csv(os.path.join(R, 'A4c_gpr.csv'), index=False); print(gr.round(3).to_string())
    # GPR 평균 수준 사전/사후
    print('GPR mean 2017-21 / 2022-26:', G.loc['2017':'2021', 'GPR'].mean(), G.loc['2022':'2026-09', 'GPR'].mean())
else:
    print('GPR 자료 없음 — data/gpr_monthly.csv 대기')

# ---------- (5) 실용: GARCH 변동성 예측 + 민감도 ----------
from arch import arch_model
gsr = m.g; idx = gsr.loc['2017-01':].index; vf = []; viol = []
for t in idx:
    tr = gsr.loc[:t - pd.offsets.MonthBegin(1)]
    am = arch_model(tr, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
    f = am.forecast(horizon=1); mu = am.params['mu']; sd = np.sqrt(f.variance.values[-1, 0])
    ew = np.sqrt((tr - tr.mean()).pow(2).ewm(alpha=0.06).mean().iloc[-1]); r36 = tr.iloc[-36:].std()
    a = gsr.loc[t]
    vf.append(dict(month=t, actual=a, mu=mu, sd_garch=sd, sd_ewma=ew, sd_roll36=r36, persist=am.params['alpha[1]']+am.params['beta[1]']))
V = pd.DataFrame(vf).set_index('month')
def kupiec(x, p=0.05):
    n = len(x); k = x.sum(); ph = k/n
    if k == 0: return k, np.nan
    lr = -2*((n-k)*np.log(1-p)+k*np.log(p)-((n-k)*np.log(1-ph)+k*np.log(ph))); return k, 1-stats.chi2.cdf(lr, 1)
vr = []
for per, sel in [('2017.01-2026.09', slice(None)), ('2022.01-2026.09', slice('2022-01', None))]:
    VV = V.loc[sel]
    for nm in ['sd_garch', 'sd_ewma', 'sd_roll36']:
        x = (abs(VV.actual - VV.mu) > 1.96*VV[nm]).astype(int); k, p = kupiec(x)
        ql = np.mean((VV.actual-VV.mu)**2/VV[nm]**2 + np.log(VV[nm]**2))
        vr.append(dict(period=per, model=nm, N=len(VV), breaches95=k, expected=0.05*len(VV), kupiec_p=p, QLIKE=ql))
vr = pd.DataFrame(vr); vr.to_csv(os.path.join(R, 'A5_garch_interval.csv'), index=False); print(vr.round(3).to_string())
print('GARCH 지속성 마지막:', V.persist.iloc[-1])
sens = pd.DataFrame([dict(scenario='실질금리 +100bp', 사전_월수익률=fpre.params['dr']*1.0, 사후_월수익률=fpost.params['dr']*1.0),
                     dict(scenario='달러지수 +1%', 사전_월수익률=fpre.params['usd'], 사후_월수익률=fpost.params['usd']),
                     dict(scenario='VIX +10pt', 사전_월수익률=fpre.params['dvix']*10, 사후_월수익률=fpost.params['dvix']*10)])
sens.to_csv(os.path.join(R, 'A5b_sensitivity.csv'), index=False); print(sens.round(2))
