"""월말 종가(Investing.com 월봉, 수동 다운로드) 강건성: 단변량 표본외 예측 + GARCH(정규/t) 구간 검정"""
import numpy as np, pandas as pd, os, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm; from scipy import stats; from arch import arch_model
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,'..','results'); D=os.path.join(H,'..','data')
e=pd.read_csv(os.path.join(D,'gold_monthend_investing.csv'),encoding='utf-8-sig')
e['m']=pd.to_datetime(e['날짜'].str.replace(' ','')); e['c']=e['종가'].str.replace(',','').astype(float)
g=(100*np.log(e.set_index('m').c.sort_index()).diff()).dropna()
d=pd.read_csv(os.path.join(D,'data_merged.csv'),index_col=0,parse_dates=True); ga=(100*np.log(d.GOLD).diff()).dropna()
def dm(e1,e2):
    dd=e1**2-e2**2;T=len(dd);s=dd.mean()/np.sqrt(np.var(dd)/T)*np.sqrt((T-1)/T);return s,2*(1-stats.t.cdf(abs(s),T-1))
rows=[]
for nm,y in [('월말',g),('월평균',ga)]:
    ac=sm.tsa.acf(y.loc[:'2026-09'],nlags=2)[1]
    idx=y.loc['2017-01':'2026-09'].index; F={'RW(0)':[],'역사적평균':[],'AR(1)':[]}; A=[]
    for t in idx:
        tr=y.loc[:t-pd.offsets.MonthBegin(1)]; A.append(y.loc[t]); F['RW(0)'].append(0.); F['역사적평균'].append(tr.mean())
        b=np.polyfit(tr.values[:-1],tr.values[1:],1); F['AR(1)'].append(b[1]+b[0]*tr.values[-1])
    A=np.array(A); FF=pd.DataFrame(F,index=idx)
    for per,sel in [('117',slice(None)),('2022+',slice('2022-01',None))]:
        a=pd.Series(A,index=idx).loc[sel].values; erw=a-FF.loc[sel,'RW(0)'].values
        for k in F:
            ee=a-FF.loc[sel,k].values; s,p=dm(ee,erw)
            rows.append(dict(price=nm,acf1=ac,period=per,model=k,RMSE=np.sqrt(np.mean(ee**2)),ratio_RW=np.sqrt(np.mean(ee**2))/np.sqrt(np.mean(erw**2)),DM=s,p=p))
o=pd.DataFrame(rows);o.to_csv(os.path.join(R,'A3b_oos_monthend.csv'),index=False);print(o.round(3).to_string())
# GARCH 구간: 정규 vs t, 월평균/월말
vr=[]
for nm,y in [('월평균',ga),('월말',g)]:
    for dist in ['normal','t']:
        rec=[]
        for t in y.loc['2017-01':'2026-09'].index:
            tr=y.loc[:t-pd.offsets.MonthBegin(1)]
            am=arch_model(tr,mean='Constant',vol='GARCH',p=1,q=1,dist=dist).fit(disp='off')
            sd=np.sqrt(am.forecast(horizon=1).variance.values[-1,0]); mu=am.params['mu']
            q=stats.norm.ppf(.975) if dist=='normal' else stats.t.ppf(.975,am.params['nu'])*np.sqrt((am.params['nu']-2)/am.params['nu'])
            rec.append((t,abs(y.loc[t]-mu)>q*sd))
        x=pd.Series(dict(rec)).astype(int)
        for per,sel in [('117',slice(None)),('2022+',slice('2022-01',None))]:
            xx=x.loc[sel];n=len(xx);k=xx.sum();ph=k/n
            lr=-2*((n-k)*np.log(.95)+k*np.log(.05)-((n-k)*np.log(1-ph)+k*np.log(ph))) if k>0 else np.nan
            vr.append(dict(price=nm,dist=dist,period=per,N=n,breaches=k,expected=.05*n,kupiec_p=1-stats.chi2.cdf(lr,1)))
v=pd.DataFrame(vr);v.to_csv(os.path.join(R,'A5c_garch_dist_monthend.csv'),index=False);print(v.round(3).to_string())
