"""발표 슬라이드용 숫자·그림 (2026-12-15).
 P1 금리 효과: 총효과(달러 미통제) vs 직접효과(달러 통제), 2017–21 vs 2022–26, HAC(3)
 P2 Bai–Perron 단일 분기 F 통계량 경로 (supF 6.84, 2022.01)
 P3 발표 그림 7개 → ../figures/c0~c6.png
 슬라이드 그림의 표본외·트랙B 숫자는 results/A3b, F2, B3, G4 값을 그대로 옮긴 것.
"""
import os
H=os.path.dirname(os.path.abspath(__file__)); RS=os.path.join(H,'..','results'); FG=os.path.join(H,'..','figures'); DD=os.path.join(H,'..','data')
import pandas as pd,numpy as np,statsmodels.api as sm
d=pd.read_csv(os.path.join(DD,'data_merged.csv'),index_col=0,parse_dates=True)
m=pd.DataFrame({'g':100*np.log(d.GOLD).diff(),'dr':d.REAL.diff(),'usd':100*np.log(d.USD).diff(),'dvix':d.VIX.diff()}).dropna()
s=m.loc['2017':'2026-09']; print(len(s), s.index[0], s.index[-1])
X=sm.add_constant(s[['dr','usd','dvix']]).values; y=s.g.values; T=len(y); k=4
ssr=lambda yy,XX: np.sum((yy-XX@np.linalg.lstsq(XX,yy,rcond=None)[0])**2)
S0=ssr(y,X); h=17; out=[]
for b in range(h,T-h+1):
    S1=ssr(y[:b],X[:b])+ssr(y[b:],X[b:]); out.append((s.index[b-1],((S0-S1)/k)/(S1/(T-2*k))))
f=pd.DataFrame(out,columns=['last_pre','F']).set_index('last_pre'); print(f.F.idxmax(), f.F.max())
f.to_csv(os.path.join(RS,'P2_bp_fseq.csv'))

import pandas as pd,numpy as np,statsmodels.api as sm,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import dates as md
NAVY='#2E4A7D'; GOLD='#B08A3E'; GRAY='#A6A6A6'; INK='#1C2230'; SUB='#595959'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.edgecolor':'#BFBFBF','axes.linewidth':0.8,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.color':SUB,'ytick.color':SUB,'axes.labelcolor':SUB,
 'axes.grid':True,'grid.color':'#EDEDED','grid.linewidth':0.8,'axes.axisbelow':True})
d=pd.read_csv(os.path.join(DD,'data_merged.csv'),index_col=0,parse_dates=True)
m=pd.DataFrame({'g':100*np.log(d.GOLD).diff(),'dr':d.REAL.diff(),'usd':100*np.log(d.USD).diff(),'dvix':d.VIX.diff()}).dropna()

# P1 총효과 vs 직접효과
rows=[]
for a,b in [('2017','2021'),('2022','2026')]:
    s=m.loc[a:b]
    t=sm.OLS(s.g,sm.add_constant(s[['dr','dvix']])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
    dct=sm.OLS(s.g,sm.add_constant(s[['dr','usd','dvix']])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
    au=sm.OLS(s.usd,sm.add_constant(s[['dr','dvix']])).fit()
    rows.append(dict(sample=f'{a}-{b}',N=len(s),total=t.params.dr,t_total=t.tvalues.dr,direct=dct.params.dr,t_direct=dct.tvalues.dr,
                     b_usd=dct.params.usd,dr_to_usd=au.params.dr,via_dollar=dct.params.usd*au.params.dr,share_via_dollar=dct.params.usd*au.params.dr/t.params.dr))
P1=pd.DataFrame(rows); P1.to_csv(os.path.join(RS,'P1_total_vs_direct.csv'),index=False); print(P1.round(3).to_string())
def title(ax,t,s=None):
    ax.set_title(t,loc='left',fontsize=16,fontweight='bold',color=INK,pad=26 if s else 10)
    if s: ax.text(0,1.02,s,transform=ax.transAxes,fontsize=11.5,color=SUB)
def save(f,n): f.savefig(os.path.join(FG,n),dpi=200,bbox_inches='tight',facecolor='white'); plt.close(f)

# 0 cover: two stacked panels, shared x
f,(a,b)=plt.subplots(2,1,figsize=(9,6.2),sharex=True,gridspec_kw={'hspace':0.12})
a.plot(d.index,d.GOLD,color=GOLD,lw=2); a.set_ylabel('Gold, US$/oz')
b.plot(d.index,d.REAL,color=NAVY,lw=2); b.set_ylabel('10Y real yield, %')
for ax in (a,b): ax.axvline(pd.Timestamp('2022-01-01'),color=INK,ls='--',lw=1)
a.text(pd.Timestamp('2022-03-01'),a.get_ylim()[1]*0.93,'2022.01 break',fontsize=11,color=INK)
title(a,'Gold kept rising after real yields jumped in 2022','Monthly averages, 2009–2026 · World Bank, FRED (DFII10)')
save(f,'c0_cover.png')

# 1 F sequence
fs=pd.read_csv(os.path.join(RS,'P2_bp_fseq.csv'),index_col=0,parse_dates=True).F
fs.index=fs.index+pd.offsets.MonthBegin(1)  # first month of new regime
f,ax=plt.subplots(figsize=(10,5))
ax.axvspan(pd.Timestamp('2021-03-01'),pd.Timestamp('2022-09-30'),color=GOLD,alpha=0.15,lw=0)
ax.plot(fs.index,fs.values,color=NAVY,lw=2)
mx=fs.idxmax(); ax.plot([mx],[fs.max()],'o',ms=9,color=NAVY,mec='white',mew=2)
ax.annotate(f'sup-F {fs.max():.2f} at 2022.01\nbootstrap p = 0.011',(mx,fs.max()),xytext=(-230,-10),textcoords='offset points',fontsize=12,color=INK)
ax.text(pd.Timestamp('2021-03-15'),0.3,'95% CI\n2021.03–2022.09',fontsize=10.5,color=SUB)
ax.set_ylabel('F statistic'); ax.set_ylim(0,None)
title(ax,'Evidence for a break peaks at 2022.01','F test for one break at each candidate month · 117 months, 2017.01–2026.09')
save(f,'c1_break.png')

# 2 rolling total vs direct
rows=[]
for i in range(60,len(m)+1):
    s=m.iloc[i-60:i]
    t=sm.OLS(s.g,sm.add_constant(s[['dr','dvix']])).fit().params.dr
    dd=sm.OLS(s.g,sm.add_constant(s[['dr','usd','dvix']])).fit().params.dr
    rows.append((s.index[-1],t,dd))
rr=pd.DataFrame(rows,columns=['end','total','direct']).set_index('end').loc['2016':]
f,ax=plt.subplots(figsize=(10,5))
ax.plot(rr.index,rr.total,color=GOLD,lw=2); ax.plot(rr.index,rr.direct,color=NAVY,lw=2)
ax.axhline(0,color='#BFBFBF',lw=1); ax.axvline(pd.Timestamp('2021-12-01'),color=INK,ls='--',lw=1)
e=rr.index[-1]
ax.text(e+pd.Timedelta(days=40),rr.total.iloc[-1],f'Total {rr.total.iloc[-1]:.1f}'.replace('-','−'),color=INK,fontsize=12,va='center')
ax.text(e+pd.Timedelta(days=40),rr.direct.iloc[-1],f'Direct {rr.direct.iloc[-1]:.1f}'.replace('-','−'),color=INK,fontsize=12,va='center')
ax.set_ylabel('Gold return per +1%p real yield, %'); ax.set_xlim(rr.index[0],e+pd.Timedelta(days=500))
title(ax,'The direct rate effect faded faster than the total effect','60-month rolling OLS, window end date · Total: no dollar control · Direct: dollar held fixed')
save(f,'c2_rolling.png')

# 3 bars decomposition
f,ax=plt.subplots(figsize=(9,5))
lab=['2017–2021\n(N=60)','2022–2026\n(N=57)']; dirv=[-16.01,-4.19]; usdp=[-0.08,-5.21]
x=np.arange(2); w=0.5
ax.bar(x,dirv,w,color=NAVY,label='Direct effect (dollar held fixed)')
ax.bar(x,usdp,w,bottom=dirv,color=GOLD,label='Via the dollar',edgecolor='white',linewidth=2)
for i in range(2):
    ax.text(x[i],dirv[i]+usdp[i]-0.6,f'Total {dirv[i]+usdp[i]:.1f}'.replace('-','−'),ha='center',va='top',fontsize=13,fontweight='bold',color=INK)
    ax.text(x[i],dirv[i]/2,f'{dirv[i]:.1f}'.replace('-','−'),ha='center',va='center',color='white',fontsize=13)
ax.text(1,dirv[1]+usdp[1]/2,'−5.2\n(55%)',ha='center',va='center',color='white',fontsize=12)
ax.set_xticks(x,lab); ax.set_ylim(-20,1); ax.set_ylabel('Gold return per +1%p real yield, %'); ax.axhline(0,color='#BFBFBF',lw=1)
ax.legend(frameon=False,loc='lower right',fontsize=11)
title(ax,'After 2022, over half of the rate effect runs through the dollar','Regime OLS with HAC SE, ΔVIX controlled · total −16.1 (t −6.5) → −9.4 (t −6.0)')
save(f,'c3_effect.png')

# 4 variance waterfall
f,ax=plt.subplots(figsize=(10,5))
steps=[('Gold variance\n2017–21',7.48,'tot'),('Coefficients\nweaker',-3.51,'d'),('Rate–dollar\nco-movement',5.50,'d'),('Residual\n(unexplained)',6.13,'d'),('Gold variance\n2022–26',15.61,'tot')]
cum=0
for i,(n,v,k) in enumerate(steps):
    if k=='tot': ax.bar(i,v,0.6,color=GRAY); cum=v; ax.text(i,v+0.3,f'{v:.2f}',ha='center',fontsize=12,color=INK)
    else:
        c=GOLD if i==3 else NAVY
        ax.bar(i,v,0.6,bottom=cum,color=c); ax.text(i,max(cum,cum+v)+0.3,f'{v:+.2f}'.replace('-','−'),ha='center',fontsize=12,color=INK,fontweight='bold' if i==3 else 'normal'); cum+=v
ax.set_xticks(range(5),[s[0] for s in steps],fontsize=11.5); ax.set_ylabel('Variance of monthly gold return'); ax.set_ylim(0,18)
title(ax,'R² fell mainly because unexplained variance grew','Decomposition of the change in gold-return variance (+8.13) · residual share ≈ 75%')
save(f,'c4_var.png')

# 5 OOS
f,ax=plt.subplots(figsize=(9.5,5))
names=['Historical mean','AR(1)','Lagged macro']; me=[0.981,0.994,0.998]; mp=[0.11,0.63,0.89]; y=np.arange(3)
ax.axvline(1,color=INK,ls='--',lw=1.2); ax.text(1.0,-0.6,'Random walk = 1.000',fontsize=11,color=INK,ha='center')
for i in range(3):
    ax.plot([me[i],1],[y[i],y[i]],color=NAVY,lw=2); ax.plot(me[i],y[i],'o',ms=11,color=NAVY,mec='white',mew=2)
    ax.text(me[i]-0.002,y[i]-0.22,f'{me[i]:.3f}  (p = {mp[i]:.2f})',ha='left',fontsize=12,color=INK)
ax.set_yticks(y,names); ax.set_xlim(0.95,1.02); ax.set_ylim(2.5,-0.9); ax.grid(axis='y',visible=False)
ax.set_xlabel('RMSE ÷ random-walk RMSE  (left of 1 = better)')
title(ax,'At month-end, no model beats the random walk','117 one-month-ahead forecasts, expanding window, DM test · 60/120-month windows: same result')
save(f,'c5_oos.png')

# 6 Track B
f,ax=plt.subplots(figsize=(9.5,5))
hs=['1 day','5 days','10 days']; ve=[0.987,0.929,0.874]; vp=['n.s. (p = 0.31)','p = 0.011','p = 0.013']; ar=[0.984,0.929,0.878]; y=np.arange(3)
ax.axvline(1,color=INK,ls='--',lw=1.2); ax.text(1.0,-0.6,'Random walk = 1.000',fontsize=11,color=INK,ha='center')
for i in range(3):
    ax.plot([min(ve[i],ar[i]),1],[y[i],y[i]],color='#D0D0D0',lw=2)
    ax.plot(ar[i],y[i]+0.12,'s',ms=10,color=GOLD,mec='white',mew=2,label='AR(1) on the gap' if i==0 else None)
    ax.plot(ve[i],y[i]-0.12,'o',ms=11,color=NAVY,mec='white',mew=2,label='VECM' if i==0 else None)
    ax.text(min(ve[i],ar[i])-0.004,y[i],f'VECM {ve[i]:.3f}, {vp[i]}',ha='right',va='center',fontsize=12,color=INK)
ax.set_yticks(y,hs); ax.set_xlim(0.80,1.02); ax.set_ylim(2.5,-0.9); ax.grid(axis='y',visible=False)
ax.set_xlabel('Gap forecast RMSE ÷ random-walk RMSE  (left of 1 = better)'); ax.legend(frameon=False,loc='upper left',fontsize=11)
title(ax,'The domestic gold gap reverts within 1–2 weeks','Daily, 2022.01–2026.12, ~1,200 forecasts · VECM vs AR(1): indistinguishable (DM p > 0.9)')
save(f,'c6_trackb.png')
