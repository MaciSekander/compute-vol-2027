import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip())); py=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md("""# GPU rental market outlook for 2027
**Market snapshot: 22 December 2026; revised supply and demand assumptions: 24 December 2026.** Research, not trading advice.

This notebook asks three questions:
1. **How volatile are GPU rents now?** Measured on Ornn's transaction-based daily index.
2. **How volatile do traders expect them to be?** Backed out of Polymarket's price ranges for each 2027 month.
3. **What would make rents rise or fall?** A demand and supply model covering token growth, efficiency, energized capacity and Rubin's arrival.

Realized volatility, market-implied uncertainty and conditional rent scenarios are kept separate; the short history does not support a reliable independent quarterly volatility forecast. Model code is in `cvol.py`, data in `data/`. Each assumption is labeled **Sourced**, **Estimated** or **Judgment**.""")
py("""%matplotlib inline
import json, pathlib, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import cvol as v
COL={'H100':'#257de0','B200':'#f47230','B300':'#00b894','H200':'#f2a600','A100':'#666666'}
mpl.rcParams.update({'figure.dpi':110,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e8e8e8','axes.axisbelow':True,
 'axes.edgecolor':'#bbbbbb','text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.titlelocation':'left','axes.titleweight':'bold','axes.titlesize':12,'legend.frameon':False,'lines.linewidth':2})
OUT=pathlib.Path('out'); OUT.mkdir(exist_ok=True); FIG=pathlib.Path('figures'); FIG.mkdir(exist_ok=True)
def save(name,df): (OUT/f'{name}.json').write_text(json.dumps(json.loads(df.to_json(orient='records',date_format='iso',double_precision=6)),indent=0)); return df
def src(t): plt.figtext(0.01,-0.02,t,fontsize=8,color='#666666')
pct=lambda a:mpl.ticker.PercentFormatter(1,decimals=0)
px,mq,sup=v.load(); px.groupby(['provider','chip']).agg(first=('date','min'),last=('date','max'),days=('date','size'),low=('usd_per_gpu_hr','min'),high=('usd_per_gpu_hr','max'),latest=('usd_per_gpu_hr','last'))""")
md("""## 1. How volatile are rents now?
The same price series gives different answers depending on how long a move you measure. If daily moves tend to reverse, volatility **falls** with the measuring period. If they build on each other, it **rises**. The longer measure matters for anyone holding a contract.""")
py("""sig=save('vol_signature',v.signature(px))
save('index_daily',px.assign(date=px.date.dt.strftime('%Y-%m-%d')))
fig,ax=plt.subplots(1,2,figsize=(11,4))
for c in ['H100','B200']:
    g=px[(px.provider=='Ornn')&(px.chip==c)]; ax[0].plot(g.date,100*g.usd_per_gpu_hr/g.usd_per_gpu_hr.iloc[:7].mean(),color=COL[c]); ax[0].text(g.date.iloc[-1],100*g.usd_per_gpu_hr.iloc[-1]/g.usd_per_gpu_hr.iloc[:7].mean(),' '+c,va='center')
ax[0].set_title('Ornn index, first week = 100'); ax[0].xaxis.set_major_locator(mpl.dates.MonthLocator()); ax[0].xaxis.set_major_formatter(mpl.dates.DateFormatter('%b'))
for c in ['H100','B200']:
    g=sig[(sig.provider=='Ornn')&(sig.chip==c)]; ax[1].plot(g.horizon_days,g.vol,'o-',color=COL[c]); ax[1].fill_between(g.horizon_days,g.lo,g.hi,color=COL[c],alpha=.12,lw=0); ax[1].text(21.3,g.vol.iloc[-1]+(-.05 if c=='H100' else .05),c,va='center')
ax[1].yaxis.set_major_formatter(pct(0)); ax[1].set_ylim(0); ax[1].set_xticks([1,3,7,14,21]); ax[1].set_xlabel('Days per move'); ax[1].set_title('Annualized volatility by length of move')
src('Source: Ornn Data (OCPI), 23 Sep to 21 Dec 2026. Shading: 90% block-bootstrap range.'); plt.tight_layout(); plt.savefig(FIG/'1_realized.png',bbox_inches='tight'); plt.show()
sig.pivot_table(index=['provider','chip'],columns='horizon_days',values='vol').map('{:.0%}'.format)""")
md("""**Reading.** Most H100 day-to-day movement cancels out within a few weeks, so quoting its daily volatility (about 100%) roughly doubles the real risk. The B200 is the reverse: it looks calm day to day, but its moves persist.

**The index matters too.** Silicon Data's H100 index was far calmer than Ornn's over its latest 30 days. Any 2027 volatility figure has to name its index.

### Does this measure work out of sample?
On each day, build an 80% range from the previous 30 days only, then check whether the rent 14 days later landed inside it.""")
py("""cov=save('coverage',v.coverage(px)); cov.style.format({k:'{:.0%}' for k in ['hit_daily','hit_weekly','width_daily','width_weekly']})""")
md("""Ranges built from daily moves are too wide for the H100 (they caught every outcome). Ranges built from weekly moves come closer to the 80% target. **These tests overlap heavily**, so 45 tests are worth about three independent ones. Treat this as a sanity check, not proof.""")
md("""## 2. What volatility do traders expect?
Polymarket's monthly markets settle on the average of Ornn's daily index. Polycopy publishes the "likely range", the middle half of outcomes, for each month. Assuming outcomes are roughly lognormal, the width of that range gives an implied volatility:

$$\\sigma = \\frac{\\ln(q_{75}/q_{25})}{2 \\times 0.6745 \\, \\sqrt{T}}$$

$T$ runs to the month's start plus a third of its length, because averaging dampens moves within the month. **Forward volatility** then strips out what applies to each period alone.""")
py("""imp=v.implied(mq); qi=v.quarter_implied(imp)
save('implied',imp[['chip','month','expected','q25','q75','median','T','iv','fwd_vol','volume_usd']])
imp.pivot(index='chip',columns='month',values='iv').loc[v.CHIPS].map('{:.0%}'.format)""")
py("""fig,ax=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for a,c in zip(ax,['H100','B200','B300']):
    g=qi[qi.chip==c]; b=a.bar(g.quarter,g.implied_fwd,color=COL[c],width=.55); a.set_title(c); a.grid(axis='x',visible=False)
    for r,t in zip(b,g.implied_fwd): a.text(r.get_x()+r.get_width()/2,t+.015,f'{t:.0%}',ha='center')
ax[0].yaxis.set_major_formatter(pct(0)); fig.suptitle('Volatility traders price for each 2027 quarter',x=.01,ha='left',fontweight='bold')
src('Source: Polymarket ranges via Polycopy, 22 Dec 2026; our calculation. H200 omitted: its ranges are uneven across months.'); plt.tight_layout(); plt.savefig(FIG/'2_implied.png',bbox_inches='tight'); plt.show()
qi.pivot(index='chip',columns='quarter',values='implied_fwd').loc[v.CHIPS].map('{:.0%}'.format)""")
md("""**Reading.** For the H100 and B200, traders price Q1 as the **calmest** quarter and expect bigger moves from mid-year. The B300 is roughly flat.

**Limits.** Later months trade thinly (about $300k to $400k for September and December, against $2M or more for March). Wide ranges there may partly reflect few traders rather than real expected volatility.""")
md("""### Do the ranges match what actually trades?
Two contracts seen on Polymarket on 22 December give an independent check of the fitted distribution.""")
py("""from scipy.stats import norm
chk=[]
for c,k,seen in [('H200',5.5,.30),('B200',8.0,.43)]:
    r=imp[(imp.chip==c)&(imp.month=='2027-01')].iloc[0]; chk.append(dict(contract=f'{c} January average above ${k:.2f}',fitted=1-norm.cdf((np.log(k)-np.log(r['median']))/r.sd),traded=seen))
chk=save('contract_check',pd.DataFrame(chk)); chk.style.format({'fitted':'{:.0%}','traded':'{:.0%}'})""")
md("""### Is the forward curve in backwardation?
Backwardation means later months are priced below today's rent. It is measured here from the last settle and from the 14-day average settle, because one noisy day can flip the answer.""")
py("""fw=pd.read_csv('data/forward_curve.csv'); fw['vs_spot']=fw.price/fw.spot-1; save('forward_curve',fw)
rows=[]
for c in v.CHIPS:
    g=fw[(fw.chip==c)&(fw.quote_date=='2026-12-22')].set_index('month'); a=float(np.exp(v.logp(px,c)[-14:].mean())) if c!='B300' else np.nan
    rows.append(dict(chip=c,last_settle=g.spot.iloc[0],avg_14d=a,dec27=g.price['2027-12'],dec28=g.price['2028-12'],dec27_vs_settle=g.price['2027-12']/g.spot.iloc[0]-1,dec27_vs_avg=g.price['2027-12']/a-1,dec28_vs_settle=g.price['2028-12']/g.spot.iloc[0]-1,dec28_vs_avg=g.price['2028-12']/a-1))
sl=save('curve_slope',pd.DataFrame(rows))
fig,ax=plt.subplots(1,4,figsize=(12,3.4),sharey=True)
for a,c in zip(ax,v.CHIPS):
    for q,col,ls in [('2026-12-17','#999999','--'),('2026-12-22',COL[c],'-')]:
        g=fw[(fw.chip==c)&(fw.quote_date==q)]; a.plot([pd.Timestamp(q)]+list(pd.to_datetime(g.month)+pd.Timedelta(days=15)),[0]+list(g.vs_spot),color=col,ls=ls,marker='o',ms=3)
    a.axhline(0,color='#191919',lw=1); a.set_title(c); a.xaxis.set_major_locator(mpl.dates.YearLocator()); a.xaxis.set_major_formatter(mpl.dates.DateFormatter('%Y'))
ax[0].yaxis.set_major_formatter(pct(0)); src('Price against the prior settle. Color: 22 Dec 2026. Gray dashes: 17 Dec. Source: Polymarket via Polycopy and ZeroHedge, Ornn Data.'); plt.tight_layout(); plt.savefig(FIG/'7_curve.png',bbox_inches='tight'); plt.show()
sl.style.format({**{k:'${:.2f}' for k in ['last_settle','avg_14d','dec27','dec28']},**{k:'{:+.0%}' for k in sl.columns if '_vs_' in k}})""")
md("""**Reading.** Every curve is below today's rent by December 2028. Through 2027 only the B200 is clearly backwardated on both measures.

**What backwardation does and does not show.** It fits the view that new supply will bring rents down. It also fits scarcity today, where buyers pay extra for a GPU right now. A discount on aging chips and a risk premium would look the same. The curve alone cannot separate these.""")
md("""## 3. What moves rents: demand against capacity
### Tokens are not compute
Paid tokens on OpenRouter rose 52x in 2026, while the cached share of paid input rose from 28% to 85%. The following input-only sensitivity assumes 52x input growth as a proxy for reported total paid-token growth; cost weights are assumptions, not measured GPU use.""")
py("""cg=save('cached_growth',pd.DataFrame([dict(cached_cost=w,growth=v.cached_growth(w=w)) for w in [0,.05,.1,.2,.3]])); tok=pd.read_csv('data/tokens_weekly.csv'); save('tokens_weekly',tok); drv=pd.read_csv('data/token_price_drivers.csv'); save('price_drivers',drv)
fig,ax=plt.subplots(1,2,figsize=(11,3.8)); ax[0].plot(pd.to_datetime(tok.week_start),tok.tokens_trillion,color='#257de0'); ax[0].set_title('OpenRouter tokens per week, trillions'); ax[0].set_ylim(0); ax[0].xaxis.set_major_formatter(mpl.dates.DateFormatter('%b'))
ax[1].barh(drv.driver[::-1],drv.points_of_decline[::-1],color='#257de0',height=.55); ax[1].grid(axis='y',visible=False); ax[1].set_title('What cut the average token price 84%, in points')
for i,t in enumerate(drv.points_of_decline[::-1]): ax[1].text(t+.4,i,t,va='center')
src('Source: OpenRouter State of AI 2026; weekly volumes from the neocloud-credit-monitor repo and press reports.'); plt.tight_layout(); plt.savefig(FIG/'3_tokens.png',bbox_inches='tight'); plt.show(); cg.style.format({'cached_cost':'{:.0%}','growth':'{:.1f}x'})""")
md("""### Capacity: chips are outrunning places to plug them in
The sources use different definitions (gross power, IT power, US, global), so they are shown side by side and not added together. The revised house view is 35–42 GW of net data-center IT additions globally excluding China, with 39.3 GW central (51.2 GW SemiAnalysis forecast less 11.9 GW still classified as planned, per [Data Center Frontier](https://www.datacenterfrontier.com/hyperscale/article/55415349/the-50-gigawatt-test-semianalysis-sees-a-historic-data-center-surge-in-2027)). Projects under construction may also slip; some planned projects may deliver. This is a delivery judgment, not a guaranteed outcome. The [Center for Technology & Statecraft](https://techstatecraft.org/compute/) estimates 30.1 GW of ex-China AI IT additions in 2023–26, including 15.5 GW in 2026; its shipment-based cross-check totals 42.8 GW. Neither is an installed-stock census. We assume 35 GW of installed AI IT load (30–43) and 70% AI share of new IT load (60–85%). Geographic scope reflects fragmented access to compute, including the [November 2026 BIS remote-access interim final rule](https://www.govinfo.gov/app/details/FR-2026-11-19/2026-23529); cross-border demand is not assumed to disappear. Annual additions are already delivery-adjusted, so quarterly slippage redistributes timing, not the annual total.""")
py("""save('supply',sup); sup[['id','period','low','base','high','unit','source']]""")
md("""### Assumptions
Demand growth = base demand x efficiency^(usage response - 1). Efficiency **raises** compute demand relative to baseline only if usage response is above 1. House central assumption: 2.8x underlying demand, 2x efficiency and usage response 1.1 imply about 3x effective demand and 6x token-equivalent growth. Demand is measured at unchanged rental prices, not a forecast of realized GPU-hours. A higher baseline reflects the transition from AI assistants to embedded agents and enterprise workflows, plus test-time computation. [McKinsey's 2026 survey](https://www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-ai) reported limited enterprise-wide scaling despite broad use; [Deloitte's August 2026 survey](https://www.deloitte.com/us/en/about/press-room/deloitte-survey-examines-ai-readiness-agentic-ai-success.html) similarly reports limited cross-functional multi-agent deployment. These surveys support a direction of travel, not a measured 3x demand forecast. Token equivalents simplify training, inference and workload mix; growth in installed supply does not equal growth in uncommitted merchant rentals.

Rent change = (demand growth - capacity growth) / price response, in logs, plus a discount on older chips as Rubin arrives, plus market news sized by section 1.""")
py("""A=pd.DataFrame([dict(input=k,low=a[0],mode=a[1],high=a[2],basis=a[3],note=a[4]) for k,a in v.ASSUMPTIONS.items()]+[dict(input=f'rubin_discount_{k}',low=a[0],mode=a[1],high=a[2],basis=v.WEDGE_BASIS[k],note='Log rent discount by end-2027 as newer chips arrive') for k,a in v.WEDGE.items()]
 +[dict(input='demand_shock',low=None,mode=v.DEMAND_SHOCK_Q,high=None,basis='Judgment',note='Quarterly s.d. of demand surprises, such as model launches'),dict(input='vol_of_vol',low=None,mode=v.VOL_OF_VOL,high=None,basis='Judgment',note='Uncertainty over whether the last 90 days are typical')])
save('assumptions',A); pd.set_option('display.max_colwidth',110); A""")
md("""### Does it fit 2026?
Run the model backwards: given how much rents rose and capacity grew, how fast must compute demand have grown? The answer should be plausible beside published token growth.""")
py("""rng=np.random.default_rng(3); n=200_000
rise=np.log(3.08/1.96)                                              # Silicon Data H100, 28 Nov 2025 to 29 Nov 2026
el=v.tri(rng,v.ASSUMPTIONS['elasticity'],n); pf=v.tri(rng,v.ASSUMPTIONS['perf_per_gw'],n); b25=v.tri(rng,v.ASSUMPTIONS['base_gw'],n)-v.GW_2026_AI
S26=1+pf*v.GW_2026_AI/b25; D26=S26*np.exp(rise*el); q=np.quantile(D26,[.1,.5,.9])
back=save('backcast',pd.DataFrame([dict(item='Implied 2026 growth in compute demand',low=q[0],mid=q[1],high=q[2])])); back.round(1)""")
md("""The implied historical demand growth is shown above, using estimated ex-China AI IT additions and a judgmental installed base. For scale, Google's model-API tokens grew by more than 4x over the year, and OpenRouter's illustrative uncached-input equivalent by about 11x (assuming 52x input growth). **This is a consistency check, not a test**: the price response is assumed.""")
py("""s=sig[(sig.provider=='Ornn')&(sig.horizon_days==21)].set_index('chip').vol
SIG={'H100':s['H100'],'H200':s['H200'],'B200':s['B200'],'B300':s['B200']}      # B300: no free index history, so the B200 stands in
p,dD,dS,res=v.simulate(SIG); D=np.exp(dD.sum(1)); S=np.exp(dS.sum(1)); T=D*p['efficiency']; R=np.exp((dD-dS).sum(1)/p['elasticity'])-1
q=np.quantile(R,[.1,.5,.9]); save('market_outlook',pd.DataFrame([dict(rent_low=q[0],rent_median=q[1],rent_high=q[2],prob_demand_gt_supply=float((D>S).mean()),central_rent=v.central()['rent'],central_demand=v.central()['demand'],central_supply=v.central()['supply'],central_tokens=v.central()['tokens'])]))
summ=pd.DataFrame({'10%':np.quantile(np.c_[D,S,T],.1,axis=0),'median':np.median(np.c_[D,S,T],axis=0),'90%':np.quantile(np.c_[D,S,T],.9,axis=0)},index=['Compute demand growth, x','Capacity growth, x','Token growth, x']); save('growth',summ.reset_index(names='item').rename(columns={'10%':'low','90%':'high'})); summ.round(2)""")
md("""**The break-even is the number to remember.** Compute demand must grow at the same rate as effective capacity to keep broad rents steady. At a twofold reduction in compute per token, token-equivalent growth must be twice the capacity multiple. The house central demand of approximately 3x outpaces 2.34x supply; the simulation separately shows uncertainty around these assumptions.""")
py("""g=np.array([35,37,39.3,41,42]); d=np.array([1.5,2.0,2.5,3.0,3.5,4.0])
heat=save('heat',pd.DataFrame([dict(gw=a,demand=b,rent_change=float(np.exp(np.log(b/v.central(gw=a)['supply'])/v.ASSUMPTIONS['elasticity'][1])-1)) for a in g for b in d]))
H=heat.pivot(index='demand',columns='gw',values='rent_change').sort_index(ascending=False); cm=mpl.colors.LinearSegmentedColormap.from_list('d',['#d9534f','#f0efec','#257de0'])
fig,ax=plt.subplots(figsize=(7.5,4)); ax.imshow(H,cmap=cm,vmin=-.8,vmax=.8,aspect='auto'); ax.grid(False); ax.set_xticks(range(5),[f'{x:g} GW' for x in g]); ax.set_yticks(range(6),[f'{x:g}x' for x in H.index]); ax.set_xlabel('Ex-China net data-center IT additions in 2027'); ax.set_ylabel('Compute demand growth')
for i in range(6):
    for j in range(5): ax.text(j,i,f'{H.iloc[i,j]:+.0%}',ha='center',va='center')
ax.set_title('Rent change over 2027, before the discount on older chips'); src('Source: our model, central price response 1.5.'); plt.tight_layout(); plt.savefig(FIG/'4_heat.png',bbox_inches='tight'); plt.show()""")
py("""SC=[('Base case','Enterprise and agentic usage outpaces effective supply',dict()),
('Power crunch','Same strong central demand, only 35 GW delivered, weaker price response',dict(gw=35,bd=2.8,el=1.2)),
('Supply wave','42 GW arrives as demand cools',dict(gw=42,bd=1.7)),
('Efficiency outruns usage','Compute per token falls 3x; token usage responds weakly',dict(eff=3.0,resp=.7)),
('Models plateau','Slower demand and slower efficiency gains',dict(bd=1.5,eff=1.5))]
sc=save('scenarios',pd.DataFrame([dict(scenario=a,story=b,**v.central(**k)) for a,b,k in SC])); sc.style.format({'tokens':'{:.1f}x','demand':'{:.2f}x','supply':'{:.2f}x','rent':'{:+.0%}'})""")
md("""## 4. Conditional rental price scenarios

### Modeled rental ranges versus market-implied ranges
Model ranges against traders' ranges for the same settlement month. The model starts from each chip's trailing 14-day average, so one noisy day does not move it.""")
py("""rows=[]
for c in ['H100','H200','B200']:
    st=float(np.exp(v.logp(px,c)[-14:].mean())); F=np.c_[np.zeros(len(D)),np.cumsum(res[c]['fund'],1)]; N=res[c]['total']-res[c]['fund']; Nc=np.c_[np.zeros(len(D)),np.cumsum(N,1)]
    for _,r in imp[(imp.chip==c)&(imp.month<'2028')].iterrows():
        k=min(int(r['T']/.25),3); f=(r['T']-.25*k)/.25; x=np.log(st)+F[:,k]+f*(F[:,k+1]-F[:,k])+Nc[:,k]+np.sqrt(f)*N[:,k]
        a=np.exp(np.quantile(x,[.25,.5,.75])); rows.append(dict(chip=c,month=r.month,start=st,model_q25=a[0],model_median=a[1],model_q75=a[2],mkt_q25=r.q25,mkt_expected=r.expected,mkt_q75=r.q75))
        if r.month=='2027-03': globals()['X_'+c]=x
rg=save('ranges',pd.DataFrame(rows)); rg.round(2)""")
py("""from scipy.stats import norm
def mkt(c,k,m='2027-03'):
    r=imp[(imp.chip==c)&(imp.month==m)].iloc[0]; return 1-norm.cdf((np.log(k)-np.log(r['median']))/r.sd)
P=[('H100 March average above $3.00','H100',3.0,1),('H100 March average below $2.25','H100',2.25,-1),('B200 March average above $9.00','B200',9.0,1),('B200 March average below $7.00','B200',7.0,-1)]
pr=save('predictions',pd.DataFrame([dict(claim=t,model=float((X>np.log(k)).mean() if s>0 else (X<np.log(k)).mean()),market=float(mkt(c,k) if s>0 else 1-mkt(c,k))) for t,c,k,s in P for X in [globals()['X_'+c]]])); pr.style.format({'model':'{:.0%}','market':'{:.0%}'})""")
md("""### What demand growth do Polymarket prices assume?
Run the model from the market's side. Take the Polymarket implied rental price for December 2027, compare it with today's rent, and solve for the compute demand growth that would produce it, given our capacity range. The Rubin discount is added back, since a cheaper H100 can reflect age and not weak demand.""")
py("""p0=v.draw(200_000); _,dS0,_=v.fundamentals(p0); lnS=dS0.sum(1); rows=[]; spot={'H100':float(np.exp(v.logp(px,'H100')[-14:].mean())),'B200':float(np.exp(v.logp(px,'B200')[-14:].mean())),'B300':10.09}
for c in ['H100','B200','B300']:
    e=imp[(imp.chip==c)&(imp.month=='2027-12')].expected.iloc[0]; w=v.tri_ppf(p0['wedge_u'],v.WEDGE[c]); q=np.quantile(np.exp(lnS+p0['elasticity']*(np.log(e/spot[c])-w)),[.1,.5,.9])
    rows.append(dict(chip=c,rent_now=spot[c],polymarket_dec27=e,change=e/spot[c]-1,demand_low=q[0],demand_mid=q[1],demand_high=q[2]))
md_=save('market_demand',pd.DataFrame(rows)); md_.round(2)""")
md("""**Reading.** Read this against the house calls. The H100 and B200 discounts used here are now large, so today's Polymarket prices would need compute demand to grow several times over to hold. The H100 and H200 model remain below the December market quotes, conditional on our assumed generation discounts. Other chips may track the market more closely or exceed it. Later months trade thinly.""")
md("""### House view: a correction inside a boom
The view set out in *The Correction and the Boom*: older chips lose their scarcity premium as capacity lands, while token demand keeps compounding. Two pieces of evidence follow. First, rents against the level at which each chip's cost per token matches the B300 (from the Compute Economics Rating, 24 October 2026). Second, the model's end-2027 result by chip.""")
py("""sp=save('scarcity',pd.DataFrame([('H100',2.88,1.20),('H200',3.48,2.90),('B200',6.45,3.57),('B300',7.53,7.53)],columns=['chip','market_rent','parity_rent']).assign(premium=lambda d:d.market_rent/d.parity_rent))
VIEW={'H100':'Older-generation repricing; legacy workloads support demand','H200':'Most exposed to modeled substitution','B200':'Broad demand support offsets some substitution pressure','B300':'Frontier scarcity supports pricing'}
st={'H200':float(np.exp(v.logp(px,'H200')[-14:].mean())),**spot}; rows=[]
for c in v.CHIPS:
    t=res[c]['total'].sum(1); rows.append(dict(chip=c,view=VIEW[c],rent_now=st[c],model_change=float(np.exp(np.median(t))-1),year_end_median=float(st[c]*np.exp(np.median(t))),change_q25=float(np.exp(np.quantile(t,.25))-1),change_q75=float(np.exp(np.quantile(t,.75))-1),chance_lower=float((t<0).mean()),market_change=float(imp[(imp.chip==c)&(imp.month=='2027-12')].expected.iloc[0]/st[c]-1)))
save('anchors',pd.DataFrame([dict(item='Token growth needed each year to 2030, x',value=3.4),dict(item='Token growth needed in 2027, x',value=float(np.median(S)*2.0))]))
calls=save('calls',pd.DataFrame(rows)); calls.style.format({'rent_now':'${:.2f}','model_change':'{:+.0%}','chance_lower':'{:.0%}','market_change':'{:+.0%}'})""")
md("""**Reading.** The generation discounts are **house assumptions**, not something the model discovered. The original $7 B200, $3 H200 and $1.92 H100 benchmarks anchor the workload-parity scenarios; the revised conditional model medians above include the new market-wide supply assumptions. The B300 row rests on judgment and uses B200 historical volatility as a proxy because no comparable free B300 history is available. Wide conditional ranges are not an independently calibrated volatility forecast.""")
py("""ix=v.ix_load(); mt=v.ix_matched(ix); save('ix_matched',mt); mt.assign(b200_vs_h100=mt.b200/mt.h100,b200_vs_h200=mt.b200/mt.h200,h200_vs_h100=mt.h200/mt.h100,b300_vs_b200=mt.b300/mt.b200).round(2)""")
md("""**How to read this.** Blank cells are speeds a chip was not tested at, so no ratio is given. Not every ratio is clean:
- **GLM-5.3-Flash** is the best comparison: same engine and precision, all four chips run in the same week. The B200 was only tested above 156 tokens per second.
- **MiniMax M3.1 Flash** ran on vLLM for the H100 and H200 but SGLang for the B200 and B300. Compare within each pair, not across.
- **DeepSeek V4.1 Flash** has no speed shared by the H100 and B200. Its B300 run is from November and its H100 run from September.
- **Qwen3.8 Flash Next** used an August H100 run and a November B300 run on older software, which is why the B300 looks slower than the B200.""")
py("""fl=[]
for _,r in pd.read_csv('data/workload_gap.csv').iterrows():
    a=r.b200_tok_s/r.h100_tok_s; fl.append(dict(model=r.model,breakeven_now=spot['B200']/a,breakeven_dec27=7.00/a))
fl=save('h100_floor',pd.DataFrame(fl)); fl.round(2)""")
py("""g=lambda m,x,h: mt[(mt.model==m)&(mt.speed==x)][h].iloc[0]
bb=pd.DataFrame([dict(setting=f'{n}, {x} tok/s',advantage=g(m,x,'b300')/g(m,x,'b200')) for m,n,x in [('GLM-5.3-Flash','GLM-5.3-Flash',160),('GLM-5.3-Flash','GLM-5.3-Flash',200),('MiniMax-M3.1-Flash','MiniMax M3.1 Flash',100),('MiniMax-M3.1-Flash','MiniMax M3.1 Flash',200)]]); bb['breakeven']=10.09/bb.advantage; save('b200_floor',bb)
hh=pd.DataFrame([dict(setting=f'{n}, {x} tok/s',b200_faster=g(m,x,'b200')/g(m,x,'h200')) for m,n,x in [('Qwen3.8-Flash-Next','Qwen3.8 Flash Next',50),('Qwen3.8-Flash-Next','Qwen3.8 Flash Next',100),('Qwen3.8-Flash-Next','Qwen3.8 Flash Next',150),('GLM-5.3-Flash','GLM-5.3-Flash',160),('GLM-5.3-Flash','GLM-5.3-Flash',200),('MiniMax-M3.1-Flash','MiniMax M3.1 Flash',100),('DeepSeek-V4.1-Flash','DeepSeek V4.1 Flash',150)]]); hh['breakeven_now']=spot['B200']/hh.b200_faster; hh['breakeven_dec27']=7.00/hh.b200_faster; save('h200_floor',hh); display(bb.round(2)); hh.round(2)""")
md("""**H200.** It rents for about $5.48 on Ornn. Only Qwen3.8 Flash Next at slow speeds supports that. At a $7.00 B200 the tests support $0.34 to $4.58, and the $3.00 parity reference sits near Qwen3.8 at 100 tokens per second. Silicon Data has the H200 at $3.75, so the size of the fall depends on the index.

**H100.** On the newest models the B200 is 8x to 19x faster, which supports $0.37 to $0.90. The $1.92 parity reference rests on Llama 3.3 70B and gpt-oss-120b, both older. Treat the risk as downward.

**Cache offloading** helped the H200 by 37% on GLM-5.3-Flash at about 93 tokens per second (15,650 against 11,429 tokens per second per GPU), comparing 20 users with offload to 16 without.""")
md("""### Falling rents are not the same as falling asset value
Compute has three linked markets: hardware, rental and inference. This section tests the claim that a rent correction does not carry through one for one to the hardware.""")
py("""tm=pd.read_csv('data/three_markets.csv'); tm['cushion']=1-tm.full_cost/tm.rent; save('three_markets',tm)
wg=pd.read_csv('data/workload_gap.csv'); wg['advantage']=wg.b200_tok_s/wg.h100_tok_s; rr=spot['B200']/spot['H100']; wg['rent_ratio']=rr; wg['h100_cost_gap']=wg.advantage/rr; save('workload_gap',wg)
rs=pd.read_csv('data/rent_vs_resale.csv'); rs.loc[rs.period=='2027 forecast','rents']=f'H100 {calls.loc[calls.chip=="H100","model_change"].iloc[0]:+.0%} (revised conditional model)'; rs=save('rent_vs_resale',rs); display(tm.round(2)); display(wg.round(2)); rs""")
md("""**Reading.**
- Rents could fall by about half (GB300) to three quarters (B200) before they drop below the full cost of ownership.
- The H100's disadvantage depends on the workload. The B200 is 3.0x faster on Llama 3.3 70B, which matches the rent ratio of about 3.0x, but 8x to 19x faster on newer flash models.
- H100 rents and used prices moved in opposite directions in 2025. American Compute reports only a weak correlation between rents and resale.

**Limits.** Token revenue assumes half of benchmark throughput sold at OpenRouter's cheapest price, so it is a benchmark estimate and not realized revenue. The Llama benchmark dates from October 2025, and other published 70B tests put the B200 anywhere from about 2.5x to 5.8x faster. American Compute's own bands show H100 value falling quickly from 2027. A second life is supported for workloads, but not yet for resale prices.""")
md("""### Which assumption matters most?
Move one input to its low and high value and hold the rest at their modes.""")
py("""K=dict(gw_2027='gw',ai_share='ai',base_gw='base',perf_per_gw='perf',base_demand='bd',efficiency='eff',usage_resp='resp',elasticity='el')
L=dict(gw_2027='Ex-China IT additions',ai_share='AI share of additions',base_gw='Existing AI capacity',perf_per_gw='Compute per new GW',base_demand='Base demand growth',efficiency='Efficiency gain',usage_resp='Usage response',elasticity='Price response')
tn=pd.DataFrame([dict(input=L[k],low_value=v.ASSUMPTIONS[k][0],high_value=v.ASSUMPTIONS[k][2],rent_at_low=v.central(**{a:v.ASSUMPTIONS[k][0]})['rent'],rent_at_high=v.central(**{a:v.ASSUMPTIONS[k][2]})['rent']) for k,a in K.items()]); tn['swing']=(tn.rent_at_high-tn.rent_at_low).abs(); tn=save('tornado',tn.sort_values('swing',ascending=False))
fig,ax=plt.subplots(figsize=(8,3.8)); y=np.arange(len(tn))[::-1]; ax.barh(y,tn.rent_at_high-tn.rent_at_low,left=tn.rent_at_low,color='#257de0',height=.5); ax.set_yticks(y,tn.input); ax.axvline(v.central()['rent'],color='#191919',lw=1); ax.xaxis.set_major_formatter(pct(0)); ax.grid(axis='y',visible=False); ax.set_xlim(min(-.35,tn[['rent_at_low','rent_at_high']].min().min()-.035),max(.55,tn[['rent_at_low','rent_at_high']].max().max()+.035)); ax.set_title('Rent change over 2027 as each input moves across its range'); src('Source: our model. Vertical line: base case.'); plt.tight_layout(); plt.savefig(FIG/'6_tornado.png',bbox_inches='tight'); plt.show(); tn.round(2)""")
py("""ev=pd.read_csv('data/events_2027.csv').fillna(''); save('events',ev); ev[['date','event','status']]""")
md("""## 5. What this can and cannot support
**Supported**
- Ornn's H100 is far less volatile over weeks than its daily moves suggest. The B200 is the opposite.
- Traders price the largest H100 and B200 moves after Q1.
- Demand growth, and how strongly usage responds to cheaper tokens, matter more to the rent outlook than the GW number, within the ranges used here.

**Not supported**
- **The H100 call as a model finding.** It is a house view entered as an input. The market-wide direction still turns on base demand growth, which is a judgment.
- **Volatility estimates from a full cycle.** 90 days of index history covers one rise and one fall.
- **Contract rents.** Everything here is on-demand or short-term. One-year reservations, the project's primary series, will move less and later.
- **Power as the only limit.** Jefferies reports the 2027 constraint shifting toward advanced chip packaging. The model treats energized capacity as one number, whatever limits it.

**A caution on forward prices.** In November 2025 the forward curve implied $1.58 for the H100 a year later, and the index printed $3.08. This illustrates why a thin forward curve is not a reliable point forecast.

**Data terms.** Ornn says redistribution and commercial use are subject to its terms. Check them before publishing its series.""")
nb.cells=C; nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3'); nbf.write(nb,'gpu_rent_volatility_2027.ipynb')
