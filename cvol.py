"""Compute-rent volatility model for 2027. All inputs live in data/ or ASSUMPTIONS."""
import numpy as np, pandas as pd

ASOF = pd.Timestamp("2026-12-22")
IQR_Z = 0.6744898                      # quartile of a standard normal
CHIPS = ["H100", "H200", "B200", "B300"]

# (low, mode, high, basis, note). basis: Sourced / Estimated / Judgment
ASSUMPTIONS = {
 "gw_2027":     (35, 39.3, 42, "Judgment", "Net data-center IT GW additions globally ex-China. SemiAnalysis 51.2 GW less 11.9 GW still planned = 39.3; house delivery range, not a measured forecast"),
 "ai_share":     (0.60,0.70,0.85,"Judgment","Share of new data-center IT load serving AI; prior-year ex-China estimate 15.5/24.0 GW (Center for Technology & Statecraft); utilization and merchant availability not measured"),
 "base_gw":     (30, 35, 43, "Judgment","End-2026 ex-China installed AI IT GW proxy; 30.1 GW estimated AI IT additions in 2023–26, vs 42.8 GW shipment-implied additions (Center for Technology & Statecraft). Stock uncertain; 35 GW mode, not a census"),
 "perf_per_gw": (1.2,1.7,2.5,"Judgment", "Rentable compute per GW of 2027 additions relative to the installed fleet"),
 "base_demand": (1.2,2.8,3.6,"Judgment", "2027 growth in compute demand before efficiency rebound, at constant rents. Mode reflects house view of enterprise workflow integration, agents and test-time compute; existing downside/upside bounds retained"),
 "efficiency":  (1.4,2.0,3.0,"Estimated","2027 fall in compute per token (caching, architecture, software). Mode: project roadmap, 2x a year"),
 "usage_resp":  (0.6,1.1,1.8,"Judgment", "Usage response: % more tokens for each 1% fall in cost per token. Above 1, efficiency raises compute demand"),
 "elasticity":  (1.0,1.5,3.0,"Judgment", "Combined demand and supply response to rents. Lower means larger price moves"),
 "slip":        (0.05,0.2,0.5,"Judgment","Share of quarterly deliveries deferred within the year; annual net additions held fixed"),
}
# Log rent discount as Rubin lands, in logs, calibrated on 22 Dec 2026 from cost-per-token break-evens (benchmark reference scenarios, not revised price forecasts).
# B200 $7.00: matches a $10.09 B300 at $6.60-8.20 on same-engine GLM-5.3-Flash and MiniMax M3.1 Flash runs.
# H200 $3.00: matches a $7.00 B200 at $1.40 (GLM-5.3-Flash) to $4.58 (Qwen3.8 Flash Next at 50 tok/s).
# H100 $1.92: between gpt-oss-120b ($1.42) and Llama 3.3 70B ($2.36) at a $7.00 B200. B300: judgment.
WEDGE = {"H100":(-.76,-.47,-.25),"H200":(-1.483,-0.455,-0.297),"B200":(-0.519,-0.258,-0.138),"B300":(-.12,-.04,0.)}
WEDGE_BASIS = {"H100":"House call","H200":"House call","B200":"House call","B300":"Judgment"}
DEMAND_SHOCK_Q = 0.08                  # Judgment: s.d. of quarterly log demand surprise (model launches)
VOL_OF_VOL = 0.25                      # Judgment: uncertainty about whether the last 90 days are typical
RACKS = np.array([14, 18, 20, 18.5])   # thousand racks: Q4 26, Q1-Q3 27, i.e. one quarter from shipment to power-on
GW_2026_AI = 15.5  # Center for Technology & Statecraft, estimated ex-China AI IT additions in 2026

def load(d="data"):
    return pd.read_csv(f"{d}/gpu_index_daily.csv", parse_dates=["date"]), pd.read_csv(f"{d}/market_implied_ranges.csv"), pd.read_csv(f"{d}/supply_anchors.csv")

def logp(px, chip, provider="Ornn"):
    return np.log(px[(px.chip==chip)&(px.provider==provider)].sort_values("date").usd_per_gpu_hr.values)

def hvol(x, h):
    """Annualised volatility measured on h-day moves (365-day year, zero mean)."""
    return np.sqrt(np.mean((x[h:]-x[:-h])**2)*365/h)

def boot_hvol(x, h, n=2000, block=14, seed=1):
    """90% interval from a moving-block bootstrap of daily log changes."""
    rng=np.random.default_rng(seed); r=np.diff(x); m=len(r); k=int(np.ceil(m/block)); out=np.empty(n)
    for i in range(n):
        s=rng.integers(0,m-block+1,k); rr=np.concatenate([r[a:a+block] for a in s])[:m]
        out[i]=hvol(np.r_[0,np.cumsum(rr)],h)
    return np.quantile(out,[.05,.95])

def signature(px, hs=(1,3,7,14,21)):
    rows=[]
    for c in ["A100","H100","H200","B200"]:
        x=logp(px,c)
        for h in hs:
            lo,hi=boot_hvol(x,h); rows.append(dict(provider="Ornn",chip=c,horizon_days=h,vol=hvol(x,h),lo=lo,hi=hi))
    for c in ["H100","B200"]:
        x=logp(px,c,"Silicon Data")
        for h in (1,3,7): rows.append(dict(provider="Silicon Data",chip=c,horizon_days=h,vol=hvol(x,h),lo=np.nan,hi=np.nan))
    return pd.DataFrame(rows)

def eff_time(month, asof=ASOF):
    """Years to a monthly-average settlement. Averaging over L days adds about L/3 days of variance after the month starts."""
    m=pd.Timestamp(month+"-01"); return ((m-asof).days+m.days_in_month/3)/365

def implied(q):
    q=q[(q.quote_date==str(ASOF.date()))&(q.month>"2026-12")].copy()
    q["T"]=q.month.map(eff_time); q["sd"]=np.log(q.q75/q.q25)/(2*IQR_Z)
    q["iv"]=q.sd/np.sqrt(q["T"]); q["median"]=np.sqrt(q.q25*q.q75)
    out=[]
    for c,g in q.groupby("chip",sort=False):
        g=g.sort_values("T").copy(); dv=np.diff(np.r_[0,g.sd**2]); dt=np.diff(np.r_[0,g["T"]])
        g["fwd_var_ok"]=dv>0; g["fwd_vol"]=np.where(dv>0,np.sqrt(np.maximum(dv,0)/dt),np.nan); out.append(g)
    return pd.concat(out)

def quarter_implied(imp):
    """Forward volatility between now, March, June, September and December contracts."""
    rows=[]
    for c,g in imp.groupby("chip",sort=False):
        g=g.set_index("month"); pv=pt=0
        for q,m in zip(["Q1","Q2","Q3","Q4"],["2027-03","2027-06","2027-09","2027-12"]):
            v,t=g.loc[m,"sd"]**2,g.loc[m,"T"]; rows.append(dict(chip=c,quarter=q,implied_fwd=np.sqrt(max(v-pv,0)/(t-pt)),volume_usd=g.loc[m,"volume_usd"])); pv,pt=v,t
    return pd.DataFrame(rows)

def tri(rng,a,n): return rng.triangular(a[0],a[1],a[2],n)

def draw(n=200_000, seed=7, fix=None):
    rng=np.random.default_rng(seed); p={k:tri(rng,v,n) for k,v in ASSUMPTIONS.items()}
    p["slip_q"]=np.stack([tri(rng,ASSUMPTIONS["slip"],n) for _ in range(5)],1)
    p["dshock"]=rng.normal(0,DEMAND_SHOCK_Q,(n,4)); p["volmult"]=np.exp(rng.normal(-VOL_OF_VOL**2/2,VOL_OF_VOL,n))
    p["wedge_u"]=rng.random(n); p["z"]=rng.normal(size=(n,4))
    for k,v in (fix or {}).items(): p[k]=np.full(n,v,float)
    return p

def tri_ppf(u,a):
    lo,m,hi=a; f=(m-lo)/(hi-lo); return np.where(u<f,lo+np.sqrt(u*(hi-lo)*(m-lo)),hi-np.sqrt((1-u)*(hi-lo)*(hi-m)))

def fundamentals(p):
    """Quarterly log growth of demand and supply, and the market-wide log rent change they imply."""
    w=RACKS/RACKS.sum(); A,s=p["gw_2027"],p["slip_q"]; n=len(A); dlv=np.empty((n,4)); prev=np.zeros(n)
    for q in range(4):
        plan=A*w[q]; dlv[:,q]=prev+plan*(1-s[:,q+1]); prev=plan*s[:,q+1]
    dlv *= (A / dlv.sum(1))[:,None]  # net annual delivery forecast; lag changes timing, not total
    cap=p["base_gw"][:,None]+(p["perf_per_gw"]*p["ai_share"])[:,None]*np.cumsum(dlv,1)
    lnS=np.log(cap/p["base_gw"][:,None]); dS=np.diff(np.c_[np.zeros(n),lnS],axis=1)
    lnD=np.log(p["base_demand"])+(p["usage_resp"]-1)*np.log(p["efficiency"]); dD=lnD[:,None]/4+p["dshock"]
    return dD,dS,(dD-dS)/p["elasticity"][:,None]

def simulate(sigma, n=200_000, seed=7, fix=None):
    """Quarter-end log rent changes by chip. sigma: annual market-news volatility by chip."""
    p=draw(n,seed,fix); dD,dS,dF=fundamentals(p); res={}
    for c in CHIPS:
        wd=tri_ppf(p["wedge_u"],WEDGE[c])[:,None]*dS/np.maximum(dS.sum(1),1e-9)[:,None]
        news=sigma[c]*p["volmult"][:,None]*np.sqrt(.25)*p["z"]
        res[c]=dict(total=dF+wd+news,fund=dF+wd)
    return p,dD,dS,res

def central(gw=None,base=None,perf=None,bd=None,eff=None,resp=None,el=None,ai=None,wedge=0.0):
    """Closed-form scenario used by the scenario table."""
    gw,base,perf,bd,eff,resp,el,ai=[ASSUMPTIONS[k][1] if x is None else x for k,x in zip(("gw_2027","base_gw","perf_per_gw","base_demand","efficiency","usage_resp","elasticity","ai_share"),(gw,base,perf,bd,eff,resp,el,ai))]
    D=bd*eff**(resp-1); S=1+perf*ai*gw/base
    return dict(tokens=bd*eff**resp,demand=D,supply=S,rent=np.exp(np.log(D/S)/el+wedge)-1)

def coverage(px, h=14, train=30, z=1.2816):
    """Walk-forward test: do 80% ranges built from the previous `train` days contain the rent h days later?"""
    rows=[]
    for c in ["A100","H100","H200","B200"]:
        x=logp(px,c)
        for t in range(train,len(x)-h):
            past=x[t-train:t+1]; mv=abs(x[t+h]-x[t]); s1=hvol(past,1)*np.sqrt(h/365); s7=hvol(past,7)*np.sqrt(h/365)
            rows.append((c,mv<=z*s1,mv<=z*s7,2*z*s1,2*z*s7))
    d=pd.DataFrame(rows,columns=["chip","hit_daily","hit_weekly","width_daily","width_weekly"])
    g=d.groupby("chip",sort=False).agg(["mean"]); g.columns=[a for a,_ in g.columns]; g["tests"]=d.groupby("chip").size(); return g.reset_index()

def cached_growth(paid=52, c0=.28, c1=.85, w=0.0):
    """Growth in compute-bearing input when a cached token costs share w of an uncached one."""
    return paid*((1-c1)+w*c1)/((1-c0)+w*c0)

def ix_load(d="data/inferencex"):
    import glob
    return pd.concat([pd.read_csv(f,comment="#") for f in sorted(glob.glob(f"{d}/*.csv"))])

def ix_at(g, x):
    """Best tokens/s per GPU at P90 speed x per user. NaN outside the speeds the chip was measured at."""
    I,T="P90 Interactivity (tok/s/user)","Throughput/Chip (tok/s)"
    if x<g[I].min() or x>g[I].max(): return np.nan
    fr=[]; m=-1
    for a,b in g.sort_values(I,ascending=False)[[I,T]].values:
        if b>m: fr.append((a,b)); m=b
    fr=np.array(fr[::-1]); return float(np.exp(np.interp(x,fr[:,0],np.log(fr[:,1]))))

def ix_matched(d, speeds=(50,100,150,160,200)):
    return pd.DataFrame([dict(model=m,speed=x,**{h:ix_at(g[g.Hardware==h],x) for h in ("h100","h200","b200","b300")}) for m,g in d.groupby("Model") for x in speeds])
