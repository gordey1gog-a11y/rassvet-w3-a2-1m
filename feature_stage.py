"""Compact feature set for the initial situation search."""
import numpy as np
import pandas as pd
from factors import shared_factors

def compute(b, rates):
    i=b.index
    c,o,h,l,v,q=(b[k] for k in ("close","open","high","low","volume","quote_volume"))
    rate=rates.rate if len(rates) else None
    f=shared_factors(b,settlements=rate).astype("float32")
    def put(k,x): f[k]=x.astype("float32")
    gap=i.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum()
    first=gap.groupby(gap).cumcount()
    ret=c.pct_change(fill_method=None).where(first>=1)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1,skipna=False)
    atr=tr.rolling(14).mean().where(first>=14)
    put("atr_bp",atr/c*10000)
    put("return_1_bp",ret*10000)
    buy=b.taker_buy_volume
    delta=2*buy-v
    put("taker_imbalance",delta/v.where(v>0))
    put("quote_turnover",q)
    put("impact_bp_per_million",(c/o-1).abs()*1e10/q.where(q>0))
    for k in (3,10,15,30):
        put(f"return_{k}_bp",(c/c.shift(k)-1).where(first>=k)*10000)
        put(f"flow_{k}",(delta.rolling(k).sum()/v.rolling(k).sum().replace(0,np.nan)).where(first>=k-1))
    for key,s in (("volume",np.log1p(q)),("flow",delta),("absorption",np.log1p(q)-np.log1p((c/o-1).abs()*10000)),("trades",np.log1p(b.trades))):
        past=s.rolling("30D",closed="left",min_periods=1440)
        put(key+"_z",((s-past.mean())/past.std().replace(0,np.nan)).where(i>=i[0]+pd.Timedelta(days=30)))
    for k in (15,60,240):
        top=h.shift().rolling(k).max().where(first>=k)
        bot=l.shift().rolling(k).min().where(first>=k)
        put(f"lo_sweep_{k}",((bot/l-1)*10000).where((l<bot)&(c>=bot),0).where(bot.notna()&l.notna()&c.notna()))
        put(f"hi_sweep_{k}",((h/top-1)*10000).where((h>top)&(c<=top),0).where(top.notna()&h.notna()&c.notna()))
        put(f"range_loc_{k}",(c-bot)/(top-bot).replace(0,np.nan))
        labels=i.ceil(f"{k}min")
        bars=b.groupby(labels).agg(op=("open","first"),cl=("close","last"),n=("close","count"),opens=("open","count"))
        r=(bars.cl/bars.op-1).where(bars.n.eq(k)&bars.opens.eq(k))*10000
        r.index-=pd.Timedelta(milliseconds=1)
        put(f"closed_{k}min_bp",r.reindex(i,method="ffill",tolerance=pd.Timedelta(minutes=k)))
    for lab,per in (("day","D"),("week","W-SUN"),("month","M"),("year","Y")):
        period=i.tz_localize(None).to_period(per)
        for side,s in (("high",h),("low",l)):
            groups=s.groupby(period)
            levels=groups.max() if side=="high" else groups.min()
            expected=((levels.index+1).start_time-levels.index.start_time)//pd.Timedelta(minutes=1)
            levels=levels.where(groups.count()==expected)
            prior=pd.Series((period-1).map(levels),index=i)
            put(f"prior_{lab}_{side}_bp",(c/prior-1)*10000)
    if rate is not None:
        last=rate.reindex(i,method="ffill")
        stamped=pd.Series(rate.index,index=rate.index).reindex(i,method="ffill")
        cadence=rates.get("interval_hours",pd.Series(index=rate.index,dtype=float)).fillna(rate.index.to_series().diff().dt.total_seconds().div(3600).round()).reindex(i,method="ffill")
        fresh=(pd.Series(i,index=i)-stamped).dt.total_seconds().le(cadence*3600+1)
        put("settled_rate_bp",last.where(fresh)*10000)
    return f,atr