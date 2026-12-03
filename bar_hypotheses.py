"""Frozen bar definitions and matched controls. Pivot records are never consulted."""
import hashlib
import numpy as np
import pandas as pd
def pullbacks(b):
    # A twelve-minute impulse ending three minutes ago, followed by a three-minute pullback.
    close=b.close;index=b.index
    adjacent=index.to_series().diff(15)==pd.Timedelta(minutes=15)
    imp=close.shift(3)/close.shift(15)-1
    pull=close/close.shift(3)-1
    speed=pull.abs()/3/(imp.abs()/12).where(imp!=0)
    q=b.quote_volume
    volratio=q.rolling(3).mean()/q.shift(3).rolling(12).mean().where(lambda v:v>0)
    valid=adjacent&(imp*pull<0)&(pull.abs()<imp.abs())&(imp.abs()>=.0016)
    side=np.sign(imp)
    slow=side.where(valid&(speed<1)&(volratio<1),0)
    fast=side.where(valid&(speed>1),0)
    out={}
    for name,val in (("slow_low",slow),("fast",fast)):
        # Evaluate the condition on every qualifying decision bar.
        out["H2_"+name+"_onset"]=val.to_numpy(np.int8)
        previous=val.shift(1)
        bounce=previous*(close/close.shift()-1)>0
        out["H2_"+name+"_bounce"]=previous.where(bounce&index.to_series().diff().eq(pd.Timedelta(minutes=1)),0).fillna(0).to_numpy(np.int8)
    return out
def h6_controls(symbol,q,b,f,test,actions,gross,fund,end,fold):
    op=b.open.to_numpy();high=b.high.to_numpy();low=b.low.to_numpy();n=len(b)
    rows=[]
    # Control distribution is reweighted to identical event counts in each hour/side.
    calendar=b.index[test].month.to_numpy()*24+b.index[test].hour.to_numpy()
    flow=f.taker_imbalance.to_numpy()[test]
    eligible=np.isfinite(gross[test])&np.isfinite(fund[test])
    key=int.from_bytes(hashlib.sha256((symbol+str(q)+"H6control").encode()).digest()[:8],"big")
    rng=np.random.default_rng(key)
    for bucket in np.unique(calendar):
        for side in (-1,1):
            eidx=np.flatnonzero((calendar==bucket)&eligible&(actions==side))
            if not len(eidx):continue
            base=np.flatnonzero((calendar==bucket)&eligible&(actions==0)&(np.sign(flow)==side))
            if not len(base):continue
            ci=rng.choice(base,size=len(eidx),replace=len(base)<len(eidx))
            for cohort,chosen in (("event",eidx),("matched_ordinary",ci)):
                pos=test[chosen];ent=pos+1;price=op[ent]
                move=gross[pos]*side;pay=fund[pos]*side;net=move-pay-16
                extreme=price.copy()
                for lag in range(16):
                    j=np.minimum(ent+lag,n-1)
                    extreme=np.maximum(extreme,high[j]) if side>0 else np.minimum(extreme,low[j])
                mfe=side*(extreme/price-1)*10000
                stamp=b.index[pos].normalize()
                frame=pd.DataFrame({"n":1,"gross_bp_sum":move,"net_bp_sum":net,"gross_over_16":move>16,"absolute_close_move_over_16":np.abs(move)>16,"net_over_0":net>0,"mfe_over_16":mfe>16},index=stamp)
                daily=frame.groupby(level=0).sum().reset_index()
                daily.columns=["day","n","gross_bp_sum","net_bp_sum","gross_over_16","absolute_close_move_over_16","net_over_0","mfe_over_16"]
                daily["side"]=side;daily["cohort"]=cohort;daily["coin"]=symbol;daily["quarter"]=str(q);daily["hour"]=bucket%24
                rows.append(daily)
    if rows:pd.concat(rows,ignore_index=True).to_parquet(fold/"H6_matched.parquet",index=False,compression="zstd")
