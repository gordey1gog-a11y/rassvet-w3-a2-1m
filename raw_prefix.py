"""Rebuild two audit rows per symbol after truncating each native input before every join."""
from pathlib import Path
import numpy as np
import pandas as pd
import study_fast
import study_features
from market import load,SEAL
from feature_stage import compute
from clock_features import clock_values
from settled_history import complete_history
from sweep_levels import calculate
def expected(coin,registry):
    anchors=pd.read_parquet(registry/"prefix_audit.parquet",columns=["signal_ts"]).signal_ts.unique()
    if len(anchors)!=2:raise ValueError("Expected two independent anchors per discovery symbol")
    receipts=[];result={}
    raw=load(coin,"klines",receipts)
    rates=load(coin,"fundingRate",receipts)
    marks=load(coin,"markPriceKlines",receipts);indices=load(coin,"indexPriceKlines",receipts)
    rates=complete_history(coin,rates)
    assert rates.index.is_unique
    peers=("BTCUSDT","ETHUSDT","SOLUSDT") if coin in {"BTCUSDT","ETHUSDT","SOLUSDT"} else ("BTCUSDT","ETHUSDT")
    peer={key:(raw.close if key==coin else load(key,"klines",receipts).close) for key in peers}
    env=study_fast.feature_frame.__globals__["_segment"].__globals__
    for ts in sorted(anchors):
        cut=pd.Timestamp(int(ts),unit="ms",tz="UTC")
        p=raw.loc[:cut].copy();r=rates.loc[:cut].copy()
        assert p.index[-1]==cut and (r.empty or r.index.max()<=cut)
        market,_=compute(p,r)
        vals=market.iloc[-1].to_dict();del market
        vals.update(calculate(p).iloc[-1].to_dict())
        ends={}
        context={}
        for key,all_values in peer.items():
            px=all_values.loc[:cut];context[key[:3].lower()]=px.set_axis(px.index+pd.Timedelta(milliseconds=1))
            for n in (1,3,10,15):
                prev=cut-pd.Timedelta(minutes=n)
                current=px.get(cut,np.nan);past=px.get(prev,np.nan)
                # Full feature requires exactly n successive row positions as well as a matching elapsed time.
                move=(current/past-1)*10000 if len(px)>=n+1 and px.index[-1]==cut and px.index[-n-1]==prev else np.nan
                vals[f"{key}_return_{n}"]=move
                if n==1:ends[key]=move
        if len(peers)==3:
            pair=[v for k,v in ends.items() if k!=coin]
            vals["V2__CROSS_COIN_BREADTH_EX_SELF"]=sum(v>0 for v in pair)/2 if np.isfinite(pair).all() else np.nan
        p["mark_price"]=marks.loc[:cut].close.reindex(p.index) if len(marks) else np.nan
        p["index_price"]=indices.loc[:cut].close.reindex(p.index) if len(indices) else np.nan
        p["funding_rate"]=np.nan;p["funding_change"]=np.nan
        if len(r):
            events=r.index.as_unit("ms").asi8
            at=np.searchsorted(events,p.index.as_unit("ms").asi8,side="right")-1;loc=np.maximum(at,0)
            h=r.interval_hours;fresh=(at>=0)&(p.index.as_unit("ms").asi8-events[loc]<h.to_numpy()[loc]*3600000)
            p["funding_rate"]=np.where(fresh,r.rate.to_numpy()[loc],np.nan)
            diff=r.rate.diff().where(h.eq(h.shift())&r.index.to_series().diff().dt.total_seconds().sub(h*3600).abs().le(60))
            p["funding_change"]=np.where(fresh,diff.to_numpy()[loc],np.nan)
        p=p.loc[p[list(study_features.REQUIRED)].notna().all(axis=1)]
        p.index=p.index+pd.Timedelta(milliseconds=1)
        groups=study_features._groups(p,"1m");part=p.iloc[np.flatnonzero(groups==groups[-1])]
        legacy,_=env["_segment"](part,"1m",context,p.index[-1:])
        vals.update(legacy.iloc[-1].to_dict())
        last=part.iloc[-30:]
        vals["F_1m__CVD__trailing30_base"]=(2*last.taker_buy_volume-last.volume).sum() if len(last)==30 else np.nan
        vals.update({k:v[0] for k,v in clock_values(pd.DatetimeIndex([cut])).items()})
        result[int(ts)]={k:float(np.float32(v)) if pd.notna(v) else np.nan for k,v in vals.items()}
    return result,receipts
