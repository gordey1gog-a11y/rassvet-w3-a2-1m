"""Compute sealed mechanics and daily sufficient statistics for preregistered bar conditions.
Rule discovery, multiplicity corrections and promotion are handled from compact outputs on the PC.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from market import load,SEAL
from feature_stage import compute
from execution import replay

EXITS=[("E1_g"+str(g),1,g,0) for g in (25,40,60)]+[("E2_flip",2,0,0),("E3_flow",3,0,0)]+[("E4_"+str(h),0,h,0) for h in (1,4,16,64)]+[(f"BE_T{t}_X{x}",4,t,x) for t in (30,50,100,200) for x in (16,20,30,50,100)]
def replay_branches(symbol,b,f,rates,out,mark,legs):
    t=b.index.as_unit("ms").asi8
    op,hi,lo,cl=[b[k].to_numpy(dtype=float) for k in ("open","high","low","close")]
    valid=np.isfinite(np.stack([op,hi,lo,cl])).all(axis=0)&(lo>0)
    if not valid.all(): raise ValueError("invalid native OHLC")
    gaps=np.r_[0,np.cumsum(np.diff(t)!=60000)]
    rt=rates.index.as_unit("ms").asi8
    rr=rates.rate.to_numpy(dtype=float)
    if not np.all(np.diff(rt)>0) or not np.isfinite(rr).all(): raise ValueError("invalid funding ledger")
    # Establish trustworthy epochs from successive actual settlements. Unknown gaps remain missing.
    ix=np.searchsorted(rt,t,side="right")-1
    hours=rates.interval_hours.fillna(rates.index.to_series().diff().dt.total_seconds().div(3600).round()).fillna(8).to_numpy() if "interval_hours" in rates else np.full(len(rt),8.)
    known=np.zeros(len(t),bool); epochs=np.zeros(len(rt),int)
    if len(rt):
        epochs=np.r_[0,np.cumsum(np.diff(rt)>(hours[1:]*3600000+60000))]
        known=(ix>=0)&((t-rt[np.maximum(ix,0)])<=hours[np.maximum(ix,0)]*3600000+60000)
    cov=np.where(known,epochs[np.maximum(ix,0)],-1) if len(rt) else np.full(len(t),-1)
    funding_mark=mark.reindex(rates.index).to_numpy(dtype=float)
    idx=b.index; v=f.volume_z.to_numpy(); flow=f.taker_imbalance.to_numpy(); fz=f.flow_z.to_numpy()
    prior_lo=b.low.shift().rolling(15).min().to_numpy(); prior_hi=b.high.shift().rolling(15).max().to_numpy()
    sweep_lo=f.lo_sweep_15.to_numpy()>0; sweep_hi=f.hi_sweep_15.to_numpy()>0
    reclaim=np.where(sweep_lo&~sweep_hi,1,np.where(sweep_hi&~sweep_lo,-1,0)).astype(np.int8)
    burst=np.where((v>=2)&(fz>=2)&(flow>0),1,np.where((v>=2)&(fz<=-2)&(flow<0),-1,0)).astype(np.int8)
    absorb=reclaim.copy()
    absorb[(f.absorption_z.to_numpy()<2)|~np.isfinite(f.absorption_z.to_numpy())|(flow*reclaim>=0)]=0
    conditions={"H6_vol_flow":burst,"Sweep15_reclaim":reclaim,"Sweep15_absorption":absorb}
    first_q=(idx[0]+pd.DateOffset(months=12)).tz_localize(None).to_period("Q")
    start=first_q.start_time.tz_localize("UTC")
    if start<idx[0]+pd.DateOffset(months=12): start=(first_q+1).start_time.tz_localize("UTC")
    folds=np.asarray(idx.tz_localize(None).to_period("Q").astype(str))
    complete_legs=legs[legs.complete_leg].sort_values("pivot_ts")
    lt=complete_legs.pivot_ts.to_numpy();le=complete_legs.next_pivot_ts.to_numpy(dtype=np.int64);ls=complete_legs.leg_bp.to_numpy(float);ld=complete_legs.side.to_numpy()
    stats=[]; invalid=[]; reasons={1:"fixed",2:"thesis_break",3:"opposite",4:"flow_reversal",5:"stop",6:"seal_clipped"}
    for label,sign in conditions.items():
        pos=np.flatnonzero((sign!=0)&(idx>=start))
        pos=pos[(pos<len(t)-1)]
        thesis=np.where(sign>0,prior_lo,prior_hi)
        if not len(pos): continue
        for exit_id,mode,a,cost_level in EXITS:
            mat=replay(sign,pos,op,hi,lo,cl,t,flow,thesis,mode,a,cost_level,rt,rr,funding_mark,gaps,cov)
            keep=np.isfinite(mat[:,0]); p=pos[keep]; m=mat[keep]
            invalid.append([symbol,label,exit_id,len(pos),int(keep.sum()),int((mat[:,7]==7).sum()),int((mat[:,7]==8).sum()),int((keep&~np.isfinite(mat[:,4])).sum())])
            if not len(p): continue
            df=pd.DataFrame({"coin":symbol,"signal_ts":t[p],"entry_ts":t[p+1]-59999,"exit_ts":m[:,8].astype("int64"),"side":sign[p],"entry_px":op[p+1],"exit_px":m[:,1],"gross_bp":m[:,2],"fees_bp":16.,"funding_bp":m[:,3],"net_bp":m[:,4],"exit_reason":pd.Series(m[:,7]).map(reasons),"mfe_bp":m[:,5],"mae_bp":m[:,6],"fold":folds[p]})
            leg_idx=np.searchsorted(lt,df.entry_ts.to_numpy(),side="right")-1
            li=np.maximum(leg_idx,0)
            if len(lt):
                matched=(leg_idx>=0)&(le[li]>=df.entry_ts.to_numpy())&(ld[li]==df.side.to_numpy())&(ls[li]>0)
                df["capture_pct"]=np.where(matched,100*df.gross_bp/ls[li],np.nan)
            else: df["capture_pct"]=np.nan
            df["holding_min"]=(df.exit_ts-df.entry_ts)/60000
            df["seal_clipped"]=df.exit_reason.eq("seal_clipped")
            df["funding_basis"]="settled_rate_times_last_closed_minute_mark"
            df["exit_config"]=exit_id
            df["calendar_day"]=idx[p].strftime("%Y-%m-%d")
            paired=df.net_bp.notna()
            agg=pd.DataFrame({"day":df.calendar_day,"gross_sum":df.gross_bp.where(paired),
                              "net_sum":df.net_bp,"wins":df.net_bp.gt(0).astype("int64"),
                              "win_bp_sum":df.net_bp.clip(lower=0),"loss_bp_sum":df.net_bp.clip(upper=0),
                              "holding_sum":df.holding_min.where(paired),"capture_sum":df.capture_pct.where(paired),
                              "capture_n":(df.capture_pct.notna()&paired).astype("int64"),
                              "n_gross":np.ones(len(df),dtype="int64"),"n_net":paired.astype("int64")})
            daily_group=agg.groupby("day",as_index=False).sum()
            daily_group["coin"]=symbol; daily_group["situation"]=label; daily_group["exit_id"]=exit_id
            stats.append(daily_group)
            folder=out/"trades"/label;folder.mkdir(parents=True,exist_ok=True)
            df.drop(columns=["calendar_day"]).to_parquet(folder/f"{exit_id}.parquet",index=False,compression="zstd")
    fields="coin situation exit_id day n_gross n_net gross_sum net_sum wins win_bp_sum loss_bp_sum holding_sum capture_sum capture_n".split()
    daily=pd.concat(stats,ignore_index=True)[fields] if stats else pd.DataFrame(columns=fields)
    if len(daily):
        daily["wins"]=daily.wins.astype("int64")
        assert daily.wins.between(0,daily.n_net).all()
    daily.to_parquet(out/"daily.parquet",index=False)
    totals=daily.groupby(["coin","situation","exit_id"],as_index=False)[["n_gross","n_net","gross_sum","net_sum","wins","win_bp_sum","loss_bp_sum","holding_sum","capture_sum","capture_n"]].sum()
    totals.to_csv(out/"totals.csv",index=False)
    pd.DataFrame(invalid,columns="coin situation exit_id eligible closed gap_censored right_censored funding_unvalued".split()).to_csv(out/"coverage.csv",index=False)
def run(symbol):
    source,=[p.parent for p in Path("source").rglob("bars.parquet")]
    out=Path("early")/symbol;out.mkdir(parents=True,exist_ok=True)
    b=pd.read_parquet(source/"bars.parquet")
    rates=pd.read_parquet(source/"settlements.parquet")
    assert b.index.as_unit("ms").asi8.max()<=SEAL
    if len(rates): assert rates.index.as_unit("ms").asi8.max()<=SEAL
    f,_=compute(b,rates)
    # Minute mark closes immediately before each settlement are a reproducible valuation proxy.
    receipts=[]; marks=load(symbol,"markPriceKlines",receipts)
    mark=marks.close.reindex(rates.index,method="ffill",tolerance=pd.Timedelta(minutes=1)) if len(marks) else pd.Series(np.nan,index=rates.index)
    t=pd.read_parquet(source/"turns_bp60.parquet")
    replay_branches(symbol,b,f,rates,out,mark,t)
    seq=t.dropna(subset=["leg_bp"]).sort_values("confirmation_ts")
    j=np.searchsorted(b.index.as_unit("ms").asi8,seq.confirmation_ts.to_numpy())
    valid=(seq.side.to_numpy()==1)&(f.lo_sweep_15.to_numpy()[j]>0)
    if valid.any():
        i=j[np.flatnonzero(valid)[0]]
        fields=["open","high","low","close","volume","taker_buy_volume"]
        trace=b.iloc[max(0,i-15):i+16][fields].join(f[["volume_z","flow_z","taker_imbalance","lo_sweep_15","absorption_z"]])
        trace.to_csv(out/"sweep_trace.csv")
    print("computed predeclared conditions",symbol,flush=True)
if __name__=="__main__": run(sys.argv[1])