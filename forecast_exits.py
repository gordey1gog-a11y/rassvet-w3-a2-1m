"""Frozen H1 targets fitted before each quarter from completed prior 16-minute favourable excursions."""
from pathlib import Path
import numpy as np
import pandas as pd
from execution import replay
from market import SEAL
def evaluate(coin,b,f,ledger,out):
    t=b.index.as_unit("ms").asi8
    flow=f.taker_imbalance.to_numpy();z=f.volume_z.to_numpy();fz=f.flow_z.to_numpy()
    lo=f.lo_sweep_15.to_numpy()>0;hi=f.hi_sweep_15.to_numpy()>0
    sweep=np.where(lo&~hi,1,np.where(hi&~lo,-1,0))
    signals={"H6_vol_flow":np.where((z>=2)&(fz>=2)&(flow>0),1,np.where((z>=2)&(fz<=-2)&(flow<0),-1,0)),
             "Sweep15_reclaim":sweep,"Sweep15_absorption":np.where((f.absorption_z.to_numpy()>=2)&(flow*sweep<0),sweep,0)}
    op,h,l,cl=[b[k].to_numpy(float) for k in ("open","high","low","close")]
    # At index i, extremes cover entry i+1 through i+16. The final row eligibility
    # check prevents crossing a missing bar or including a still-open training outcome.
    highest=pd.Series(h).rolling(16).max().shift(-16).to_numpy()
    lowest=pd.Series(l).rolling(16).min().shift(-16).to_numpy()
    entry=np.r_[op[1:],np.nan];next16=np.r_[t[16:],np.full(16,-1,dtype=np.int64)]
    contiguous=(next16-t==16*60000)
    gap=np.r_[0,np.cumsum(np.diff(t)!=60000)];thesis=np.full(len(t),np.nan)
    rt,rr,mark,hours,epochs=ledger;folds=b.index.tz_localize(None).to_period("Q")
    tables=[];train_rows=[]
    for policy,signal in signals.items():
        signal=signal.astype(np.int8)
        m=np.where(signal>0,10000*(highest/entry-1),10000*(1-lowest/entry))
        for q in sorted(folds.unique()):
            cut=q.start_time.tz_localize("UTC")
            if cut<b.index[0]+pd.DateOffset(months=12):continue
            for side in (-1,1):
                prior=(signal==side)&contiguous&np.isfinite(m)&(next16<cut.value//1000000)
                pos=np.flatnonzero((folds==q)&(signal==side)&(t<SEAL))
                if not len(pos) or not prior.any():continue
                forecast=float(np.median(m[prior]));limit=.9*forecast
                train_rows.append((coin,str(q),policy,side,int(prior.sum()),forecast,limit))
                for label,target in (("H1_forecast90",limit),("H1_fixed30",30.)):
                    if target<=0:continue
                    a=replay(signal,pos,op,h,l,cl,t,flow,thesis,5,target,30.,rt,rr,mark,gap,epochs,hours)
                    ok=np.isfinite(a[:,0]);i=pos[ok];v=a[ok]
                    if not len(i):continue
                    df=pd.DataFrame({"coin":coin,"fold":str(q),"situation":policy,"exit":label,"signal_ts":t[i],"entry_ts":t[i+1]-59999,"exit_ts":v[:,8].astype("int64"),"side":side,"entry_px":op[i+1],"exit_px":v[:,1],"gross_bp":v[:,2],"fees_bp":16.,"funding_bp":v[:,3],"net_bp":v[:,4],"mfe_bp":v[:,5],"mae_bp":v[:,6],"exit_reason":pd.Series(v[:,7]).map({1:"64_bar_cap",6:"seal_clipped",9:"intrabar_stop",10:"intrabar_target",11:"opening_gap_stop",12:"opening_gap_target"}),"target_bp":target,"stop_bp":30.})
                    dest=out/"forecast_trades"/policy/label;dest.mkdir(parents=True,exist_ok=True)
                    df.to_parquet(dest/f"{q}_{side}.parquet",index=False,compression="zstd")
                    d=df[df.net_bp.notna()].copy();d["day"]=d.signal_ts//86400000
                    d["wins"]=d.net_bp.gt(0);d["holding_min"]=(d.exit_ts-d.entry_ts)/60000
                    g=d.groupby("day",as_index=False).agg(n=("net_bp","size"),gross=("gross_bp","sum"),net=("net_bp","sum"),wins=("wins","sum"),holding=("holding_min","sum"))
                    g["fold"]=str(q);g["coin"]=coin;g["situation"]=policy;g["exit"]=label;g["side"]=side;tables.append(g)
    if tables:pd.concat(tables,ignore_index=True).to_parquet(out/"H1_daily.parquet",index=False)
    pd.DataFrame(train_rows,columns="coin fold situation side training_events forecast_median_mfe_bp target_bp".split()).to_csv(out/"H1_frozen_targets.csv",index=False)
