"""Mechanical training histograms and fold feature transport for local policy selection."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from market import load,SEAL,SOURCE_COVERAGE
from feature_stage import compute
from finish_catalogue import FactorBank
from clock_features import clock_values
from settled_history import complete_history
from sweep_levels import calculate as sweep_levels
from bar_hypotheses import h6_controls
from packing_common import labels,donor
from raw_prefix import expected as raw_expected
DAY=86400000
MIN=60000
def build_ledger(coin,rates,mark_dir="public_settlements"):
    rt=rates.index.as_unit("ms").asi8
    rr=rates.rate.to_numpy(float)
    assert len(rt)>0 and np.all(np.diff(rt)>0) and rt[-1]<=SEAL and np.isfinite(rr).all()
    path=Path(mark_dir)/(coin+".csv")
    ledger=pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ts","rate","mark"])
    assert ledger.ts.is_unique and ledger.ts.le(SEAL).all()
    exact=ledger.set_index("ts").reindex(rt)
    ok=exact.rate.notna()
    assert np.allclose(exact.loc[ok,"rate"].to_numpy(dtype=float),rr[ok.to_numpy()],rtol=0,atol=1e-10)
    mark=pd.to_numeric(exact.mark,errors="coerce").to_numpy(float)
    exact_ok=np.isfinite(mark)&(mark>0)
    receipts=[]
    raw=load(coin,"markPriceKlines",receipts)
    if len(raw):
        fallback=raw.close.reindex(rates.index,method="ffill",tolerance=pd.Timedelta(minutes=1))
        mark=np.where(exact_ok,mark,fallback.to_numpy(float))
    mark=np.where(np.isfinite(mark)&(mark>0),mark,np.nan)
    hours=rates.interval_hours.fillna(rates.index.to_series().diff().dt.total_seconds().div(3600).round()).fillna(8).to_numpy()
    epochs=np.r_[0,np.cumsum(np.diff(rt)>hours[1:]*3600000+60000)]
    return (rt,rr,mark,hours,epochs),exact_ok,receipts
def folds(coin,b,t,adj,end,out):
    info=[];group=b.index.tz_localize(None).to_period("Q")
    start=t[0]//DAY*DAY;rngkey=int.from_bytes(hashlib.sha256(coin.encode()).digest()[:4],"little")
    sample=(t//MIN+t//DAY)%30==0
    for q in sorted(group.unique()):
        cut=q.start_time.tz_localize("UTC")
        if cut<b.index[0]+pd.DateOffset(months=12):continue
        low=cut.value//1000000;hi=min((q+1).start_time.value//1000000,SEAL+1)
        tr=np.flatnonzero((t+17*MIN<low)&sample);te=np.flatnonzero((t>=low)&(t<hi))
        if not len(tr) or not len(te):continue
        y=[];offsets=[]
        for seed in range(-1,20):
            rng=np.random.default_rng(np.random.SeedSequence([rngkey,q.ordinal,seed+1]))
            offset=(0,0) if seed==-1 else (int(rng.integers(1,(low-start)//DAY)),int(rng.integers(1,(hi-low)//DAY)))
            ids=tr if seed==-1 else donor(t,tr,start,low,offset[0])
            ix=np.maximum(ids,0);y.append(np.where((ids>=0)&(end[ix]<low),adj[ix],np.nan))
            offsets.append(offset)
        dest=out/str(q);dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/"rows.npz",train=tr.astype("int32"),test=te.astype("int32"))
        info.append(dict(q=str(q),train=tr,test=te,y=y,offsets=offsets,ranks=[[] for _ in range(21)],dest=dest))
    return info
def writer_add(writer,file,frame):
    table=pa.Table.from_pandas(frame,preserve_index=False)
    if writer is None:writer=pq.ParquetWriter(file,table.schema,compression="zstd")
    writer.write_table(table)
    return writer
def build(coin):
    src,=[p.parent for p in Path("source").rglob("bars.parquet")]
    registry,=[p.parent for p in Path("legacy").rglob("catalogue_rollcall.csv")]
    out=Path("packed")/coin;out.mkdir(parents=True,exist_ok=True)
    b=pd.read_parquet(src/"bars.parquet");t=b.index.as_unit("ms").asi8
    assert np.all(np.diff(t)>0) and t[-1]<=SEAL
    audits,audit_receipts=raw_expected(coin,registry)
    audit_rows=[]
    rates=complete_history(coin,pd.read_parquet(src/"settlements.parquet"))
    ledger,exact_ok,receipts=build_ledger(coin,rates)
    rt,rr,mark,hours,epochs=ledger
    gross,fund,end=labels(coin,b,t,ledger)
    adj=gross-fund
    b.to_parquet(out/"bars.parquet",compression="zstd");rates.to_parquet(out/"settlements.parquet",compression="zstd")
    np.savez_compressed(out/"valuation.npz",rt=rt,rr=rr,mark=mark,hours=hours,epochs=epochs,exact_mark=exact_ok)
    pd.DataFrame(receipts,columns="coin dataset period rows source sha256".split()).to_csv(out/"mark_receipts.csv",index=False)
    f,_=compute(b,rates)
    f=f.join(sweep_levels(b))
    peers=("BTCUSDT","ETHUSDT","SOLUSDT") if coin in {"BTCUSDT","ETHUSDT","SOLUSDT"} else ("BTCUSDT","ETHUSDT")
    for leader in peers:
        px=b.close if leader==coin else load(leader,"klines",receipts).close
        for period in (1,3,10,15):
            change=px.pct_change(period,fill_method=None).where(px.index.to_series().diff(period).eq(pd.Timedelta(minutes=period)))
            f[f"{leader}_return_{period}"]=(change*10000).reindex(b.index).astype("float32")
    if len(peers)==3:
        others=[f[k+"_return_1"] for k in peers if k!=coin]
        ok=others[0].notna()&others[1].notna()
        f["V2__CROSS_COIN_BREADTH_EX_SELF"]=((others[0].gt(0).astype(float)+others[1].gt(0).astype(float))/2).where(ok).astype("float32")
    bank=FactorBank(src,registry,b,f)
    clocks=clock_values(b.index);at=np.searchsorted(rt,t,side="right")-1;loc=np.maximum(at,0)
    h=rates.interval_hours;delta=rates.rate.diff().where(h.eq(h.shift())&rates.index.to_series().diff().dt.total_seconds().sub(h*3600).abs().le(60))
    clocks["F_1m__DERIV_FUNDING_CHANGE__settlement"]=np.where((at>=0)&(t-rt[loc]<h.to_numpy()[loc]*3600000),delta.to_numpy()[loc],np.nan)
    keys=list(dict.fromkeys([*bank,*clocks]))
    def values(k):return np.asarray(clocks[k],dtype=np.float32) if k in clocks else bank[k].to_numpy(dtype=np.float32)
    info=folds(coin,b,t,adj,end,out)
    matched=[]
    for fold in info:
        te=fold["test"];flow=f.taker_imbalance.to_numpy()[te];z=f.volume_z.to_numpy()[te];fz=f.flow_z.to_numpy()[te]
        burst=np.where((z>=2)&(fz>=2)&(flow>0),1,np.where((z>=2)&(fz<=-2)&(flow<0),-1,0))
        h6_controls(coin,fold["q"],b,f,te,burst,gross,fund,end,fold["dest"])
        file=fold["dest"]/"H6_matched.parquet"
        if file.exists():matched.append(pd.read_parquet(file))
    if matched:pd.concat(matched,ignore_index=True).to_parquet(out/"H6_matched.parquet",index=False,compression="zstd")
    rank_writer=cond_writer=None
    for ordinal,key in enumerate(keys):
        raw=values(key);ranking=[];conditional=[]
        for stamp,expected in audits.items():
            pos=np.searchsorted(t,stamp);assert pos<len(t) and t[pos]==stamp
            value=float(raw[pos]);other=expected.get(key,np.nan)
            audit_rows.append((coin,stamp,key,value,other,bool(key in expected and ((np.isnan(value) and np.isnan(other)) or value==other))))
        for fold in info:
            u=raw[fold["train"]];v=raw[fold["test"]];ok=np.isfinite(u)
            if ok.sum()<10:continue
            th=np.quantile(u[ok],np.arange(1,10)/10)
            bins=np.full(len(u),10,np.uint8);bins[ok]=np.searchsorted(th,u[ok],side="right")
            for nseed,y in enumerate(fold["y"]):
                use=ok&np.isfinite(y)
                if not use.any():continue
                n=np.bincount(bins[use],minlength=10)
                means=np.bincount(bins[use],weights=y[use],minlength=10)/np.maximum(n,1)
                dec=int(np.argmax(np.where(n>0,np.abs(means),-1)))
                best=abs(means[dec]);sg=1 if means[dec]>0 else -1
                fold["ranks"][nseed].append((float(best),ordinal))
                ranking.append((fold["q"],key,nseed-1,int(n[dec]),dec,sg,best))
            ok=np.isfinite(v)&np.isfinite(gross[fold["test"]])&np.isfinite(fund[fold["test"]])
            bins=np.searchsorted(th,v[ok],side="right")
            gi=gross[fold["test"]][ok];ai=adj[fold["test"]][ok]
            def bc(vals=None):return np.bincount(bins,weights=vals,minlength=10)
            ns=bc();gs=bc(gi);ls=bc(ai-16);ss=bc(-ai-16);lw=bc(ai>16);sw=bc(ai< -16)
            for k in range(10):conditional.append((fold["q"],key,k,int(ns[k]),gs[k],ls[k],ss[k],int(lw[k]),int(sw[k]),float(th[k-1]) if k>0 else None,float(th[k]) if k<9 else None))
        if ranking:
            rank_writer=writer_add(rank_writer,out/"train_rank.parquet",pd.DataFrame(ranking,columns="fold feature seed n decile side absolute_training_mean".split()))
        if conditional:
            cond_writer=writer_add(cond_writer,out/"conditional_oos.parquet",pd.DataFrame(conditional,columns="fold feature decile n gross_long net_long net_short wins_long wins_short lower upper".split()))
    pd.DataFrame(audit_rows,columns="coin signal_ts feature full_value prefix_value exact_match".split()).to_parquet(out/"joint_prefix.parquet",index=False)
    pd.DataFrame(audit_receipts,columns="coin dataset period rows source sha256".split()).to_csv(out/"raw_prefix_receipts.csv",index=False)
    if rank_writer:rank_writer.close()
    if cond_writer:cond_writer.close()
    need={}
    for fold in info:
        kept=set()
        for seed,choices in enumerate(fold["ranks"]):
            kept.update(i for _,i in sorted(choices,key=lambda a:(-a[0],a[1]))[:12 if seed==0 else 3])
        fold["keep"]=sorted(kept)
        for i in kept:need.setdefault(i,[]).append(fold)
        (fold["dest"]/"manifest.json").write_text(json.dumps({"keys":[keys[i] for i in fold["keep"]],"offsets":fold["offsets"],"all_observed_features":len(fold["ranks"][0])}))
    # Raw float32 preserves local fold ranking and tree/SHAP fits when new native factors join.
    for i,targets in need.items():
        raw=values(keys[i])
        for fold in targets:
            sub=fold["dest"]/"shortlist";sub.mkdir(exist_ok=True)
            np.savez_compressed(sub/(str(i)+".npz"),train=raw[fold["train"]],test=raw[fold["test"]])
    keep=[key for key in f if key in {"taker_imbalance","volume_z","flow_z","absorption_z","lo_sweep_15","hi_sweep_15","return_15_bp","quote_turnover","atr_bp","settled_rate_bp"}]
    keep+=list(f.filter(regex="_reclaim_(depth_bp|bars)$|USDT_return_|^V2__CROSS_COIN_BREADTH_EX_SELF$").columns)
    f[keep].to_parquet(out/"reference_features.parquet",compression="zstd")
    records=[]
    for key,counts in SOURCE_COVERAGE.items():
        fields=key.split("/")
        if len(fields)<7:continue
        kind,symbol=fields[4:6]
        prefix=symbol+("-fundingRate-" if kind=="fundingRate" else "-1m-")
        period=fields[-1].removeprefix(prefix).removesuffix(".zip")
        records.append([symbol,kind,period,*counts])
    pd.DataFrame(records,columns="coin dataset period rows valid first_ts last_ts sha256".split()).to_csv(out/"physical_coverage.csv",index=False)
    (out/"dictionary.json").write_text(json.dumps(keys))
    print(coin,len(keys),len(info),"packed",flush=True)
if __name__=="__main__":build(sys.argv[1])
