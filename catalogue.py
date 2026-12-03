"""Run the pinned prior feature definitions on all closed bars, preserving gap boundaries.
Stream variant coverage and representative raw values without allocating a dense all-ID frame.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import study_features
import study_fast
from market import load,SEAL

def calculate(symbol,source):
    out=Path("catalog")/symbol
    out.mkdir(parents=True,exist_ok=True)
    b=pd.read_parquet(source/"bars.parquet")
    assert b.index.as_unit("ms").asi8.max()<=SEAL
    rates=pd.read_parquet(source/"settlements.parquet")
    b["funding_rate"]=np.nan
    if len(rates):
        previous=rates.index.get_indexer(b.index,method="pad")
        rows=np.maximum(previous,0)
        age=b.index.as_unit("ms").asi8-rates.index.as_unit("ms").asi8[rows]
        # Only the interval already published with the previous settlement is observable.
        interval=rates.interval_hours.to_numpy(dtype=float)[rows]*3600000
        b["funding_rate"]=np.where((previous>=0)&(age>=0)&(age<interval),rates.rate.to_numpy()[rows],np.nan)
    receipts=[]
    for kind,name in (("markPriceKlines","mark_price"),("indexPriceKlines","index_price")):
        x=load(symbol,kind,receipts)
        b[name]=x.close.reindex(b.index) if len(x) else np.nan
    b["taker_buy_quote"]=np.nan  # later replaced from the immutable kline archive if present
    # The source artifact has only base taker volume. Recover taker quote from original klines.
    raw=load(symbol,"klines",receipts)
    b["taker_buy_quote"]=raw.taker_buy_quote.reindex(b.index)
    del raw
    context={}
    for leader in ("BTCUSDT","ETHUSDT"):
        if leader==symbol: series=b.close.copy()
        else: series=load(leader,"klines",receipts).close
        series.index=series.index+pd.Timedelta(milliseconds=1)
        context[leader[:3].lower()]=series
    b=b.loc[b[list(study_features.REQUIRED)].notna().all(axis=1)]
    b.index=b.index+pd.Timedelta(milliseconds=1)
    # This boundary is used only inside the legacy calendar implementation. All native joins
    # above used the physical close. No native observation from the extra millisecond is visible.
    f=study_fast.feature_frame
    env=f.__globals__["_segment"].__globals__
    old=env["_Output"]
    required=set(Path("registry_ids.txt").read_text(encoding="utf-8-sig").splitlines())
    stats=[]; variant_rows=[]; checks=[]; group_id=0
    import hashlib
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:8],"big"))
    chosen=set(b.index[rng.choice(len(b),min(2,len(b)),replace=False)])
    expected={ts:{} for ts in chosen}
    class StreamingOutput(old):
        def __init__(self,tf,index,sampled):
            super().__init__(tf,index,sampled)
            self.families={}; self.first={}; self.selected={}; self.cols={}
        def add(self,family,params,value,ref=None,note=None):
            key=f"F_1m__{family}__{params}"
            source_id=key
            if source_id in self.meta: raise ValueError(f"duplicate catalogue source {source_id}")
            self.meta[source_id]={"family":family,"definition_ref":ref or "F-"+family.replace("_","-")}
            if not isinstance(value,pd.Series): value=pd.Series(value,index=self.index)
            if family=="CVD":
                d=(2*block.taker_buy_volume-block.volume)
                value=d.rolling(30,min_periods=30).sum()
                key="F_1m__CVD__trailing30_base"
            # The pinned swing-state emits the projected line from its two most recent
            # confirmed lows. Keep every threshold and independently recompute the prefixes.
            a=value.reindex(self.sampled).to_numpy(dtype=np.float32,na_value=np.nan,copy=True)
            valid=np.isfinite(a); a[~valid]=np.nan
            for ts,ix in audit_positions: expected[ts][source_id]=float(a[ix])
            if family not in self.families:
                self.families[family]=np.packbits(valid); self.first[family]=key
            else: self.families[family]|=np.packbits(valid)
            # Retain every defined variant with physical data as a compressed column.
            # Persist by column and contiguous history block to bound peak allocations.
            if valid.any():
                dest=out/"values"/family
                dest.mkdir(parents=True,exist_ok=True)
                name=dest/f"{group_id:04d}__{key}.parquet"
                pq.write_table(pa.table({"value":a}),name,compression="zstd",use_dictionary=False,row_group_size=65536)
            for y,mask in year_masks:
                z=valid[mask]; ti=actual[mask][z]
                variant_rows.append((symbol,group_id,family,key,y,len(z),int(z.sum()),int(ti[0]) if len(ti) else None,int(ti[-1]) if len(ti) else None))
    env["_Output"]=StreamingOutput
    try:
        for group_id,(_,block) in enumerate(b.groupby(study_features._groups(b,"1m"),sort=False)):
            actual=(block.index-pd.Timedelta(milliseconds=1)).as_unit("ms").asi8
            years=(block.index-pd.Timedelta(milliseconds=1)).year
            year_masks=[(int(y),years==y) for y in np.unique(years)]
            audit_positions=[(ts,block.index.get_loc(ts)) for ts in chosen if ts in block.index]
            pq.write_table(pa.table({"close_time":actual}),out/f"index_{group_id:04d}.parquet",compression="zstd")
            profiles=[]
            class Collect(StreamingOutput):
                def __init__(self,*args):
                    super().__init__(*args); profiles.append(self)
            env["_Output"]=Collect
            env["_segment"](block,"1m",context,block.index)
            absent=required-set(profiles[0].meta)
            if absent: raise ValueError(f"Missing registry IDs: {sorted(absent)[:10]}")
            env["_Output"]=old
            for ts,ix in audit_positions:
                prefix=block.iloc[:ix+1].copy()
                ctx={key:value.loc[:ts] for key,value in context.items()}
                check,_=env["_segment"](prefix,"1m",ctx,pd.DatetimeIndex([ts]))
                for key,ex in expected[ts].items():
                    if "__CVD__" in key:
                        rb=prefix.iloc[-30:]
                        val=np.float32((2*rb.taker_buy_volume-rb.volume).sum()) if len(rb)==30 else np.nan
                    else: val=float(check[key].iloc[0])
                    checks.append((symbol,int((ts-pd.Timedelta(milliseconds=1)).value//1000000),key,ex,val,bool((np.isnan(ex) and np.isnan(val)) or ex==val)))
            for family,packed in profiles[0].families.items():
                valid=np.unpackbits(packed,count=len(actual)).astype(bool)
                for year,mask in year_masks:
                    times=actual[mask&valid]
                    stats.append((symbol,year,family,int(mask.sum()),len(times),int(times[0]) if len(times) else None,int(times[-1]) if len(times) else None))
            print("catalogue block",group_id,len(block),len(profiles[0].families),flush=True)
    finally: env["_Output"]=old
    cols="coin year family bar_count rows_available first_ts last_ts".split()
    q=pd.DataFrame(stats,columns=cols).groupby(cols[:3],as_index=False).agg(bar_count=("bar_count","sum"),rows_available=("rows_available","sum"),first_ts=("first_ts","min"),last_ts=("last_ts","max"))
    q["share_non_null"]=q.rows_available/q.bar_count
    q["status"]=np.select([q.rows_available==0,q.rows_available==q.bar_count],["EMPTY","OK"],default="PARTIAL")
    q.to_csv(out/"catalogue_rollcall.csv",index=False)
    pd.DataFrame(variant_rows,columns="coin block family feature_id year bar_count rows_available first_ts last_ts".split()).to_parquet(out/"catalogue_variants.parquet",index=False)
    pd.DataFrame(checks,columns="coin signal_ts feature_id full_value prefix_value exact_match".split()).to_parquet(out/"prefix_audit.parquet",index=False)
    pd.DataFrame(receipts,columns="coin dataset period rows source sha256".split()).to_csv(out/"native_receipts.csv",index=False)
if __name__=="__main__":
    symbol=sys.argv[1]
    matches=list(Path("source").rglob("bars.parquet"))
    if len(matches)!=1: raise ValueError(f"Expected one checked-out coin artifact, got {len(matches)}")
    calculate(symbol,matches[0].parent)