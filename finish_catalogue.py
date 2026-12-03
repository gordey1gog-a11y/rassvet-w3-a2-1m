"""Provide a column-at-a-time factor bank keyed by actual bar close, then fingerprint every turn."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fingerprints import fingerprints
from feature_stage import compute
from market import SEAL

class FactorBank:
    def __init__(self,source,catalog,b,compact):
        self.base=compact;self.index=b.index;self.ids=self.index.as_unit("ms").asi8
        self.parts={};self.offsets={}
        for p in catalog.glob("index_*.parquet"):
            block=p.stem.split("_")[1]
            t=pd.read_parquet(p).close_time.to_numpy(np.int64)
            ix=np.searchsorted(self.ids,t)
            assert np.array_equal(self.ids[ix],t)
            self.offsets[block]=ix
        for p in sorted((catalog/"values").glob("*/*.parquet")):
            block,col=p.stem.split("__",1)
            self.parts.setdefault(col,[]).append((block,p))
        self.keys=list(compact)+sorted(self.parts)
        if len(set(self.keys))!=len(self.keys):raise ValueError("Duplicate factor key")
    def __len__(self):return len(self.index)
    def __iter__(self):return iter(self.keys)
    def __getitem__(self,key):
        if key in self.base:return self.base[key]
        arr=np.full(len(self.index),np.nan,np.float32)
        for block,p in self.parts[key]:
            a=pd.read_parquet(p,columns=["value"]).value.to_numpy(np.float32)
            arr[self.offsets[block]]=a
        return pd.Series(arr,index=self.index)

def run(symbol):
    source,=[p.parent for p in Path("source").rglob("bars.parquet")]
    catalog=Path("catalog")/symbol;out=Path("fingerprint")/symbol
    out.mkdir(parents=True,exist_ok=True)
    b=pd.read_parquet(source/"bars.parquet");rates=pd.read_parquet(source/"settlements.parquet")
    compact,_=compute(b,rates)
    # The physical minute index and canonical corrected bank define t,t-1,t-3,t-10,t-30 lookups.
    compact.to_parquet(out/"compact_bank.parquet",compression="zstd")
    rng=np.random.default_rng(sum(symbol.encode())+20261203)
    audits=[]
    for j in np.sort(rng.choice(len(b),2,replace=False)):
        q,_=compute(b.iloc[:j+1],rates[rates.index<=b.index[j]])
        for key in q:
            a=compact[key].iat[j];v=q[key].iat[-1];audits.append((symbol,int(b.index[j].value//1000000),key,float(a),float(v),bool((pd.isna(a) and pd.isna(v)) or a==v)))
    pd.DataFrame(audits,columns="coin signal_ts feature_id full_value prefix_value exact_match".split()).to_parquet(out/"compact_prefix_audit.parquet",index=False)
    bank=FactorBank(source,catalog,b,compact)
    fingerprints(symbol,source,out,bank)
    hours=[]
    for path in source.glob("turns_*.parquet"):
        name=path.stem.split("_",1)[1]
        df=pd.read_parquet(path,columns=["pivot_ts","confirmation_ts","leg_bp","complete_leg"])
        for event in ("pivot_ts","confirmation_ts"):
            dt=pd.to_datetime(df[event],unit="ms",utc=True)
            freq=df.groupby([dt.dt.year,dt.dt.hour]).size()
            for (year,hour),n in freq.items():hours.append([symbol,name,event,year,hour,n])
    pd.DataFrame(hours,columns="coin threshold timestamp_type year utc_hour turns".split()).to_csv(out/"turn_hours.csv",index=False)
    manifest={"input_coin":symbol,"timestamps":"Binance physical close UTC ms","reference_windows":[1,3,10,30],"lookup":"For each event and control, look up all raw feature columns at the event and the preceding N exact minute closes by timestamp. Missing timestamps stay missing. Raw catalogue values use the corresponding index_BLOCK parquet. Controls carry their draw count.","seed_policy":"sha256(symbol+threshold+20261203)","fields":bank.keys}
    (out/"lookup.json").write_text(json.dumps(manifest))
    print("fingerprinted",symbol,len(bank.keys),len(b),flush=True)
if __name__=="__main__":run(sys.argv[1])