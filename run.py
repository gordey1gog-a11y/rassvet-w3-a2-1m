import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from market import load,SEAL
from feature_stage import compute
from turns import get_turns

def save_rollcall(f,symbol,folder):
    rows=[]
    for year,g in f.groupby(f.index.year):
        for family in dict.fromkeys(c.split("__")[0] for c in f):
            columns=[c for c in g if c.split("__")[0]==family]
            valid=g[columns].notna().any(axis=1)
            iv=g.index[valid].as_unit("ms").asi8
            rows.append([symbol,family,year,len(iv),valid.mean(),iv[0] if len(iv) else None,iv[-1] if len(iv) else None,"OK" if valid.all() else ("PARTIAL" if len(iv) else "EMPTY")])
    pd.DataFrame(rows,columns="coin family year rows_available share_non_null first_ts last_ts status".split()).to_csv(folder/"rollcall.csv",index=False)

def process(symbol):
    if not symbol.isalnum() or not symbol.endswith("USDT"): raise ValueError("invalid coin")
    target=Path("out")/symbol
    target.mkdir(parents=True,exist_ok=True)
    records=[]
    b=load(symbol,"klines",records)
    if b.empty: raise ValueError("zero eligible minute archives")
    rates=load(symbol,"fundingRate",records)
    x=pd.concat([pd.read_csv("november.csv"),pd.read_csv("november_added.csv")],ignore_index=True) if Path("november_added.csv").exists() else pd.read_csv("november.csv")
    x=x[(x.symbol==symbol)&(x.status=="OK")]
    assert x.fundingTime.le(SEAL).all()
    if len(x):
        add=x.set_index(pd.to_datetime(x.fundingTime,unit="ms",utc=True)).fundingRate.rename("rate")
        rates=pd.concat([rates,add.to_frame()]).sort_index()
    if rates.index.duplicated().any(): raise ValueError("duplicate funding event")
    rates.to_parquet(target/"settlements.parquet")
    pd.DataFrame(records,columns="coin dataset period rows source sha256".split()).to_csv(target/"receipts.csv",index=False)
    print("sealed inputs",symbol,len(b),len(rates),flush=True)
    f,atr=compute(b,rates)
    save_rollcall(f,symbol,target)
    f.to_parquet(target/"features.parquet",compression="zstd")
    b[["open","high","low","close","volume","quote_volume","trades","taker_buy_volume"]].to_parquet(target/"bars.parquet",compression="zstd")
    stats=[]
    for name,turn,j in get_turns(b,symbol,atr):
        turn.to_parquet(target/f"turns_{name}.parquet",index=False,compression="zstd")
        for year,g in turn.groupby(pd.to_datetime(turn.pivot_ts,unit="ms",utc=True).dt.year):
            k=g[g.complete_leg]; denom=b[b.index.year==year].index.normalize().nunique()
            stats.append({"coin":symbol,"year":year,"threshold":name,"turns":len(g),"observed_days":denom,"turns_per_observed_day":len(g)/denom,"complete_legs":len(k),**{field+"_"+str(p):k[field].quantile(p) for field in ("leg_bp","duration_min","max_pullback_bp") for p in (.1,.5,.9)}})
    pd.DataFrame(stats).to_csv(target/"turn_statistics.csv",index=False)
    print("roll-call and confirmed turns saved",symbol,len(f),flush=True)
if __name__=="__main__": process(sys.argv[1])