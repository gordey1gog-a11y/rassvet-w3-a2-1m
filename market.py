"""UTC archive discovery and immutable checksum-verified minute input."""
import calendar
import hashlib
import re
import tempfile
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import requests

SEAL=1763164799999
BUCKET="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE="https://data.binance.vision/"
SESSION=requests.Session()
FIELDS=["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_volume","taker_buy_quote","ignore"]

def period_of(key):
    m=re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$",key)
    if not m: return None
    p=m[1]
    return p if p<"2025-11" or "2025-11-01"<=p<="2025-11-14" else None

def keys(symbol,kind,freq):
    prefix=f"data/futures/um/{freq}/{kind}/{symbol}/"+("" if kind=="fundingRate" else "1m/")
    params={"list-type":"2","prefix":prefix}
    found={}
    while True:
        r=SESSION.get(BUCKET,params=params,timeout=60)
        r.raise_for_status()
        page=ET.fromstring(r.content)
        for e in page.findall(".//{*}Key"):
            p=period_of(e.text)
            if p: found[p]=e.text
        token=page.findtext("{*}NextContinuationToken")
        if not token: break
        params["continuation-token"]=token
    return found

def manifest(symbol,kind):
    monthly=keys(symbol,kind,"monthly")
    daily=keys(symbol,kind,"daily") if kind!="fundingRate" else {}
    monthly.update({p:k for p,k in daily.items() if p[:7] not in monthly})
    return dict(sorted(monthly.items()))

SOURCE_COVERAGE={}

def read_archive(key,kind):
    if not period_of(key): raise ValueError("unsealed or unrecognized filename")
    for attempt in range(5):
        try:
            expected=SESSION.get(BASE+key+".CHECKSUM",timeout=60)
            expected.raise_for_status()
            sha=expected.text.split()[0].lower()
            with tempfile.TemporaryFile() as temp:
                digest=hashlib.sha256()
                with SESSION.get(BASE+key,stream=True,timeout=90) as r:
                    r.raise_for_status()
                    for block in r.iter_content(262144):
                        temp.write(block); digest.update(block)
                if digest.hexdigest()!=sha: raise IOError(f"bad checksum {key}")
                temp.seek(0)
                with zipfile.ZipFile(temp) as z:
                    member,=[x for x in z.namelist() if x.endswith(".csv")]
                    with z.open(member) as f:
                        parts=[]
                        for df in pd.read_csv(f,chunksize=16384,header=None):
                            if str(df.iat[0,0]) in ("open_time","calc_time","fundingTime"): df=df.iloc[1:]
                            if df.empty: continue
                            df=df.apply(pd.to_numeric,errors="raise")
                            if kind=="fundingRate":
                                df.columns=["ts","interval_hours","rate"]
                                assert df.ts.between(1,SEAL).all()
                            else:
                                df.columns=FIELDS
                                assert df.open_time.between(1,SEAL).all() and df.close_time.between(1,SEAL).all()
                                assert (df.close_time-df.open_time==59999).all()
                            parts.append(df)
                joined=pd.concat(parts,ignore_index=True)
                observed=["rate"] if kind=="fundingRate" else (["open","high","low","close","volume","quote_volume","trades","taker_buy_volume","taker_buy_quote"] if kind=="klines" else ["open","high","low","close"])
                stamp=joined["ts" if kind=="fundingRate" else "close_time"]
                if not stamp.is_unique or not stamp.is_monotonic_increasing:raise ValueError("Nonmonotonic archive")
                SOURCE_COVERAGE[key]=[len(joined),int(joined[observed].notna().all(axis=1).sum()),int(stamp.iat[0]),int(stamp.iat[-1]),sha]
                return joined,sha
        except (requests.RequestException,IOError):
            if attempt==4: raise
            time.sleep(2**attempt)

def load(symbol,kind,receipts):
    parts=[]
    for p,key in manifest(symbol,kind).items():
        df,sha=read_archive(key,kind)
        receipts.append((symbol,kind,p,len(df),key,sha))
        if kind in ("markPriceKlines","indexPriceKlines"): df=df[["close_time","close"]]
        parts.append(df)
    if not parts: return pd.DataFrame()
    df=pd.concat(parts,ignore_index=True)
    time_col="ts" if kind=="fundingRate" else "close_time"
    if df[time_col].duplicated().any() or not df[time_col].is_monotonic_increasing: raise ValueError("overlap or unordered")
    df.index=pd.to_datetime(df.pop(time_col),unit="ms",utc=True)
    return df