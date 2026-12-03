"""Frozen liquidity level from breach to reclaim, evaluated at completed minute closes."""
import numpy as np
import pandas as pd
from numba import njit
@njit
def path_state(t,h,l,c,levels,side,life):
    n=len(t);depth=np.full(n,np.nan,np.float32);elapsed=np.full(n,np.nan,np.float32)
    anchor=np.nan;start=-1;extreme=np.nan
    for j in range(n):
        if j==0 or t[j]-t[j-1]!=60000 or (start>=0 and j-start>=life):
            anchor=np.nan;start=-1
        if start<0:
            level=levels[j]
            if not np.isfinite(level) or level<=0:continue
            broke=(l[j]<level) if side>0 else (h[j]>level)
            if not broke:continue
            anchor=level;start=j;extreme=l[j] if side>0 else h[j]
        extreme=min(extreme,l[j]) if side>0 else max(extreme,h[j])
        reclaimed=(c[j]>=anchor) if side>0 else (c[j]<=anchor)
        if reclaimed:
            depth[j]=(1-extreme/anchor)*10000 if side>0 else (extreme/anchor-1)*10000
            elapsed[j]=j-start+1
            start=-1;anchor=np.nan
    return depth,elapsed
@njit
def equal_edges(t,x,upper):
    n=len(t);result=np.full(n,np.nan)
    for j in range(15,n):
        if t[j]-t[j-15]!=15*60000:continue
        v=x[j-15:j];p=np.max(v) if upper else np.min(v)
        near=np.sum(np.abs(v/p-1)<=.0002)
        if near>=2:result[j]=p
    return result
def calculate(b):
    h=b.high;l=b.low;c=b.close;t=b.index.as_unit("ms").asi8
    full=b.index.to_series().diff(15).eq(pd.Timedelta(minutes=15))
    prev=c.shift();step=10.**(np.floor(np.log10(prev.where(prev>0)))-2)
    result={}
    for side,x,label in ((1,l,"low"),(-1,h,"high")):
        prior=(l.shift().rolling(15).min() if side>0 else h.shift().rolling(15).max()).where(full)
        eq=equal_edges(t,x.to_numpy(float),side<0)
        round_level=(np.floor(prev/step) if side>0 else np.ceil(prev/step))*step
        for family,levels in (("range15",prior.to_numpy()),("equal15",eq),("round",round_level.to_numpy())):
            depth,elapsed=path_state(t,h.to_numpy(),l.to_numpy(),c.to_numpy(),levels,side,15)
            result[f"{family}_{label}_reclaim_depth_bp"]=depth
            result[f"{family}_{label}_reclaim_bars"]=elapsed
    return pd.DataFrame(result,index=b.index)
