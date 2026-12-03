"""Close-to-close directional changes. Pivot timestamps are retrospective labels."""
import numpy as np
import pandas as pd
from numba import njit

@njit
def scan(c,t,threshold):
    n=len(c)
    pi=np.empty(n,np.int64); ci=np.empty(n,np.int64); direction=np.empty(n,np.int8)
    segment=np.empty(n,np.int64); count=0; epoch=0; trend=0; h=0; l=0
    for j in range(1,n):
        if t[j]-t[j-1]!=60000 or not np.isfinite(threshold[j]) or threshold[j]<=0 or c[j]<=0 or not np.isfinite(c[j]):
            h=j; l=j; trend=0; epoch+=1; continue
        r=threshold[j]
        if not np.isfinite(c[h]) or not np.isfinite(c[l]) or c[h]<=0 or c[l]<=0:
            h=j; l=j; trend=0; continue
        if trend>=0 and c[j]>=c[h]: h=j
        if trend<=0 and c[j]<=c[l]: l=j
        if trend<=0 and c[j]>=c[l]*(1+r):
            pi[count]=l; ci[count]=j; direction[count]=1; segment[count]=epoch; count+=1
            trend=1; h=j
        elif trend>=0 and c[j]<=c[h]*(1-r):
            pi[count]=h; ci[count]=j; direction[count]=-1; segment[count]=epoch; count+=1
            trend=-1; l=j
    return pi[:count],ci[:count],direction[:count],segment[:count]

@njit
def pullback(c,pi,d):
    result=np.zeros(len(pi))
    for k in range(len(pi)-1):
        extreme=c[pi[k]]
        for j in range(pi[k],pi[k+1]+1):
            if d[k]==1:
                extreme=max(extreme,c[j]); draw=1-c[j]/extreme
            else:
                extreme=min(extreme,c[j]); draw=c[j]/extreme-1
            result[k]=max(result[k],10000*draw)
    return result

def get_turns(bars,symbol,atr):
    c=bars.close.to_numpy()
    t=bars.index.as_unit("ms").asi8
    for name,threshold in [(f"bp{x}",np.full(len(c),x/10000)) for x in [30,60,100,200,400]]+[(f"atr{x}",x*atr.shift().to_numpy()/np.r_[np.nan,c[:-1]]) for x in [1,2,3,5]]:
        p,j,d,seg=scan(c,t,threshold)
        end=np.r_[p[1:],p[-1:]]
        complete=np.r_[seg[:-1]==seg[1:],False] if len(p) else np.array([],bool)
        size=(c[end]/c[p]-1)*d*10000
        out=pd.DataFrame({"coin":symbol,"threshold":name,"pivot_ts":t[p],"confirmation_ts":t[j],"side":d,"pivot_price":c[p],"confirmation_price":c[j],"next_pivot_ts":pd.array(np.where(complete,t[end],np.nan),dtype="Int64"),"leg_bp":np.where(complete,size,np.nan),"duration_min":np.where(complete,(t[end]-t[p])/60000,np.nan),"max_pullback_bp":np.where(complete,pullback(c,p,d),np.nan),"complete_leg":complete})
        yield name,out,j