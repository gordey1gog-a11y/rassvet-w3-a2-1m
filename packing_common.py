import numpy as np
SEAL=1763164799999
MIN=60000
DAY=86400000
HORIZON=16
def labels(symbol,b,t,ledger=None):
    rt,rr,mark,hours,epochs=ledger
    bad=np.r_[0,np.cumsum(~np.isfinite(mark))]
    flow=np.r_[0.,np.cumsum(np.nan_to_num(mark)*rr)]
    n=len(t);gross=np.full(n,np.nan);fpay=np.full(n,np.nan);end=np.full(n,np.iinfo(np.int64).max)
    pos=np.arange(max(0,n-1));e=pos+1;x=np.minimum(e+HORIZON,n-1)
    clipped=(e+HORIZON>=n)
    ent=t[e]-59999;ex=np.where(clipped,t[-1],t[x]-59999);op=b.open.to_numpy()
    exit_px=np.where(clipped,b.close.iat[-1],op[x])
    i=np.searchsorted(rt,ent,side="right");j=np.searchsorted(rt,ex,side="right")
    ei=np.maximum(i-1,0);xi=np.maximum(j-1,0)
    valid=(i>0)&(j>0)&(t[x]-t[pos]==(x-pos)*MIN)&(~clipped|(t[-1]==SEAL))&(bad[i]==bad[j])&(epochs[ei]==epochs[xi])&(ex-rt[xi]<=hours[xi]*3600000+60000)&(ent-rt[ei]<=hours[ei]*3600000+60000)
    p=pos[valid];gross[p]=(exit_px[valid]/op[e[valid]]-1)*10000;fpay[p]=(flow[j[valid]]-flow[i[valid]])/op[e[valid]]*10000
    end[p]=ex[valid]
    return gross,fpay,end

def donor(t,pos,start,stop,offset):
    days=(stop-start)//DAY
    if days<2:return np.full(len(pos),-1)
    shifted=start+((t[pos]-start)//DAY+offset)%days*DAY+(t[pos]%DAY)
    ix=np.searchsorted(t,shifted);clamped=np.minimum(ix,len(t)-1)
    return np.where((ix<len(t))&(t[clamped]==shifted),clamped,-1)

