"""One position per qualifying signal. Price/funding outputs are bp on entry notional."""
import numpy as np
from numba import njit

@njit
def replay(signal, entries, op, hi, lo, cl, times, flow, thesis, mode, a, b,
           settlements, rates, mark_at_funding, coverage, epochs, interval_hours):
    # mode: 0 fixed, 1 thesis/peak giveback, 2 opposite, 3 opposite flow, 4 break-even.
    out=np.full((len(entries),9),np.nan)
    n=len(cl)
    for k in range(len(entries)):
        s=entries[k]; en=s+1
        if en>=n or times[en]-times[s]!=60000: continue
        side=signal[s]
        if side==0: continue
        e=op[en]; mx=0.; mn=0.; stop=np.nan; px=np.nan; end=-1; reason=0
        for j in range(en,n):
            if j>en and times[j]-times[j-1]!=60000: break
            if j>en:
                if mode==0 and j-en==a: reason=1
                if mode==5 and j-en==64: reason=1
                if mode==1 and np.isfinite(thesis[s]) and side*(cl[j-1]-thesis[s])<0: reason=2
                if mode==2 and signal[j-1]==-side: reason=3
                if mode==3 and side*flow[j-1]<0 and side*flow[j-2]>=0: reason=4
                if reason:
                    end=j; px=op[j]; mx=max(mx,side*(px/e-1)*10000); mn=min(mn,side*(px/e-1)*10000); break
            fav=(hi[j]/e-1)*10000 if side>0 else (1-lo[j]/e)*10000
            adv=(lo[j]/e-1)*10000 if side>0 else (1-hi[j]/e)*10000
            if mode==5:
                # A bracket submitted with the entry. When both levels trade within one
                # minute, settle at the adverse bound. Opening gaps use executable prices.
                open_bp=side*(op[j]/e-1)*10000
                if open_bp<=-b:reason=11;px=op[j]
                elif open_bp>=a:reason=12;px=e*(1+side*a/10000)
                elif adv<=-b:reason=9;px=e*(1-side*b/10000)
                elif fav>=a:reason=10;px=e*(1+side*a/10000)
                if reason:
                    end=j;fill_bp=side*(px/e-1)*10000
                    mx=max(mx,fill_bp);mn=min(mn,fill_bp);break
            if np.isfinite(stop):
                touched=lo[j]<=stop if side>0 else hi[j]>=stop
                if touched:
                    end=j; px=min(stop,op[j]) if side>0 else max(stop,op[j]); reason=5
                    mn=min(mn,side*(px/e-1)*10000); break
            mx=max(mx,fav); mn=min(mn,adv)
            if mode==1 and mx>0: stop=e*(1+side*mx*(1-a/100)/10000)
            if mode==4 and mx>=a: stop=e*(1+side*b/10000)
            if j==n-1 and times[j]==1763164799999:
                end=j; px=cl[j]; reason=6
        if end<0:
            out[k,7]=7 if j<n-1 else 8
            continue
        entry_time=times[en]-59999
        # For an intrabar stop, exact settlement order inside the minute is unknown.
        # Mark funding ambiguous when a settlement and stop occupy the same bar.
        opening_stop=reason==5 and px==op[end]
        exit_time=times[end] if reason in (6,9,10) or (reason==5 and not opening_stop) else times[end]-59999
        left=np.searchsorted(settlements,entry_time,side="right")
        right=np.searchsorted(settlements,exit_time,side="right")
        bad=coverage[end]!=coverage[en] or left==0 or right==0
        if not bad:
            first=left-1;last=right-1
            bad=(epochs[first]!=epochs[last] or not np.isfinite(interval_hours[first]) or not np.isfinite(interval_hours[last])
                 or entry_time-settlements[first]>interval_hours[first]*3600000+60000
                 or exit_time-settlements[last]>interval_hours[last]*3600000+60000)
        if reason in (5,9,10) and right>left and settlements[right-1]>times[end]-59999: bad=True
        funding=0.
        for m in range(left,right):
            if not np.isfinite(mark_at_funding[m]) or not np.isfinite(rates[m]): bad=True; break
            funding+=side*rates[m]*10000*mark_at_funding[m]/e
        gross=side*(px/e-1)*10000
        out[k,0]=end; out[k,1]=px; out[k,2]=gross
        if not bad: out[k,3]=funding; out[k,4]=gross-16-funding
        out[k,5]=mx; out[k,6]=mn; out[k,7]=reason; out[k,8]=exit_time
    return out