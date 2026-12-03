"""One-minute causal factors. Index is the observed Binance UTC close, in ms precision."""
import numpy as np
import pandas as pd

def shared_factors(bars, *, settlements=None, events=None, tick_size=None):
    """Return family__variant columns. Missing native inputs remain NaN."""
    i=bars.index
    if not isinstance(i,pd.DatetimeIndex) or str(i.tz)!="UTC" or not i.is_unique or not i.is_monotonic_increasing:
        raise ValueError("Provide unique sorted UTC close timestamps")
    if len(i) and (i[-1]>pd.Timestamp("2025-11-14 23:59:59.999",tz="UTC") or (i.microsecond!=999000).any() or (i.second!=59).any()):
        raise ValueError("Expected sealed Binance minute close timestamps")
    close, high, low, vol, quote=(bars[k].astype(float) for k in ("close","high","low","volume","quote_volume"))
    day=i.normalize()
    minute=i.hour*60+i.minute
    complete=pd.Series(i,index=i).diff().eq(pd.Timedelta(minutes=1))
    out={}
    out["AMIHUD__abs_return_per_million_quote"]=close.pct_change(fill_method=None).abs().where(complete)*1e6/quote.where(quote>0)
    # Price grids selected from the magnitude on the previous completed minute.
    prev=close.shift().where(complete)
    decade=10.**np.floor(np.log10(prev.where(prev>0)))
    for divisor in (10,100):
        step=decade/divisor
        nearest=np.round(close/step)*step
        out[f"STRUCT_ROUND__signed_bp_decimal_{divisor}"]=(close/nearest.where(nearest>0)-1)*10000
    tick=pd.Series(np.nan if tick_size is None else tick_size,index=i,dtype=float)
    grid=100*tick.where(tick>0)
    rounded=np.round(close/grid)*grid
    out["STRUCT_ROUND__signed_bp_100_historical_ticks"]=(close/rounded.where(rounded>0)-1)*10000
    # Fixed UTC segments are trading-clock descriptors. They do not model exchange holidays.
    seg=day+pd.to_timedelta((i.hour//8)*8,unit="h")
    out["TIME_SESSION__utc_8h_segment"]=i.hour//8
    out["TIME_SESSION__minutes_in_utc_segment"]=minute%480
    hi=high.groupby(seg).max(); lo=low.groupby(seg).min()
    counts=bars[['close','high','low']].notna().all(axis=1).groupby(seg).sum()
    prior=seg-pd.Timedelta(hours=8)
    for name,value in (("high",hi),("low",lo)):
        level=pd.Series(prior.map(value.where(counts.eq(480))),index=i)
        out[f"STRUCT_SESSION__previous_complete_utc_8h_{name}_bp"]=(close/level-1)*10000
    out["TIME_TO_FUNDING__nominal_8h_clock_min"]=(479-minute%480)+.001/60
    out["TIME_TO_FUNDING__inferred_min_from_prior_interval"]=np.nan
    if settlements is not None and len(settlements):
        s=settlements.sort_index()
        if s.index.tz is None or s.index.has_duplicates: raise ValueError("Invalid settlement ledger")
        stamp=pd.Series(s.index,index=s.index)
        predicted=stamp+stamp.diff().dt.round("min")
        remaining=(predicted.reindex(i,method="ffill")-i).dt.total_seconds()/60
        out["TIME_TO_FUNDING__inferred_min_from_prior_interval"]=remaining.where(remaining>=0)
    out["TIME_MACRO_WINDOW__minutes_to_announced_event"]=np.nan
    if events is not None and len(events):
        upcoming=pd.Series(np.nan,index=i)
        for event in events.itertuples():
            announced=pd.Timestamp(event.announced_at)
            scheduled=pd.Timestamp(event.scheduled_at)
            eligible=(i>=announced)&(i<=scheduled)
            minutes=pd.Series((scheduled-i[eligible]).total_seconds()/60,index=i[eligible])
            upcoming.loc[eligible]=np.fmin(upcoming.loc[eligible],minutes)
        out["TIME_MACRO_WINDOW__minutes_to_announced_event"]=upcoming
    # Explicit recurring clock proxy; no claim that a release occurred.
    ny=i.tz_convert("America/New_York")
    out["TIME_MACRO_WINDOW__minutes_from_weekday_0830_ny"]=np.where(ny.weekday<5,ny.hour*60+ny.minute-510,np.nan)
    w=vol.groupby(day).cumsum()
    first=pd.Series(i,index=i).groupby(day).transform("first")
    complete_day=((pd.Series(i,index=i)-day)//pd.Timedelta(minutes=1)+1==close.groupby(day).cumcount()+1)&(first.dt.hour.eq(0)&first.dt.minute.eq(0))
    native_ok=vol.notna()&quote.notna()&vol.ge(0)&quote.ge(0)&(vol.gt(0)|quote.eq(0))
    complete_day=complete_day&native_ok.groupby(day).cummin()
    mean=quote.groupby(day).cumsum()/w.where(w>0)
    barvwap=quote/vol.where(vol>0)
    x2=(vol*barvwap.pow(2)).fillna(0).groupby(day).cumsum()/w.where(w>0)
    sd=np.sqrt((x2-mean.pow(2)).clip(lower=0))
    out["VWAP_BANDS__utc_session_bar_vwap_z"]=((close-mean)/sd.where(sd>0)).where(complete_day)
    # For each completed day, allocate quote volume to log-price bins by bar VWAP.
    bins=np.floor(np.log(barvwap.where(barvwap>0))*1000)
    totals=quote.groupby([day,bins]).sum()
    if len(totals):
        poc=totals.groupby(level=0).idxmax().map(lambda k:np.exp((k[1]+.5)/1000))
        poc=poc.where(native_ok.groupby(day).sum().eq(1440))
        previous=pd.Series((day-pd.Timedelta(days=1)).map(poc),index=i)
        out["VOLUME_PROFILE__prior_day_10bp_bar_vwap_poc_dist_bp"]=(close/previous-1)*10000
    else: out["VOLUME_PROFILE__prior_day_10bp_bar_vwap_poc_dist_bp"]=np.nan
    return pd.DataFrame(out,index=i).replace([np.inf,-np.inf],np.nan)