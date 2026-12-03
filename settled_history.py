"""Reconcile actual USD-M rate events, retaining historical archive cadence where available."""
from pathlib import Path
import numpy as np
import pandas as pd
from market import SEAL

def complete_history(coin,rates,directory="public_settlements"):
    path=Path(directory)/(coin+".csv")
    if not path.exists():
        return rates
    src=pd.read_csv(path)
    assert src.ts.is_unique and src.ts.le(SEAL).all() and np.isfinite(src.rate).all()
    if "symbol" in src and not src.symbol.eq(coin).all():
        raise ValueError("Settlement symbol mismatch")
    series=src.set_index(pd.to_datetime(src.ts,unit="ms",utc=True)).rate
    overlap=series.index.intersection(rates.index)
    if len(overlap) and not np.allclose(series.loc[overlap],rates.loc[overlap,"rate"],atol=1e-10,rtol=0):
        raise ValueError("Official market rates disagree on a shared timestamp")
    extra=series.loc[~series.index.isin(rates.index)]
    result=pd.concat([rates,extra.to_frame()]).sort_index() if len(extra) else rates.copy()
    if not len(result):
        return result
    delta=result.index.to_series().diff().dt.total_seconds().div(3600)
    cadence=delta.round().where(delta.round().isin([1,2,4,6,8,12,24]) & ((delta-delta.round()).abs()<1/60))
    reported=result.get("interval_hours",pd.Series(index=result.index,dtype=float))
    result["interval_hours"]=reported.combine_first(cadence).ffill()
    return result
