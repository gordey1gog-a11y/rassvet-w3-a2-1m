"""Apply the three frozen reference situations without fitting any young-asset parameters."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from market import SEAL
from feature_stage import compute
from early_stage import replay_branches
from pack_mining import build_ledger
from settled_history import complete_history
def run(coin):
    src,=[p.parent for p in Path("young_source").rglob("bars.parquet")]
    b=pd.read_parquet(src/"bars.parquet");rates=pd.read_parquet(src/"settlements.parquet")
    assert b.index.as_unit("ms").asi8.max()<=SEAL
    actual=Path("young_settlements")/(coin+".csv")
    if actual.exists():
        r=pd.read_csv(actual);assert r.symbol.eq(coin).all() and r.ts.le(SEAL).all() and r.ts.is_unique
        rr=r.set_index(pd.to_datetime(r.ts,unit="ms",utc=True)).rate
        existing=rr.reindex(rates.index).dropna()
        assert np.allclose(existing,rates.rate.reindex(existing.index),atol=1e-10,rtol=0)
        extra=rr[~rr.index.isin(rates.index)]
        if len(extra):rates=pd.concat([rates,extra.to_frame()]).sort_index()
    rates=complete_history(coin,rates,"young_settlements")
    out=Path("transfer")/coin;out.mkdir(parents=True,exist_ok=True)
    (out/"transfer_metadata.json").write_text(json.dumps({"coin":coin,"n_bars":len(b),"settlements":len(rates),"first_ts":int(b.index.as_unit("ms").asi8[0]),"last_ts":int(b.index.as_unit("ms").asi8[-1]),"training_bars":0,"cohort":"transfer_only"}))
    if not len(rates):return
    f,_=compute(b,rates);ledger,exact,receipts=build_ledger(coin,rates,"young_settlements")
    rt,rr,mark,hours,epochs=ledger
    px=pd.Series(mark,index=pd.to_datetime(rt,unit="ms",utc=True))
    legs=pd.read_parquet(src/"turns_bp60.parquet")
    replay_branches(coin,b,f,rates,out,px,legs,valuation_basis="actual_settlement_mark_else_immediately_preceding_closed_mark",transfer=True)
    pd.DataFrame(receipts,columns="coin dataset period rows source sha256".split()).to_csv(out/"mark_receipts.csv",index=False)
if __name__=="__main__":run(sys.argv[1])
