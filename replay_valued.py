"""Reprice the frozen reference grid using the exact settlement ledger and paired entry statistics."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from early_stage import replay_branches,EXITS
from forecast_exits import evaluate
def run(coin):
    src,=[p.parent for p in Path("source").rglob("bars.parquet")]
    pack=Path("packed")/coin
    b=pd.read_parquet(pack/"bars.parquet");f=pd.read_parquet(pack/"reference_features.parquet")
    rates=pd.read_parquet(pack/"settlements.parquet")
    with np.load(pack/"valuation.npz",allow_pickle=False) as ledger:
        mark=pd.Series(ledger["mark"],index=pd.to_datetime(ledger["rt"],unit="ms",utc=True))
        payments=tuple(ledger[k] for k in ("rt","rr","mark","hours","epochs"))
    out=Path("valued")/coin;out.mkdir(parents=True,exist_ok=True)
    legs=pd.read_parquet(src/"turns_bp60.parquet")
    replay_branches(coin,b,f,rates,out,mark,legs,valuation_basis="actual_settlement_mark_else_immediately_preceding_closed_mark")
    evaluate(coin,b,f,payments,out)
    summaries=[];holds=[]
    for policy in (out/"trades").iterdir():
        reference=pd.read_parquet(policy/"E4_16.parquet",columns=["signal_ts","gross_bp","net_bp"]).dropna().set_index("signal_ts")
        for file in sorted(policy.glob("*.parquet")):
            g=pd.read_parquet(file,columns=["signal_ts","gross_bp","net_bp","holding_min","capture_pct","seal_clipped"])
            assert g.signal_ts.is_unique
            valid=g.dropna(subset=["net_bp"])
            common=valid.set_index("signal_ts").join(reference,how="inner",rsuffix="_base")
            summaries.append((coin,policy.name,file.stem,len(common),common.gross_bp.mean(),common.net_bp.mean(),common.gross_bp_base.mean(),common.net_bp_base.mean(),(common.net_bp-common.net_bp_base).mean()))
            holds.append((coin,policy.name,file.stem,len(valid),*valid.holding_min.quantile([.1,.5,.9,.99]).to_list(),valid.seal_clipped.sum(),valid.capture_pct.notna().sum()))
    pd.DataFrame(summaries,columns="coin situation exit_id paired_n gross_bp net_bp reference_gross_bp reference_net_bp paired_delta_net_bp".split()).to_csv(out/"paired_exits.csv",index=False)
    pd.DataFrame(holds,columns="coin situation exit_id n hold_p10 hold_median hold_p90 hold_p99 seal_clipped capture_n".split()).to_csv(out/"holding_quantiles.csv",index=False)
if __name__=="__main__":run(sys.argv[1])
