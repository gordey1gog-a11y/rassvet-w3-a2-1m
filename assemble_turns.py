"""Merge all 225 sealed turn partitions into a Parquet file with coin-specific row groups."""
import json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
SEAL=1763164799999
def main():
    allowed={p.stem for p in Path("public_settlements").glob("*.csv")}
    if len(allowed)!=25:raise ValueError("The fixed discovery cohort must contain 25 symbols")
    required={"bp30","bp60","bp100","bp200","bp400","atr1","atr2","atr3","atr5"}
    out=Path("all_outputs");out.mkdir(exist_ok=True)
    file=out/"TURNS_A2_1M.parquet";writer=None;counts={}
    try:
        for coin in sorted(allowed):
            root=Path("all_turns")/("turns-"+coin)
            paths=list(root.rglob("turns_*.parquet"))
            if {p.stem.split("_")[1] for p in paths}!=required or len(paths)!=9:raise ValueError("Missing or repeated turn threshold "+coin)
            for path in sorted(paths):
                k=path.stem.split("_")[1];prior=0;n=0
                src=pq.ParquetFile(path)
                for batch in src.iter_batches(batch_size=65536):
                    frame=batch.to_pandas()
                    assert frame.coin.eq(coin).all() and frame.threshold.eq(k).all()
                    t=frame.confirmation_ts.to_numpy()
                    assert np.all(t<=SEAL) and t[0]>prior and np.all(np.diff(t)>0)
                    assert (frame.pivot_ts<=frame.confirmation_ts).all() and frame.next_pivot_ts.dropna().le(SEAL).all()
                    if writer is None:writer=pq.ParquetWriter(file,batch.schema,compression="zstd")
                    writer.write_batch(batch);n+=len(batch);prior=t[-1]
                counts[coin+"/"+k]=n
    finally:
        if writer:writer.close()
    assert len(counts)==225 and sum(counts.values())==pq.ParquetFile(file).metadata.num_rows
    (out/"TURNS_MERGE_RECEIPT.json").write_text(json.dumps({"complete":True,"inputs":counts,"rows":sum(counts.values())},indent=2))
    print("assembled",len(counts),sum(counts.values()))
if __name__=="__main__":main()
