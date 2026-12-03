"""Normalize factor observations, retain relational turn/control fingerprints and observed frequencies."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def fingerprints(symbol,source,out,f):
    out.mkdir(parents=True,exist_ok=True)
    time=f.index.as_unit("ms").asi8
    cols=list(f)
    # Store separate positive and negative masks. Missing values have a separate availability mask.
    width=(len(cols)+7)//8
    shapes=(len(f),width)
    positive=np.zeros(shapes,np.uint8); negative=np.zeros(shapes,np.uint8); available=np.zeros(shapes,np.uint8)
    for k,col in enumerate(cols):
        s=f[col].astype(float)
        past=s.rolling("30D",closed="left",min_periods=2)
        sd=past.std().where(lambda x:x>0)
        z=((s-past.mean())/sd).where(f.index>=f.index[0]+pd.Timedelta(days=30))
        # Last 1..30 calendar minutes before each decision, excluding the bar itself.
        for arr,indicator in ((positive,z.ge(2)),(negative,z.le(-2)),(available,z.notna())):
            mask=indicator.rolling("30min",closed="left",min_periods=1).max().fillna(0).to_numpy(np.uint8)
            arr[:,k//8]|=(mask << (k%8))
    import json
    (out/"bit_dictionary.json").write_text(json.dumps(cols))
    def packed(arr,pos): return pa.array([r.tobytes() for r in arr[pos]],type=pa.binary(width))
    # Timestamp-linked rows recover exact raw values at t,t-1,t-3,t-10,t-30 clock minutes from the factor bank.
    counts=[]
    count_writer=None
    count_fields="coin threshold month cohort factor draws observed positive_z2 negative_z2".split()
    month=f.index.tz_localize(None).to_period("M")
    for path in sorted(source.glob("turns_*.parquet")):
        name=path.stem.split("_",1)[1]
        turn=pd.read_parquet(path,columns=["pivot_ts","confirmation_ts","leg_bp","side"])
        pos=np.searchsorted(time,turn.confirmation_ts.to_numpy())
        assert np.array_equal(time[pos],turn.confirmation_ts)
        table=pa.table({"coin":turn.coin if "coin" in turn else np.repeat(symbol,len(turn)),
                        "threshold":np.repeat(name,len(turn)),"confirmation_ts":turn.confirmation_ts,"pivot_ts":turn.pivot_ts,"next_leg_bp":turn.leg_bp,"side":turn.side,
                        "abnormal_positive":packed(positive,pos),"abnormal_negative":packed(negative,pos),"observable":packed(available,pos)})
        pq.write_table(table,out/f"REVERSAL_EXPLAINER_{name}.parquet",compression="zstd")
        is_turn=np.zeros(len(f),bool); is_turn[pos]=True
        seed=int.from_bytes(hashlib.sha256((symbol+name+"20261203").encode()).digest()[:8],"big")
        rng=np.random.default_rng(seed)
        control_writer=None
        grouped=turn.groupby(month[pos]).indices
        for period,ix in grouped.items():
            ordinary=np.flatnonzero((month==period)&~is_turn)
            if not len(ordinary): raise ValueError(f"No ordinary bars for {period} {name}")
            pos_turn=pos[ix]
            sampled=rng.choice(ordinary,5*len(ix),replace=len(ordinary)<5*len(ix))
            pc,nc=np.unique(sampled,return_counts=True)
            data=pa.table({"control_ts":time[pc],"draws":nc})
            if control_writer is None: control_writer=pq.ParquetWriter(out/f"controls_{name}.parquet",data.schema,compression="zstd")
            control_writer.write_table(data)
            for tag,group,weights in [("control",pc,nc),("turn_all",pos_turn,np.ones(len(pos_turn),int))]+[(f"leg_ge_{cut}",pos_turn[turn.leg_bp.to_numpy()[ix]>=cut],np.ones(np.sum(turn.leg_bp.to_numpy()[ix]>=cut),int)) for cut in (30,60,100,200,400)]:
                if not len(group): continue
                totals={}
                for lab,a in (("plus",positive),("minus",negative),("observed",available)):
                    bits=np.unpackbits(a[group],axis=1,bitorder="little")[:,:len(cols)]
                    totals[lab]=weights@bits
                for k,col in enumerate(cols):
                    counts.append((symbol,name,str(period),tag,col,int(weights.sum()),int(totals["observed"][k]),int(totals["plus"][k]),int(totals["minus"][k])))
            if counts:
                batch=pa.Table.from_pandas(pd.DataFrame(counts,columns=count_fields),preserve_index=False)
                if count_writer is None:count_writer=pq.ParquetWriter(out/"abnormal_counts.parquet",batch.schema,compression="zstd")
                count_writer.write_table(batch)
                counts.clear()
        if control_writer: control_writer.close()
    if count_writer:count_writer.close()
