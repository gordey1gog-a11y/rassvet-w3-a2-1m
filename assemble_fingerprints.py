"""Stream original per-coin confirmation masks into a shared schema and verify each source archive."""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import requests
BASE="https://api.github.com/repos/gordey1gog-a11y/rassvet-w3-a2-1m"
SEAL=1763164799999
def index(client,run):
    groups={}
    for page in range(1,20):
        r=client.get(f"{BASE}/actions/runs/{run}/artifacts",params={"per_page":100,"page":page},timeout=45);r.raise_for_status()
        items=r.json()["artifacts"]
        for a in items:
            if a["name"].startswith("fingerprints-") and not a["expired"]:groups[a["name"].removeprefix("fingerprints-")]=a
        if len(items)<100:break
    return groups
def main(run):
    client=requests.Session();client.headers.update({"Authorization":"Bearer "+os.environ["GH_TOKEN"]})
    groups=index(client,run);coins={p.stem for p in Path("public_settlements").glob("*.csv")}
    if len(coins)!=25 or not coins<=set(groups):raise ValueError("Fingerprint artifacts missing for one or more discovery symbols")
    out=Path("global_fingerprints");out.mkdir(exist_ok=True)
    event_schema=pa.schema([("coin",pa.string()),("threshold",pa.string()),("confirmation_ts",pa.int64()),("pivot_ts",pa.int64()),("next_leg_bp",pa.float64()),("side",pa.int8()),("abnormal_positive",pa.binary()),("abnormal_negative",pa.binary()),("observable",pa.binary())])
    ctrl_schema=pa.schema([("coin",pa.string()),("threshold",pa.string()),("control_ts",pa.int64()),("draws",pa.int64())])
    evidence={};keys={}
    with pq.ParquetWriter(out/"REVERSAL_BASELINE_1M.parquet",event_schema,compression="zstd") as event_writer,pq.ParquetWriter(out/"ORDINARY_CONTROLS_1M.parquet",ctrl_schema,compression="zstd") as control_writer:
        for coin in sorted(coins):
            a=groups[coin];evidence[coin]={"id":a["id"],"sha256":a["digest"],"counts":{}}
            with tempfile.TemporaryDirectory(dir=".") as scratch:
                root=Path(scratch);archive=root/"one.zip";h=hashlib.sha256()
                # The GitHub session never forwards its auth to the asset host.
                r=client.get(f"{BASE}/actions/artifacts/{a['id']}/zip",allow_redirects=False,timeout=60)
                if r.status_code not in (301,302,307,308):raise RuntimeError("Missing eligible artifact redirect")
                with requests.get(r.headers["Location"],stream=True,timeout=120) as transfer,archive.open("wb") as file:
                    transfer.raise_for_status()
                    for block in transfer.iter_content(chunk_size=1024*1024):h.update(block);file.write(block)
                if "sha256:"+h.hexdigest()!=a["digest"] or archive.stat().st_size!=a["size_in_bytes"]:raise ValueError("Fingerprint ZIP receipt mismatch")
                with zipfile.ZipFile(archive) as z:
                    member={Path(info.filename).name:info for info in z.infolist() if not info.is_dir()}
                    keys[coin]=json.loads(z.read(member["bit_dictionary.json"]))
                    names=sorted(k for k in member if k.startswith("REVERSAL_EXPLAINER_") and k.endswith(".parquet"))
                    if len(names)!=9:raise ValueError("Expected nine turn definitions")
                    for name in names:
                        threshold=name.removeprefix("REVERSAL_EXPLAINER_").removesuffix(".parquet")
                        count=0;draws=0
                        for kind,leaf in (("turn",name),("control","controls_"+threshold+".parquet")):
                            tmp=root/"column.parquet"
                            with z.open(member[leaf]) as inp,tmp.open("wb") as file:shutil.copyfileobj(inp,file,1024*1024)
                            for batch in pq.ParquetFile(tmp).iter_batches(batch_size=65536):
                                tab=pa.Table.from_batches([batch])
                                if kind=="turn":
                                    tab=tab.cast(event_schema)
                                    if (tab["confirmation_ts"].to_numpy()>SEAL).any():raise ValueError("Post-seal event")
                                    event_writer.write_table(tab);count+=len(tab)
                                else:
                                    ts=tab["control_ts"];w=tab["draws"]
                                    if (ts.to_numpy()>SEAL).any():raise ValueError("Post-seal control")
                                    tab=pa.table({"coin":pa.repeat(pa.scalar(coin),len(tab)),"threshold":pa.repeat(pa.scalar(threshold),len(tab)),"control_ts":ts,"draws":w},schema=ctrl_schema)
                                    control_writer.write_table(tab);draws+=int(w.to_numpy().sum())
                            tmp.unlink()
                        if draws!=5*count:raise ValueError("Control multiplicity mismatch")
                        evidence[coin]["counts"][threshold]=count
            print("confirmed",coin,flush=True)
    (out/"bit_dictionary_by_coin.json").write_text(json.dumps(keys))
    (out/"fingerprint_sources.json").write_text(json.dumps(evidence,indent=2))
if __name__=="__main__":main(sys.argv[1])
