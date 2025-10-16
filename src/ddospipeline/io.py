
import io, zipfile, pandas as pd
ENCODINGS = ["utf-8","utf-8-sig","cp1252","latin1","ISO-8859-1","utf-16"]

def read_csv_from_zip(zf: zipfile.ZipFile, path: str, nrows=None) -> pd.DataFrame:
    with zf.open(path) as f:
        for enc in ENCODINGS:
            try:
                return pd.read_csv(
                    io.TextIOWrapper(f, encoding=enc, errors="replace"),
                    sep=None, engine="python", on_bad_lines="skip", nrows=nrows
                )
            except Exception:
                f.seek(0)
                continue
    raise RuntimeError(f"Could not parse {path}.")

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {c: c.strip().lower().replace(" ","_").replace("/","_") for c in df.columns}
    df = df.rename(columns=ren)
    if "packets_time" in df.columns and "packets_per_time" not in df.columns:
        df = df.rename(columns={"packets_time":"packets_per_time"})
    if "packet_length" in df.columns:
        df = df.rename(columns={"packet_length":"packet_len"})
    if "source_ip" in df.columns and "src_ip" not in df.columns:
        df = df.rename(columns={"source_ip":"src_ip"})
    if "dest_ip" in df.columns and "dst_ip" not in df.columns:
        df = df.rename(columns={"dest_ip":"dst_ip"})
    if "source_port" in df.columns and "src_port" not in df.columns:
        df = df.rename(columns={"source_port":"src_port"})
    if "dest_port" in df.columns and "dst_port" not in df.columns:
        df = df.rename(columns={"dest_port":"dst_port"})
    return df

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd
    for c in ["src_port","dst_port"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    if "packet_len" in df.columns: df["packet_len"] = pd.to_numeric(df["packet_len"], errors="coerce")
    if "packets_per_time" in df.columns: df["packets_per_time"] = pd.to_numeric(df["packets_per_time"], errors="coerce")
    if "target" in df.columns: df["target"] = pd.to_numeric(df["target"], errors="coerce").fillna(0).astype(int)
    for c in ["transport_layer","highest_layer"]:
        if c in df.columns: df[c] = df[c].astype(str)
    return df
