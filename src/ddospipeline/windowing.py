
import numpy as np, pandas as pd

def port_bucket(p):
    try:
        if pd.isna(p): return "unknown"
        p = int(p)
        if p < 1024: return "well_known(<1024)"
        if p < 49152: return "registered(1024-49151)"
        return "ephemeral(>=49152)"
    except Exception:
        return "unknown"

def mode_or_first(s: pd.Series):
    if s.empty: return None
    m = s.mode(dropna=True)
    return m.iat[0] if not m.empty else (s.dropna().iat[0] if s.dropna().size else None)

def entropy_from_counts(counts):
    tot = counts.sum()
    if tot <= 0: return 0.0
    p = counts / tot
    p = p[p>0]
    return float(-(p * np.log2(p)).sum())

def build_packet_windows(df: pd.DataFrame, file_tag: str, window_size: int = 200) -> pd.DataFrame:
    needed = ["dst_ip","src_ip","dst_port","src_port","packet_len","transport_layer","highest_layer","target"]
    for n in needed:
        if n not in df.columns: df[n] = np.nan if n!="target" else 0
    df = df.reset_index(drop=True).copy()
    df["__row__"] = np.arange(len(df), dtype=np.int64)
    df["dst_ip"] = df["dst_ip"].astype(str)
    df["win_id"] = df.groupby("dst_ip")["__row__"].transform(lambda s: (s // window_size).astype(np.int64))
    return _aggregate_windows(df, file_tag)

def build_time_windows(df: pd.DataFrame, file_tag: str, secs: int = 2) -> pd.DataFrame:
    if "time" not in df.columns:
        return None
    ts = pd.to_datetime(df["time"], errors="coerce")
    if ts.isna().all():
        return None
    df = df.copy()
    df["time_bin"] = ts.dt.floor(f"{secs}S")
    df["dst_ip"] = df["dst_ip"].astype(str)
    df["win_id"] = df.groupby("dst_ip")["time_bin"].transform(lambda s: s.astype("category").cat.codes)
    return _aggregate_windows(df, file_tag)

def _aggregate_windows(df: pd.DataFrame, file_tag: str):
    df["is_udp"] = (df["transport_layer"].astype(str).str.upper()=="UDP").astype(int)
    df["is_tcp"] = (df["transport_layer"].astype(str).str.upper()=="TCP").astype(int)
    keys = ["dst_ip","win_id"]
    gb = df.groupby(keys, sort=False)

    agg = gb.agg(
        packets=("target","size"),
        attack_frac=("target","mean"),
        mean_len=("packet_len","mean"),
        std_len=("packet_len","std"),
        mean_rate=("packets_per_time","mean"),
        frac_udp=("is_udp","mean"),
        frac_tcp=("is_tcp","mean"),
        unique_src_ips=("src_ip","nunique"),
        unique_src_ports=("src_port","nunique"),
        dst_port_mode=("dst_port", mode_or_first),
        transport_mode=("transport_layer", mode_or_first),
        highest_layer_mode=("highest_layer", mode_or_first)
    ).reset_index()

    ent_src_port = []
    ent_src_ip = []
    dom_frac = []
    for (dip, wid), sub in gb:
        pc = sub["src_port"].dropna()
        ent_src_port.append(entropy_from_counts(pc.value_counts().values.astype(float)) if not pc.empty else 0.0)
        ent_src_ip.append(entropy_from_counts(sub["src_ip"].astype(str).value_counts().values.astype(float)))
        vc = sub["highest_layer"].astype(str).value_counts(normalize=True)
        dom_frac.append(float(vc.iloc[0]) if len(vc)>0 else 0.0)
    agg["src_port_entropy"] = ent_src_port
    agg["src_ip_entropy"] = ent_src_ip
    agg["highest_layer_dom_frac"] = dom_frac
    agg["dst_port_bucket"] = agg["dst_port_mode"].apply(port_bucket)
    agg["file_tag"] = file_tag
    agg["label"] = (agg["attack_frac"] >= 0.40).astype(int)
    return agg

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["file_tag","dst_ip","win_id"]).reset_index(drop=True)
    df["udp_to_tcp_ratio"] = df["frac_udp"]/(df["frac_tcp"]+1e-6)
    def per_group(g):
        g = g.sort_values("win_id")
        for base in ["packets","unique_src_ips","src_ip_entropy","mean_len","frac_udp","frac_tcp"]:
            g[f"{base}_lag1"] = g[base].shift(1)
            g[f"{base}_rollmean3"] = g[base].rolling(3, min_periods=1).mean().shift(1)
            g[f"{base}_rollstd3"] = g[base].rolling(3, min_periods=2).std().shift(1)
            g[f"{base}_z3"] = (g[base]-g[f"{base}_rollmean3"])/(g[f"{base}_rollstd3"]+1e-6)
            g[f"{base}_delta"] = g[base]-g[f"{base}_lag1"]
        return g
    df = df.groupby(["file_tag","dst_ip"], group_keys=False).apply(per_group)
    df["burst_packets_gt2x"] = (df["packets"] > 2.0*(df["packets_rollmean3"].fillna(df["packets"].median()))).astype(int)
    return df
