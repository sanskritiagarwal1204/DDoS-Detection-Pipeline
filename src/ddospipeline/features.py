
from typing import List
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

CATEGORICAL_COLS: List[str] = ["dst_port_bucket", "transport_mode", "highest_layer_mode"]
NUMERIC_COLS: List[str] = [
    "packets","mean_len","std_len","mean_rate",
    "frac_udp","frac_tcp","unique_src_ips","unique_src_ports",
    "src_port_entropy","src_ip_entropy","highest_layer_dom_frac",
    "udp_to_tcp_ratio",
    "packets_lag1","packets_rollmean3","packets_rollstd3","packets_z3","packets_delta",
    "unique_src_ips_lag1","unique_src_ips_rollmean3","unique_src_ips_rollstd3","unique_src_ips_z3","unique_src_ips_delta",
    "src_ip_entropy_lag1","src_ip_entropy_rollmean3","src_ip_entropy_rollstd3","src_ip_entropy_z3","src_ip_entropy_delta",
    "mean_len_lag1","mean_len_rollmean3","mean_len_rollstd3","mean_len_z3","mean_len_delta",
    "frac_udp_lag1","frac_udp_rollmean3","frac_udp_rollstd3","frac_udp_z3","frac_udp_delta",
    "frac_tcp_lag1","frac_tcp_rollmean3","frac_tcp_rollstd3","frac_tcp_z3","frac_tcp_delta",
    "burst_packets_gt2x"
]

def build_preprocessor():
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))])
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    return ColumnTransformer([("cat", cat_pipe, CATEGORICAL_COLS),
                              ("num", num_pipe, NUMERIC_COLS)],
                             remainder="drop")
