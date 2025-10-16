
import json, zipfile, pickle
from pathlib import Path
import click
import pandas as pd
from rich.console import Console
from rich.table import Table

from .io import read_csv_from_zip, normalize_columns, coerce_types
from .windowing import build_packet_windows, build_time_windows, add_temporal_features
from .features import build_preprocessor, CATEGORICAL_COLS, NUMERIC_COLS
from .models import build_sklearn_model
from .metrics import evaluate_with_lowfpr

console = Console()

DEFAULT_READ_PLAN = {
    "CSV Files/Normal Traffic Formatted.csv": 200_000,
    "CSV Files/LoicUDP.csv": 100_000,
    "CSV Files/LoicTCP.csv": 50_000,
    "CSV Files/Combined.csv": 200_000,
    "CSV Files/NewComb2.csv": 150_000,
    "TestingData.csv": 150_000,
    "Data.csv": 10_000,
    "CSV Files/LiveAnn.csv": 5_000,
}

TRAIN_FILES = {"Combined.csv", "Normal Traffic Formatted.csv", "LoicUDP.csv", "LoicTCP.csv"}
TEST_FILES  = {"NewComb2.csv", "TestingData.csv"}

def _matches_include(path: str, include):
    if not include:
        return True
    base = Path(path).name
    return any(base == inc.strip() for inc in include)

def build_dataset(zip_path: Path, window_size: int = 200, time_secs: int | None = None, include=None) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for path, nrows in DEFAULT_READ_PLAN.items():
            if path not in z.namelist():
                continue
            if not _matches_include(path, include):
                continue
            df = read_csv_from_zip(z, path, nrows=nrows)
            df = normalize_columns(df); df = coerce_types(df)
            feat = None
            if time_secs is not None and "time" in df.columns:
                feat = build_time_windows(df, file_tag=Path(path).name, secs=time_secs)
            if feat is None:
                feat = build_packet_windows(df, file_tag=Path(path).name, window_size=window_size)
            frames.append(feat)
    if not frames:
        raise click.ClickException("No frames built — check `--include` and ZIP contents.")
    ds = pd.concat(frames, ignore_index=True)
    ds["split"] = ds["file_tag"].apply(lambda f: "train" if f in TRAIN_FILES else ("test" if f in TEST_FILES else "ignore"))
    ds = add_temporal_features(ds)
    return ds

@click.group()
def cli():
    pass

@cli.command()
@click.option("--zip", "zip_path", type=click.Path(exists=True), default="data/Ann (1).zip")
@click.option("--out", "out_dir", type=click.Path(), default="artifacts")
@click.option("--model", "model_type", type=click.Choice(["lr","hgb"]), default="lr")
@click.option("--window", "window_size", type=int, default=200)
@click.option("--time-secs", "time_secs", type=int, default=None)
@click.option("--include", type=str, default=None)
def train(zip_path, out_dir, model_type, window_size, time_secs, include):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    include_list = [s.strip() for s in include.split(",")] if include else None
    ds = build_dataset(Path(zip_path), window_size=window_size, time_secs=time_secs, include=include_list)
    X_cols = CATEGORICAL_COLS + NUMERIC_COLS
    X = ds[X_cols].copy(); y = ds["label"].astype(int).values
    X_train = X[ds["split"]=="train"]; y_train = y[ds["split"]=="train"]
    X_test  = X[ds["split"]=="test"];  y_test  = y[ds["split"]=="test"]
    if len(set(y_train)) < 2:
        raise click.ClickException("Train windows have a single class. Use `--include` to add both normal and attack files, or run `cv`.")
    pre = build_preprocessor(); clf = build_sklearn_model(model_type)
    from sklearn.pipeline import Pipeline; pipe = Pipeline([("prep", pre), ("clf", clf)])
    console.log("[blue]Training model...[/blue]"); pipe.fit(X_train, y_train)
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba(X_test)[:,1]
    else:
        from sklearn.preprocessing import MinMaxScaler
        scores = pipe.decision_function(X_test).reshape(-1,1); proba = MinMaxScaler().fit_transform(scores).ravel()
    res = evaluate_with_lowfpr(y_test, proba, fpr_cap=0.01)
    pickle.dump(pipe, open(out / "model.pkl", "wb"))
    ds.to_csv(out / "window_features.csv.gz", index=False, compression="gzip")
    with open(out / "metrics.txt","w",encoding="utf-8") as f:
        for k,v in res.items(): f.write(f"{k}: {v}\n")
    table = Table(title="Test Metrics"); 
    for k in ["roc_auc","pr_auc","f1@0.5","bal_acc@0.5","thr_lowFPR","TPR@FPR<=1%","FPR@chosen","f1@lowFPR","bal_acc@lowFPR"]:
        table.add_row(k, str(round(res[k],4) if isinstance(res[k], float) else res[k]))
    console.print(table); console.log(f"[green]Saved model → {out/'model.pkl'}[/green]")

@cli.command()
@click.option("--zip", "zip_path", type=click.Path(exists=True), default="data/Ann (1).zip")
@click.option("--window", "window_size", type=int, default=200)
@click.option("--time-secs", "time_secs", type=int, default=None)
@click.option("--include", type=str, default=None)
@click.option("--model", "model_type", type=click.Choice(["lr","hgb"]), default="lr")
def cv(zip_path, window_size, time_secs, include, model_type):
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler
    import numpy as np
    include_list = [s.strip() for s in include.split(",")] if include else None
    ds = build_dataset(Path(zip_path), window_size=window_size, time_secs=time_secs, include=include_list)
    ds = ds.dropna(subset=["dst_ip"]).reset_index(drop=True)
    X_cols = CATEGORICAL_COLS + NUMERIC_COLS
    X = ds[X_cols].copy(); y = ds["label"].astype(int).values; groups = ds["dst_ip"].astype(str).values
    pre = build_preprocessor(); gkf = GroupKFold(n_splits=5); results = []
    for k, (tr, va) in enumerate(gkf.split(X, y, groups)):
        y_tr, y_va = y[tr], y[va]
        if len(set(y_tr)) < 2:
            from sklearn.ensemble import IsolationForest
            pipe = Pipeline([("prep", pre), ("clf", IsolationForest(n_estimators=300, random_state=42, n_jobs=-1))])
            maj = int(pd.Series(y_tr).mode()[0]); X_tr = X.iloc[tr][y_tr==maj]; pipe.fit(X_tr)
            scores = -pipe.named_steps["clf"].score_samples(pipe.named_steps["prep"].transform(X.iloc[va]))
            proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        else:
            clf = build_sklearn_model(model_type); pipe = Pipeline([("prep", pre), ("clf", clf)])
            pipe.fit(X.iloc[tr], y_tr)
            if hasattr(pipe.named_steps["clf"], "predict_proba"):
                proba = pipe.predict_proba(X.iloc[va])[:,1]
            else:
                scores = pipe.decision_function(X.iloc[va]).reshape(-1,1)
                proba = MinMaxScaler().fit_transform(scores).ravel()
        res = evaluate_with_lowfpr(y[va], proba, fpr_cap=0.01); results.append(res)
        console.log(f"Fold {k+1}: ROC-AUC={res['roc_auc']:.3f} PR-AUC={res['pr_auc']:.3f} TPR@1%FPR={res['TPR@FPR<=1%']:.3f}")
    import numpy as np; keys = list(results[0].keys())
    mean = {k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print(json.dumps({"n_folds": len(results), "mean": mean, "per_fold": results}, indent=2))

@cli.command()
@click.option("--zip", "zip_path", type=click.Path(exists=True), default="data/Ann (1).zip")
@click.option("--out", "out_dir", type=click.Path(), default="artifacts")
@click.option("--dst-ip", "dst_ip", type=str, default=None)
@click.option("--window", "window_size", type=int, default=200)
@click.option("--time-secs", "time_secs", type=int, default=None)
@click.option("--include", type=str, default=None)
def stream(zip_path, out_dir, dst_ip, window_size, time_secs, include):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model_p = out / "model.pkl"
    if not model_p.exists():
        raise click.ClickException("No model.pkl found. Run `train` first.")
    pipe = pickle.load(open(model_p, "rb"))
    include_list = [s.strip() for s in include.split(",")] if include else None
    ds = build_dataset(Path(zip_path), window_size=window_size, time_secs=time_secs, include=include_list)
    ds = ds.sort_values(["file_tag","dst_ip","win_id"])
    if dst_ip:
        ds = ds[ds["dst_ip"]==dst_ip]
    X_cols = CATEGORICAL_COLS + NUMERIC_COLS
    for _, row in ds.iterrows():
        x = row[X_cols].to_frame().T
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            score = float(pipe.predict_proba(x)[:,1][0])
        else:
            score = float(pipe.decision_function(x)[0])
        label = int(score >= 0.8951)
        if label == 1:
            console.log(f"[bold red]ALERT[/bold red] dst={row['dst_ip']} win={row['win_id']} score={score:.3f} tag={row['file_tag']}")

if __name__ == "__main__":
    cli()
