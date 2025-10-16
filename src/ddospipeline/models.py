
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

def build_sklearn_model(model_type: str):
    model_type = model_type.lower()
    if model_type == "lr":
        clf = LogisticRegression(max_iter=3000, n_jobs=None)
    elif model_type == "hgb":
        clf = HistGradientBoostingClassifier(max_depth=None, learning_rate=0.15,
                                             max_leaf_nodes=31, min_samples_leaf=20,
                                             l2_regularization=0.0, random_state=42)
    elif model_type == "oneclass":
        clf = IsolationForest(n_estimators=300, random_state=42, n_jobs=-1)
    else:
        raise ValueError("Unknown model_type: use 'lr', 'hgb', or 'oneclass'")
    return clf
