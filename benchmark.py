import numpy as np
from sklearn.metrics import r2_score
import pandas as pd

def display_results(results):
    print("Benchmark Results:\n")
    for model_name, res in results.items():
        line = f"{model_name:15} | R²: {res['r2']:.4f}"
        if "NLL" in res:
            line += f"\t | NLL: {res['NLL']:.2f}"
        print(line)


def score_r2(y, y_pred, r2_baseline, sample_weights=None):
    return r2_score(y, y_pred, sample_weight=sample_weights)


def score_mle(y, mean, std, sample_weights=None):
    """Compute Gaussian negative log-likelihood given mean and std."""
    # Ensure std is positive to avoid log(0) issues
    std = np.maximum(std, 1e-10)
    var = std**2
    
    # Gaussian negative log-likelihood formula:
    # NLL = 0.5 * [ (y - μ)²/σ² + log(2πσ²) ]
    nll_terms = 0.5 * ((y - mean) ** 2 / var + np.log(2 * np.pi * var))
    
    if sample_weights is not None:
        return np.sum(nll_terms * sample_weights)
    return np.sum(nll_terms)

def run_benchmark(
    models,
    df,
    feature_names,
    cat_feature_names,
    responder_name,
    sample_weights=None,
    r2_baseline="train_mean",
    train_test_split_ratio=0.8,
):

    split_idx = int(len(df) * train_test_split_ratio)
    train_df, val_df = df.iloc[:split_idx], df.iloc[split_idx:]
    sw_train, sw_val = (
        (sample_weights[:split_idx], sample_weights[split_idx:])
        if sample_weights is not None else (None, None)
    )

    results = {}

    for model_name, conf in models.items():
        model, is_mle = conf["model"], conf["mle"]

        # --- train ---
        model.fit(train_df[feature_names], train_df[responder_name])

        # --- predictions ---
        preds = model.predict(val_df[feature_names])

        # --- results dict ---
        res = {
            "r2": score_r2(val_df[responder_name], preds, r2_baseline, sw_val),
            "preds": preds,
        }

        # --- NLL if MLE model ---
        if is_mle:
            dist = model.pred_dist(val_df[feature_names])
            res["NLL"] = score_mle(
                val_df[responder_name].values,
                dist["loc"],
                dist["scale"],
                sw_val,
            )

        results[model_name] = res

    return results
