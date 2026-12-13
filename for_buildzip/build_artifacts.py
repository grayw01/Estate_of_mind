"""Build the artifacts the Lambda loads. Run from the project folder:

    python build_artifacts.py --train happiness_wdi_clean_140_knn.csv \
        --serve happiness_all_wdi_final.csv --model model2_randomforest.joblib

--train  the table the model was trained on (used ONLY for the scaler numbers,
         the sanity check and the importance step)
--serve  the full table the app looks rows up in (all countries and years)
--model  the trained model, copied unchanged to build/model.joblib

If build/top_features.json already exists, the slow importance step is skipped
and the saved nine features are kept. Delete that file to recompute.

Outputs in build/:
    model.joblib, scaler.json, features.npy, index.json, top_features.json
    importance_report.csv  (only written when importance is computed)
"""
import argparse
import json
import os
import shutil

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

ID_COLS = ["Country name", "region", "iso", "year", "Life Ladder"]
TARGET = "Life Ladder"
N_EDITABLE = 9

# 2025 countries with no real survey score. Their Life Ladder in the serve
# file is a guess, so the app shows "n/a" for the actual score.
NO_SCORE_2025 = set(
    "BMU,CAF,CIV,COD,COG,CUB,CUW,DJI,DMA,EGY,ERI,FJI,FRO,FSM,GIB,GMB,GNB,GNQ,"
    "GRD,GRL,GUM,GUY,HKG,HTI,IMN,IRN,KGZ,KIR,KNA,KOR,LCA,LIE,MAC,MAF,MCO,MDA,"
    "MDV,MHL,MNP,NCL,NRU,PLW,PNG,PRI,PRK,PSE,PYF,QAT,RWA,SDN,SLB,SMR,SOM,SSD,"
    "STP,SUR,SVK,SXM,SYC,SYR,TCA,TKM,TLS,TON,TUR,TUV,VCT,VEN,VIR,VUT,WSM,YEM"
    .split(","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="happiness_wdi_clean_140_knn.csv")
    ap.add_argument("--serve", default="happiness_all_wdi_final.csv")
    ap.add_argument("--model", default="model2_randomforest.joblib")
    ap.add_argument("--out", default="build")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if sklearn.__version__ != "1.6.1":
        print(f"WARNING: scikit-learn is {sklearn.__version__}, the model was "
              "saved with 1.6.1. Install 1.6.1 for a faithful check.")

    tr = pd.read_csv(a.train)
    allrows = pd.read_csv(a.serve).reset_index(drop=True)
    if list(tr.columns) != list(allrows.columns):
        raise SystemExit("Column mismatch between training and serve files.")

    features = [c for c in tr.columns if c not in ID_COLS]
    model = joblib.load(a.model)
    if model.n_features_in_ != len(features):
        raise SystemExit(f"Model expects {model.n_features_in_} features, "
                         f"CSV has {len(features)}.")

    # ---- checks on the serve table ----
    if allrows["iso"].isna().any():
        raise SystemExit("Some rows have no iso code.")
    allrows["year"] = allrows["year"].astype(int)
    allrows["key"] = allrows["iso"] + "|" + allrows["year"].astype(str)
    if allrows["key"].duplicated().any():
        raise SystemExit("Duplicate country-year rows.")
    if allrows[features].isna().any().any():
        raise SystemExit("Serve table has missing feature values.")
    if tr[features].isna().any().any():
        raise SystemExit("Training table has missing feature values.")

    # ---- scaler: population std from the TRAINING rows only ----
    mean = tr[features].mean().values
    std = tr[features].std(ddof=0).replace(0, 1).values
    with open(f"{a.out}/scaler.json", "w") as f:
        json.dump({"features": features, "mean": mean.tolist(),
                   "std": std.tolist()}, f)

    # ---- sanity check: scaler + model reproduce the training fit ----
    z_tr = (tr[features].values - mean) / std
    resid = model.predict(z_tr) - tr[TARGET].values
    rmse = float(np.sqrt((resid ** 2).mean()))
    print(f"In-sample RMSE on training rows: {rmse:.3f} (expect about 0.28)")
    if rmse > 0.5:
        raise SystemExit("RMSE too high: wrong model/data pairing or scaler.")

    # ---- raw feature table (the Lambda standardizes at request time) ----
    # Row order here defines the row numbers used in index.json.
    np.save(f"{a.out}/features.npy", allrows[features].values.astype(np.float64))

    # ---- index.json ----
    rows_map, actual = {}, {}
    for i, (k, v, y, iso) in enumerate(zip(
            allrows["key"], allrows[TARGET], allrows["year"], allrows["iso"])):
        rows_map[k] = i
        hide = pd.isna(v) or (y == 2025 and iso in NO_SCORE_2025)
        actual[k] = None if hide else round(float(v), 3)

    countries = []
    for iso, g in allrows.groupby("iso"):
        latest = g.sort_values("year").iloc[-1]
        countries.append({"iso": iso, "name": latest["Country name"],
                          "years": sorted(int(y) for y in g["year"])})
    countries.sort(key=lambda c: c["name"])
    with open(f"{a.out}/index.json", "w") as f:
        json.dump({"countries": countries, "rows": rows_map,
                   "actual": actual}, f)

    # ---- the nine editable features: compute once, then keep ----
    top_path = f"{a.out}/top_features.json"
    lo = allrows[features].min()
    hi = allrows[features].max()

    if os.path.exists(top_path):
        with open(top_path) as f:
            old = json.load(f)["features"]
        missing = [t["name"] for t in old if t["name"] not in features]
        if missing:
            raise SystemExit(f"Saved features not in the data: {missing}")
        top = [{**t, "lo": float(lo[t["name"]]), "hi": float(hi[t["name"]])}
               for t in old]
        print("top_features.json already exists, so importance was skipped. "
              "Delete it to recompute.")
    else:
        # Permutation importance on held-out countries: refit a clone of the
        # model on 4/5 of the countries, shuffle each feature on the other 1/5.
        X = z_tr
        y = tr[TARGET].values
        groups = tr["iso"].values
        imp = np.zeros(len(features))
        for k, (i_tr, i_te) in enumerate(
                GroupKFold(n_splits=5).split(X, y, groups), 1):
            m = clone(model).set_params(n_jobs=-1, random_state=42)
            m.fit(X[i_tr], y[i_tr])
            pi = permutation_importance(
                m, X[i_te], y[i_te], scoring="neg_mean_squared_error",
                n_repeats=5, random_state=0, n_jobs=-1)
            imp += pi.importances_mean
            print(f"fold {k}/5 done")
        imp /= 5

        corr = [float(np.corrcoef(tr[c], tr[TARGET])[0, 1]) for c in features]
        rep = (pd.DataFrame({"feature": features,
                             "perm_importance_mse": imp,
                             "corr_with_ladder": corr})
                 .sort_values("perm_importance_mse", ascending=False))
        rep.insert(0, "rank", range(1, len(rep) + 1))
        rep.to_csv(f"{a.out}/importance_report.csv", index=False)

        print("\nTop 20 by held-out permutation importance "
              "(increase in MSE when shuffled):")
        print(rep.head(20).to_string(index=False,
                                     float_format=lambda v: f"{v:.4f}"))
        top = [{"name": r.feature, "lo": float(lo[r.feature]),
                "hi": float(hi[r.feature]),
                "importance": float(r.perm_importance_mse)}
               for r in rep.head(N_EDITABLE).itertuples()]

    with open(top_path, "w") as f:
        json.dump({"features": top}, f)

    # ---- the model is copied unchanged ----
    shutil.copy(a.model, f"{a.out}/model.joblib")

    print(f"\nEditable features ({len(top)}):")
    for t in top:
        print(f"  {t['name']}  (range {t['lo']:.4g} to {t['hi']:.4g})")
    print(f"\nrows: {len(allrows)}, countries: {len(countries)}")
    print(f"Artifacts written to {a.out}/")


if __name__ == "__main__":
    main()
