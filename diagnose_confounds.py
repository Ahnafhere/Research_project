"""Why do WiAR models fail on unseen people? Two person-specific cues in the input.

1. The static subcarrier profile (each recording's time-averaged CSI amplitude).
   If it identifies the volunteer but not the activity, a model can latch onto
   who is in the room instead of what they do.
2. The recording length. If it depends on the volunteer rather than the
   activity, centre crop/pad to a fixed length leaks the session into the input.

Usage:
  python diagnose_confounds.py --data data/wiar_350.npz --out results/confounds.json
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def eta_squared(values, groups):
    """Share of the variance of `values` explained by group membership (one-way ANOVA)."""
    grand = values.mean()
    total = ((values - grand) ** 2).sum()
    between = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return float(between / total)


def cv_accuracy(features, labels, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, features, labels, cv=cv).mean())


def handcrafted(X):
    """Simple per-recording features that ignore the static profile: per-subcarrier
    motion (std over time, mean absolute step) and a 20-segment motion envelope."""
    S = X - X.mean(axis=1, keepdims=True)
    env = np.abs(S).mean(axis=2)[:, :340].reshape(len(X), 20, 17).mean(axis=2)
    env = env / (env.sum(axis=1, keepdims=True) + 1e-9)
    return np.hstack([S.std(axis=1), np.abs(np.diff(X, axis=1)).mean(axis=1), env])


def person_transfer(X, y, vol, seed=0):
    """Does a classifier that works within one person transfer to another person?
    Also checks for a label mix-up between volunteer groups: a mix-up would show as each
    true class being predicted as one consistent other class."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    F = handcrafted(X)

    def rf():
        return RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=seed)

    within = {v: float(cross_val_score(rf(), F[vol == v], y[vol == v],
                                       cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean())
              for v in np.unique(vol)}
    groups = {"ABC": ["A", "B", "C"], "DEF": ["D", "E", "F"], "GHIJ": ["G", "H", "I", "J"]}
    pairs = [("GH", "IJ"), ("IJ", "GH"), ("AB", "C"), ("DE", "F"), ("GHIJ", "ABC"), ("GHIJ", "DEF"),
             ("ABC", "GHIJ"), ("DEF", "GHIJ"), ("ABC", "DEF"), ("DEF", "ABC")]
    across = {}
    for tr, te in pairs:
        a, b = np.isin(vol, groups.get(tr, list(tr))), np.isin(vol, groups.get(te, list(te)))
        pred = rf().fit(F[a], y[a]).predict(F[b])
        cm = confusion_matrix(y[b], pred, labels=range(16))
        top = cm.argmax(axis=1)
        across[f"{tr}->{te}"] = {
            "accuracy": float((pred == y[b]).mean()),
            "distinct_classes_predicted": int(len(np.unique(pred))),
            "share_of_predictions_in_top2_classes": float(np.sort(np.bincount(pred, minlength=16))[-2:].sum() / len(pred)),
            "distinct_top_predicted_class_over_true_classes": int(len(np.unique(top))),
        }
    return within, across


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiar_350.npz")
    ap.add_argument("--out", default="results/confounds.json")
    args = ap.parse_args()
    d = np.load(args.data)
    X, y, vol, raw_len = d["X"], d["y"], d["vol"], d["raw_len"].astype(float)

    static = X.mean(axis=1)                                   # (N, 30) time-averaged profile
    dynamic = np.abs(X - X.mean(axis=1, keepdims=True)).mean(axis=1)  # (N, 30) motion per subcarrier
    res = {
        "n_samples": int(len(y)),
        "chance_volunteer": float(np.max(np.bincount(np.unique(vol, return_inverse=True)[1])) / len(y)),
        "chance_activity": float(np.max(np.bincount(y)) / len(y)),
        "static_profile_predicts_volunteer": cv_accuracy(static, vol),
        "static_profile_predicts_activity": cv_accuracy(static, y),
        "dynamic_profile_predicts_volunteer": cv_accuracy(dynamic, vol),
        "dynamic_profile_predicts_activity": cv_accuracy(dynamic, y),
        "log_length_variance_explained_by_volunteer": eta_squared(np.log(raw_len), vol),
        "log_length_variance_explained_by_activity": eta_squared(np.log(raw_len), y),
        "per_volunteer": {
            v: {"n": int((vol == v).sum()),
                "median_raw_length": float(np.median(raw_len[vol == v])),
                "mean_db": float(X[vol == v].mean()),
                "mean_within_recording_temporal_sd_db": float(X[vol == v].std(axis=1).mean())}
            for v in np.unique(vol)},
    }
    within, across = person_transfer(X, y, vol)
    res["handcrafted_rf_within_volunteer_cv"] = within
    res["handcrafted_rf_across_volunteers"] = across
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)

    print(f"Samples: {res['n_samples']} (5-fold stratified CV, logistic regression on 30 features)")
    print(f"Static profile -> volunteer: {res['static_profile_predicts_volunteer']:.3f} "
          f"(chance {res['chance_volunteer']:.3f}); -> activity: {res['static_profile_predicts_activity']:.3f} "
          f"(chance {res['chance_activity']:.3f})")
    print(f"Dynamic profile -> volunteer: {res['dynamic_profile_predicts_volunteer']:.3f}; "
          f"-> activity: {res['dynamic_profile_predicts_activity']:.3f}")
    print(f"log(recording length) variance explained: by volunteer "
          f"{res['log_length_variance_explained_by_volunteer']:.2f}, by activity "
          f"{res['log_length_variance_explained_by_activity']:.2f}")
    print("| Volunteer | n | median raw length | mean dB | mean temporal SD (dB) |")
    print("|---|---|---|---|---|")
    for v, r in res["per_volunteer"].items():
        print(f"| {v} | {r['n']} | {r['median_raw_length']:.0f} | {r['mean_db']:.2f} | "
              f"{r['mean_within_recording_temporal_sd_db']:.2f} |")
    print("\nRandom forest on hand-made motion features (static profile removed)")
    print("Within one volunteer (5-fold CV):",
          ", ".join(f"{v} {a * 100:.0f}%" for v, a in within.items()))
    print("| Train -> test volunteers | Accuracy | Classes predicted | Predictions in top-2 classes | "
          "Distinct top prediction over 16 true classes |")
    print("|---|---|---|---|---|")
    for k, r in across.items():
        print(f"| {k} | {r['accuracy'] * 100:.1f}% | {r['distinct_classes_predicted']} | "
              f"{r['share_of_predictions_in_top2_classes'] * 100:.0f}% | "
              f"{r['distinct_top_predicted_class_over_true_classes']} |")


if __name__ == "__main__":
    main()
