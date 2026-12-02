"""
XGBoost for the XGBoost website tab, plus the comparison of every supervised
model on the site. Run after naive_bayes.py, decision_tree.py, adaboost.py and
gradient_boosting.py (it reads their saved test predictions where available).

(Named xgboost_model.py, not xgboost.py, so it does not shadow the xgboost
package on import.)

Task, split and features are the same as adaboost.py / gradient_boosting.py:
predict reception class (Low / Medium / High) from attributes known before
release; numeric columns as is, genres as 0/1, and original_language,
primary_country, release_season one-hot encoded (encoder fit on training rows).

Early stopping needs a validation set that is separate from BOTH the training
rows the trees are fit on and the testing set. The 1,371 training movies are
split (stratified, 80/20) into a fitting set and a validation set; the 457
testing movies are untouched until the very end.

Tuning: max_depth x learning_rate, each with early stopping (stop after 50
rounds without improvement in validation log-loss), then a sweep of the two
regularization knobs (lambda: L2 penalty on leaf weights; gamma: penalty per
extra leaf) at the best depth / learning rate.

Outputs:
  data/prepared/xgb_labeled.csv, xgb_fit.csv, xgb_validation.csv, xgb_test.csv
  data/prepared/predictions/xgboost.csv
  data/prepared/model_comparison.csv
  website/assets/img/xgboost/*.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

from supervised_prep import (ROOT, PREP_DIR, SEED, CLASSES, ACCENT_GOLD, ACCENT_RED, load_labeled, split_ids,
                             save_table_image, save_split_image, plot_confusion, save_predictions)
from adaboost import raw_frame, encode, CATEGORICAL
import naive_bayes
import decision_tree

IMG_DIR = ROOT / "website" / "assets" / "img" / "xgboost"
IMG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

DARK = "#241f38"
DEPTHS = [2, 3, 4, 6]
LEARNING_RATES = [0.03, 0.1, 0.3]
LAMBDAS = [0, 1, 5, 20, 50]
GAMMAS = [0, 0.5, 1, 2, 5]
PATIENCE = 50
MAX_ROUNDS = 2000


def savefig(name):
    plt.savefig(IMG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {name}")


# ---------------------------------------------------------------- concept figures

def concept_regularization():
    """Left: lambda shrinks leaf weights w* = -G / (H + lambda). Right: gamma prunes weak splits."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lam = np.linspace(0, 30, 300)
    ax = axes[0]
    # squared-error-style leaf: G = -(sum of residuals), H = number of rows; same mean residual 1.0
    for n, c in [(5, ACCENT_RED), (20, ACCENT_GOLD), (100, DARK)]:
        ax.plot(lam, n / (n + lam), color=c, lw=2.5, label=f"leaf with {n} rows")
    ax.axvline(1, ls=":", color="grey")
    ax.text(1.4, 0.25, "xgboost default\nlambda = 1", fontsize=9, color="grey")
    ax.set_xlabel("lambda (L2 penalty on leaf weights)")
    ax.set_ylabel("leaf weight / unpenalized weight")
    ax.set_title("lambda shrinks every leaf's output toward 0:\nw* = -G / (H + lambda).  Small leaves shrink the most")
    ax.legend()

    ax = axes[1]
    gains = pd.Series({"split A\n(runtime)": 6.2, "split B\n(animation)": 3.1, "split C\n(budget)": 1.4,
                       "split D\n(month)": 0.6, "split E\n(country)": 0.25})
    gamma = 1.0
    colors = [ACCENT_RED if g > gamma else "#c9b27a" for g in gains]
    bars = ax.bar(gains.index, gains.values, color=colors, edgecolor=DARK)
    ax.axhline(gamma, color=DARK, lw=2.5, ls="--")
    ax.text(4.45, gamma + 0.15, f"gamma = {gamma}", ha="right", fontsize=10)
    for b, g in zip(bars, gains):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.12, "kept" if g > gamma else "pruned", ha="center",
                fontsize=9, color=ACCENT_RED if g > gamma else "grey")
    ax.set_ylabel("loss reduction (gain) from the split")
    ax.set_title("gamma is a price per extra leaf:\na split is kept only if its gain beats gamma (illustrative)")
    plt.tight_layout()
    savefig("concept_regularization.png")


def concept_gb_vs_xgb():
    rows = [
        ["Objective", "loss only", "loss + gamma x (#leaves) + 1/2 lambda x sum(w^2)"],
        ["How trees are grown", "first-order (gradient) fit", "second-order (gradient + Hessian) gain"],
        ["Leaf values", "average residual in the leaf", "-G / (H + lambda), shrunk toward 0"],
        ["Pruning", "max_depth / min samples", "gamma: drop splits whose gain < gamma"],
        ["Stopping", "fixed n_estimators", "early stopping on a validation set"],
        ["Extras", "subsample", "column subsampling, missing-value routing, parallel, fast histogram splits"],
    ]
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["", "Gradient boosting", "XGBoost adds"], loc="center", cellLoc="left",
                 colWidths=[0.18, 0.3, 0.52])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor(ACCENT_RED)
            cell.set_text_props(color="#f0e6c8", weight="bold")
        else:
            cell.set_facecolor("#f5ecd6" if r % 2 == 0 else "#ffffff")
            if c == 0:
                cell.set_text_props(weight="bold")
    ax.set_title("What XGBoost adds on top of gradient boosting", fontsize=13, weight="bold")
    savefig("concept_gb_vs_xgb.png")


# ---------------------------------------------------------------- helpers

def make_model(depth, lr, lam=1.0, gamma=0.0):
    return xgb.XGBClassifier(n_estimators=MAX_ROUNDS, max_depth=depth, learning_rate=lr, reg_lambda=lam,
                             gamma=gamma, subsample=0.9, colsample_bytree=0.8, objective="multi:softprob",
                             eval_metric="mlogloss", early_stopping_rounds=PATIENCE, random_state=SEED,
                             n_jobs=4, tree_method="hist")


def fit_eval(m, Xf, yf, Xv, yv):
    m.fit(Xf, yf, eval_set=[(Xf, yf), (Xv, yv)], verbose=False)
    return accuracy_score(yv, m.predict(Xv)), m.best_iteration + 1, m.best_score


# ---------------------------------------------------------------- main

def main():
    print("Concept figures...")
    concept_regularization()
    concept_gb_vs_xgb()

    df = load_labeled()
    y = df["reception_class"]
    le = LabelEncoder().fit(CLASSES)          # xgboost wants 0..K-1 labels
    train_ids, test_ids = split_ids(df)
    tr, te = df["id"].isin(train_ids).values, df["id"].isin(test_ids).values

    fit_ids, val_ids = train_test_split(df.loc[tr, "id"], test_size=0.2, stratify=y[tr], random_state=SEED)
    fi, va = df["id"].isin(fit_ids).values, df["id"].isin(val_ids).values
    assert not (fi & va).any() and not (fi & te).any() and not (va & te).any()
    assert (fi | va).sum() == tr.sum()

    raw = raw_frame(df)
    X, onehot, _ = encode(raw, tr)
    labeled = pd.concat([df[["id", "title"]], X, y], axis=1)
    labeled.to_csv(PREP_DIR / "xgb_labeled.csv", index=False)
    labeled[fi].to_csv(PREP_DIR / "xgb_fit.csv", index=False)
    labeled[va].to_csv(PREP_DIR / "xgb_validation.csv", index=False)
    labeled[te].to_csv(PREP_DIR / "xgb_test.csv", index=False)
    print(f"  {len(df)} movies, {X.shape[1]} features; fit {fi.sum()}, validation {va.sum()}, test {te.sum()}")

    before = raw[["title", "budget_musd", "runtime"] + CATEGORICAL].join(y)
    save_table_image(before, IMG_DIR / "data_before.png", "Before: three categorical text columns (sample)",
                     float_fmt="{:.1f}")
    show = ["title", "original_language", "original_language_en", "original_language_other", "primary_country",
            "primary_country_US", "primary_country_GB", "release_season", "release_season_fall"]
    oh_view = pd.concat([raw[["title"] + CATEGORICAL], onehot], axis=1)[show]
    save_table_image(oh_view, IMG_DIR / "data_onehot.png", "One-hot step: each text value becomes its own 0/1 column",
                     max_cols=12)
    show2 = ["title", "budget_musd", "runtime", "release_year", "original_language_en", "primary_country_US",
             "release_season_summer", "genre_drama", "genre_animation", "reception_class"]
    save_table_image(labeled[show2], IMG_DIR / "data_after.png",
                     f"After: all-numeric labeled data ({X.shape[1]} features, sample shown)", float_fmt="{:.1f}")
    small = ["id", "title", "budget_musd", "runtime", "original_language_en", "genre_drama", "reception_class"]
    save_table_image(labeled[fi][small], IMG_DIR / "fit_sample.png",
                     f"Training set, fitting part ({fi.sum()} movies)", max_rows=5, float_fmt="{:.1f}")
    save_table_image(labeled[va][small], IMG_DIR / "validation_sample.png",
                     f"Training set, validation part for early stopping ({va.sum()} movies)", max_rows=5,
                     float_fmt="{:.1f}")
    save_table_image(labeled[te][small], IMG_DIR / "test_sample.png",
                     f"Testing set ({te.sum()} movies, used once at the end)", max_rows=5, float_fmt="{:.1f}")
    save_split_image(y[tr], y[te], IMG_DIR / "train_test_split.png",
                     "Stratified 75 / 25 split (same movies as every supervised tab)")

    Xf, Xv, Xt = X[fi], X[va], X[te]
    yf, yv, yt = le.transform(y[fi]), le.transform(y[va]), le.transform(y[te])

    # ---- tuning 1: depth x learning rate, each with early stopping
    print("\nTuning max_depth x learning_rate (early stopping on validation)...")
    res = []
    for d in DEPTHS:
        for lr in LEARNING_RATES:
            acc, n, ll = fit_eval(make_model(d, lr), Xf, yf, Xv, yv)
            res.append({"max_depth": d, "learning_rate": lr, "val_acc": acc, "rounds": n, "val_logloss": ll})
            print(f"  depth {d} lr {lr:<4}: stopped at {n:>4} rounds, val log-loss {ll:.4f}, val acc {acc:.3f}")
    res = pd.DataFrame(res)
    best = res.sort_values(["val_acc", "val_logloss"], ascending=[False, True]).iloc[0]
    bd, blr = int(best.max_depth), float(best.learning_rate)
    print(f"  best depth/lr: {bd}, {blr} (val acc {best.val_acc:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, col, fmt, title in [(axes[0], "val_acc", ".3f", "Validation accuracy"),
                                (axes[1], "rounds", "d", "Rounds kept by early stopping")]:
        piv = res.pivot(index="max_depth", columns="learning_rate", values=col)
        sns.heatmap(piv, annot=True, fmt=fmt, ax=ax, cmap=sns.light_palette(ACCENT_RED, as_cmap=True), cbar=False)
        ax.set_title(title)
    plt.suptitle("Tuning 1: tree depth x learning rate (each cell trained with early stopping)", weight="bold")
    plt.tight_layout()
    savefig("tuning_depth_lr.png")

    # ---- tuning 2: regularization at the best depth / lr
    print("\nTuning regularization (lambda, gamma)...")
    reg = []
    for lam in LAMBDAS:
        for g in GAMMAS:
            acc, n, ll = fit_eval(make_model(bd, blr, lam, g), Xf, yf, Xv, yv)
            reg.append({"reg_lambda": lam, "gamma": g, "val_acc": acc, "rounds": n, "val_logloss": ll})
    reg = pd.DataFrame(reg)
    print(reg.pivot(index="reg_lambda", columns="gamma", values="val_acc").round(3))
    rbest = reg.sort_values(["val_acc", "val_logloss"], ascending=[False, True]).iloc[0]
    blam, bg = float(rbest.reg_lambda), float(rbest.gamma)
    print(f"  best lambda {blam}, gamma {bg}, val acc {rbest.val_acc:.3f}")

    plt.figure(figsize=(7.5, 4.6))
    piv = reg.pivot(index="reg_lambda", columns="gamma", values="val_acc")
    sns.heatmap(piv, annot=True, fmt=".3f", cmap=sns.light_palette(ACCENT_RED, as_cmap=True),
                cbar_kws={"label": "validation accuracy"})
    plt.xlabel("gamma (penalty per extra leaf)")
    plt.ylabel("lambda (L2 penalty on leaf weights)")
    plt.title(f"Tuning 2: regularization (max_depth {bd}, learning rate {blr})")
    plt.tight_layout()
    savefig("tuning_regularization.png")

    # ---- final model and early-stopping curve
    model = make_model(bd, blr, blam, bg)
    val_acc, n_best, _ = fit_eval(model, Xf, yf, Xv, yv)
    ev = model.evals_result()
    trn_ll, val_ll = ev["validation_0"]["mlogloss"], ev["validation_1"]["mlogloss"]
    stopped = len(val_ll)
    val_acc_curve = [accuracy_score(yv, model.predict(Xv, iteration_range=(0, k))) for k in range(1, stopped + 1)]
    print(f"\n  final: depth {bd}, lr {blr}, lambda {blam}, gamma {bg}; best round {n_best}, "
          f"ran {stopped} rounds, val acc {val_acc:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    r = np.arange(1, stopped + 1)
    ax = axes[0]
    ax.plot(r, trn_ll, color=ACCENT_GOLD, lw=2, label="fitting set")
    ax.plot(r, val_ll, color=ACCENT_RED, lw=2.5, label="validation set")
    ax.axvline(n_best, color=DARK, ls="--", label=f"best round = {n_best}")
    ax.axvspan(n_best, stopped, color="grey", alpha=0.12, label=f"{PATIENCE} rounds of patience, no improvement -> stop")
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("multi-class log-loss")
    ax.set_title("Early stopping: training loss keeps falling,\nvalidation loss bottoms out, so training stops")
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.plot(r, val_acc_curve, color=ACCENT_RED, lw=2)
    ax.axvline(n_best, color=DARK, ls="--")
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation accuracy as rounds are added")
    plt.tight_layout()
    savefig("early_stopping.png")

    pred = le.inverse_transform(model.predict(Xt))
    save_predictions("xgboost", df.loc[te, "id"].values, y[te].values, pred)
    acc = accuracy_score(y[te], pred)
    cm = confusion_matrix(y[te], pred, labels=CLASSES)
    print(f"  XGBoost test accuracy {acc:.3f}")
    print(classification_report(y[te], pred, labels=CLASSES, digits=3))
    print(cm)
    plot_confusion(cm, IMG_DIR / "cm_xgboost.png",
                   f"XGBoost ({n_best} rounds, depth {bd}, lr {blr})\naccuracy = {acc:.1%}")

    # feature importance (gain)
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    gain = (gain / gain.sum()).sort_values()
    top = gain.tail(15)
    plt.figure(figsize=(8, 6))
    plt.barh(top.index, top.values, color=ACCENT_RED)
    plt.xlabel("Share of total gain (average loss reduction when the feature is used to split)")
    plt.title("XGBoost feature importance (gain), top 15")
    plt.tight_layout()
    savefig("feature_importance.png")
    print(gain.sort_values(ascending=False).round(3).head(12).to_string())

    # ---- every supervised model on the same 457 test movies
    compare_all(df, y, tr, te, pred)
    print("Done.")


def compare_all(df, y, tr, te, xgb_pred):
    print("\nAll supervised models on the same test set...")
    ids = df.loc[te, "id"].values
    preds = {}

    nb_X = naive_bayes.build_features(df)
    preds["Naive Bayes (Multinomial)"] = MultinomialNB(alpha=1.0).fit(nb_X[tr], y[tr]).predict(nb_X[te])

    dt_X = decision_tree.build_features(df)
    t2 = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=15, random_state=SEED)
    preds["Decision tree (entropy, depth 4)"] = t2.fit(dt_X[tr], y[tr]).predict(dt_X[te])

    numeric = ["budget_musd", "runtime", "release_year", "release_month", "num_genres", "num_spoken_languages"]
    logit = make_pipeline(ColumnTransformer([("s", StandardScaler(), numeric)], remainder="passthrough"),
                          LogisticRegression(max_iter=5000))
    preds["Logistic regression (3-class)"] = logit.fit(dt_X[tr], y[tr]).predict(dt_X[te])

    for name, f in [("AdaBoost", "adaboost"), ("Gradient boosting", "gradient_boosting")]:
        p = pd.read_csv(PREP_DIR / "predictions" / f"{f}.csv").set_index("id").loc[ids]
        assert (p["actual"].values == y[te].values).all()
        preds[name] = p["predicted"].values
    preds["XGBoost"] = xgb_pred

    yt = y[te].values
    rows = []
    for name, p in preds.items():
        cm = confusion_matrix(yt, p, labels=CLASSES)
        rec = cm.diagonal() / cm.sum(1)
        hi_true, hi_pred = yt == "High", p == "High"
        rows.append({"model": name, "accuracy": accuracy_score(yt, p), "macro_f1": f1_score(yt, p, average="macro"),
                     "recall_low": rec[0], "recall_medium": rec[1], "recall_high": rec[2],
                     "high_vs_not_acc": (hi_true == hi_pred).mean(), "correct": int((p == yt).sum())})
    base = pd.Series(yt).value_counts(normalize=True).max()
    tab = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    tab.to_csv(PREP_DIR / "model_comparison.csv", index=False)
    print(tab.round(3).to_string(index=False))
    print(f"  baseline {base:.3f}")

    # agreement-based sanity: how often the top two disagree
    plt.figure(figsize=(9, 4.8))
    order = tab.sort_values("accuracy")
    colors = [ACCENT_RED if i == len(order) - 1 else ACCENT_GOLD for i in range(len(order))]
    plt.barh(order["model"], order["accuracy"], color=colors, edgecolor=DARK)
    for i, (a, c) in enumerate(zip(order["accuracy"], order["correct"])):
        plt.text(a + 0.005, i, f"{a:.1%}  ({c} of {len(yt)})", va="center", fontsize=9)
    plt.axvline(base, ls=":", color="grey")
    plt.text(base - 0.006, len(order) - 0.45, f"baseline {base:.1%}\n(always guess the biggest class)", fontsize=8,
             color="grey", ha="right", va="bottom")
    plt.xlim(0, 0.75)
    plt.ylim(-0.6, len(order) + 0.2)
    plt.xlabel("Accuracy on the same 457 testing movies (Low / Medium / High)")
    plt.title("Every supervised model on the site, same test set")
    plt.tight_layout()
    savefig("all_models_comparison.png")


if __name__ == "__main__":
    main()
