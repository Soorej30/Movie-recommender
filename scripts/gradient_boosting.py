"""
Gradient boosting for the GradientBoosting website tab. Run after clean_data.py.

Same task, same train/test split and same all-numeric features as adaboost.py:
predict reception class (Low / Medium / High audience rating) from attributes
known before release. Numeric columns are used as is, genres are 0/1 columns,
and original_language / primary_country / release_season are one-hot encoded
(encoder fit on training rows only; values in < 20 training movies pooled
into an "other" column).

Model: sklearn GradientBoostingClassifier (multinomial log-loss; each round
adds one small regression tree per class, fit to the negative gradient).
Tuning: 5-fold stratified CV inside the training set over
learning_rate x max_depth, reading validation log-loss and accuracy after
every tree with staged_predict_proba (1..600 trees). The best setting is
refit on all training movies and scored once on the testing set, then
compared with AdaBoost.

Outputs:
  data/prepared/gb_labeled.csv, gb_train.csv, gb_test.csv
  data/prepared/predictions/gradient_boosting.csv
  website/assets/img/gradient_boosting/*.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, log_loss

from supervised_prep import (ROOT, PREP_DIR, SEED, CLASSES, ACCENT_GOLD, ACCENT_RED, load_labeled, split_ids,
                             save_table_image, save_split_image, plot_confusion, save_predictions)
from adaboost import raw_frame, encode

IMG_DIR = ROOT / "website" / "assets" / "img" / "gradient_boosting"
IMG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

DARK = "#241f38"
LEARNING_RATES = [0.02, 0.05, 0.1, 0.3]
DEPTHS = [1, 2, 3]
MAX_TREES = 600
LR_COLORS = {0.02: "#c9b27a", 0.05: ACCENT_GOLD, 0.1: ACCENT_RED, 0.3: DARK}
ADABOOST_ACC = None  # read from predictions/adaboost.csv if present


def savefig(name):
    plt.savefig(IMG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {name}")


# ---------------------------------------------------------------- concept figures

def toy_data(n=80, seed=3):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    y = 3 * np.sin(x) + 0.6 * x + rng.normal(0, 0.8, n)
    return x, y


def concept_running_sum():
    """Hand-rolled boosting for squared error: each tree is fit to the current residuals."""
    x, y = toy_data()
    X = x.reshape(-1, 1)
    xs = np.linspace(0, 10, 400).reshape(-1, 1)
    lr = 0.3
    F, Fs = np.full_like(y, y.mean()), np.full(len(xs), y.mean())
    snaps = {0: (F.copy(), Fs.copy(), None, None)}
    from sklearn.tree import DecisionTreeRegressor
    for m in range(1, 51):
        r = y - F                                   # negative gradient of 1/2 (y - F)^2
        t = DecisionTreeRegressor(max_depth=2, random_state=SEED).fit(X, r)
        F = F + lr * t.predict(X)
        Fs = Fs + lr * t.predict(xs)
        if m in (1, 2, 5, 50):
            snaps[m] = (F.copy(), Fs.copy(), r, t)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ax = axes[0, 0]
    ax.scatter(x, y, s=18, color=ACCENT_GOLD, edgecolor="white")
    ax.axhline(y.mean(), color=ACCENT_RED, lw=2.5, label=f"F0 = mean of y = {y.mean():.2f}")
    ax.set_title("Step 0: start with a constant guess")
    ax.legend(loc="upper left", fontsize=9)

    _F, _Fs, r1, t1 = snaps[1]
    ax = axes[0, 1]
    ax.scatter(x, r1, s=18, color=DARK, edgecolor="white", label="residual  r = y - F0")
    ax.plot(xs, t1.predict(xs), color=ACCENT_RED, lw=2.5, label="tree 1 (depth 2) fit to r")
    ax.axhline(0, color="grey", lw=1)
    ax.set_title("Step 1: fit a small tree to the residuals\n(residual = negative gradient of squared error)")
    ax.legend(loc="upper left", fontsize=9)

    _F, _Fs, r2, t2 = snaps[2]
    ax = axes[0, 2]
    ax.scatter(x, r2, s=18, color=DARK, edgecolor="white", label="residual after 1 tree")
    ax.plot(xs, t2.predict(xs), color=ACCENT_RED, lw=2.5, label="tree 2 fit to the NEW residuals")
    ax.axhline(0, color="grey", lw=1)
    ax.set_title("Step 2: residuals shrink; the next tree\nfixes what is still wrong")
    ax.legend(loc="upper left", fontsize=9)

    for ax, m in zip(axes[1], (1, 5, 50)):
        _F, Fs, _r, _t = snaps[m]
        ax.scatter(x, y, s=18, color=ACCENT_GOLD, edgecolor="white")
        ax.plot(xs, Fs, color=ACCENT_RED, lw=2.5)
        mse = np.mean((y - snaps[m][0]) ** 2)
        ax.set_title(f"Running sum after {m} tree{'s' if m > 1 else ''}:  F = F0 + 0.3 x (tree1 + ... + tree{m})\n"
                     f"training MSE = {mse:.2f}")
    for ax in axes.ravel():
        ax.set_xlabel("x (toy feature)")
    fig.suptitle("Gradient boosting as a running sum of small trees (toy data, learning rate 0.3)",
                 fontsize=14, weight="bold")
    plt.tight_layout()
    savefig("concept_running_sum.png")


def concept_learning_rate():
    """Train vs validation loss as trees are added, for three learning rates (toy data)."""
    x, y = toy_data(n=160, seed=11)
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(x))
    tr, va = idx[:100], idx[100:]
    X = x.reshape(-1, 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for lr, c in [(0.02, "#c9b27a"), (0.1, ACCENT_RED), (1.0, DARK)]:
        m = GradientBoostingRegressor(n_estimators=400, learning_rate=lr, max_depth=3, random_state=SEED)
        m.fit(X[tr], y[tr])
        trn = [np.mean((y[tr] - p) ** 2) for p in m.staged_predict(X[tr])]
        val = [np.mean((y[va] - p) ** 2) for p in m.staged_predict(X[va])]
        axes[0].plot(range(1, 401), trn, color=c, lw=2, label=f"learning rate {lr}")
        axes[1].plot(range(1, 401), val, color=c, lw=2, label=f"learning rate {lr}")
        best = int(np.argmin(val))
        axes[1].scatter([best + 1], [val[best]], color=c, s=60, edgecolor="white", zorder=4)
    axes[0].set_title("Training error always keeps falling")
    axes[1].set_title("Validation error: falls, bottoms out (dot), then creeps up\n"
                      "small learning rate = slower but steadier; 1.0 overfits almost at once")
    for ax in axes:
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Mean squared error")
        ax.set_ylim(0, 4)
        ax.legend()
    plt.tight_layout()
    savefig("concept_learning_rate.png")


# ---------------------------------------------------------------- tuning

def tune(X_train, y_train):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Xv, yv = X_train.to_numpy(), y_train.to_numpy()
    acc, loss, tacc = {}, {}, {}
    for lr in LEARNING_RATES:
        for d in DEPTHS:
            A, L, T = np.zeros((5, MAX_TREES)), np.zeros((5, MAX_TREES)), np.zeros((5, MAX_TREES))
            for f, (a, b) in enumerate(skf.split(Xv, yv)):
                m = GradientBoostingClassifier(n_estimators=MAX_TREES, learning_rate=lr, max_depth=d,
                                               random_state=SEED)
                m.fit(Xv[a], yv[a])
                for k, p in enumerate(m.staged_predict_proba(Xv[b])):
                    A[f, k] = (m.classes_[p.argmax(1)] == yv[b]).mean()
                    L[f, k] = log_loss(yv[b], p, labels=m.classes_)
                for k, p in enumerate(m.staged_predict(Xv[a])):
                    T[f, k] = (p == yv[a]).mean()
            acc[(lr, d)], loss[(lr, d)], tacc[(lr, d)] = A.mean(0), L.mean(0), T.mean(0)
            n = int(np.argmax(acc[(lr, d)])) + 1
            print(f"  lr {lr:<4} depth {d}: best {n:>3} trees, cv acc {acc[(lr, d)][n - 1]:.3f}, "
                  f"min log-loss {loss[(lr, d)].min():.3f} at {int(np.argmin(loss[(lr, d)])) + 1} trees")
    best = max(acc, key=lambda k: acc[k].max())
    best_n = int(np.argmax(acc[best])) + 1
    print(f"  BEST: learning_rate {best[0]}, max_depth {best[1]}, {best_n} trees, cv acc {acc[best].max():.3f}")
    return acc, loss, tacc, best, best_n


def tuning_figures(acc, loss, tacc, best, best_n):
    trees = np.arange(1, MAX_TREES + 1)
    lr_b, d_b = best

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for lr in LEARNING_RATES:
        axes[0].plot(trees, 1 - acc[(lr, d_b)], color=LR_COLORS[lr], lw=2, label=f"learning_rate = {lr}")
        axes[1].plot(trees, loss[(lr, d_b)], color=LR_COLORS[lr], lw=2, label=f"learning_rate = {lr}")
    axes[0].axvline(best_n, ls="--", color=ACCENT_RED)
    axes[0].text(best_n + 8, axes[0].get_ylim()[1] * 0.98, f"best: {best_n} trees, lr {lr_b}", va="top", fontsize=10)
    axes[0].set_title(f"Validation ERROR (1 - accuracy) as trees are added, max_depth = {d_b}")
    axes[0].set_ylabel("Mean 5-fold validation error")
    axes[1].set_title(f"Validation LOG-LOSS (the loss being boosted), max_depth = {d_b}\n"
                      "high learning rates bottom out early, then overfit")
    axes[1].set_ylabel("Mean 5-fold validation log-loss")
    for ax in axes:
        ax.set_xlabel("Number of trees (boosting rounds)")
        ax.legend(fontsize=9)
    plt.tight_layout()
    savefig("tuning_validation_curves.png")

    grid = pd.DataFrame({d: [acc[(lr, d)].max() for lr in LEARNING_RATES] for d in DEPTHS}, index=LEARNING_RATES)
    ntab = pd.DataFrame({d: [int(np.argmax(acc[(lr, d)])) + 1 for lr in LEARNING_RATES] for d in DEPTHS},
                        index=LEARNING_RATES)
    annot = grid.map(lambda v: f"{v:.3f}") + "\n(" + ntab.astype(str) + " trees)"
    plt.figure(figsize=(7.5, 4.6))
    sns.heatmap(grid, annot=annot, fmt="", cmap=sns.light_palette(ACCENT_RED, as_cmap=True),
                cbar_kws={"label": "best validation accuracy"})
    plt.xlabel("max_depth (size of each tree)")
    plt.ylabel("learning_rate")
    plt.title("Tuning grid: best 5-fold validation accuracy\n(and the number of trees where it happened)")
    plt.tight_layout()
    savefig("tuning_grid_heatmap.png")

    plt.figure(figsize=(9, 4.8))
    for d, c in zip(DEPTHS, ["#c9b27a", ACCENT_GOLD, ACCENT_RED]):
        plt.plot(trees, tacc[(lr_b, d)], color=c, lw=1.5, ls="--", label=f"depth {d}: training folds")
        plt.plot(trees, acc[(lr_b, d)], color=c, lw=2.5, label=f"depth {d}: validation fold")
    plt.xlabel("Number of trees")
    plt.ylabel("Mean accuracy")
    plt.title(f"learning_rate = {lr_b}: deeper trees memorize the training folds faster\n"
              "while validation accuracy stalls -- too many / too big trees overfit")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    savefig("tuning_train_vs_val.png")


# ---------------------------------------------------------------- main

def main():
    print("Concept figures...")
    concept_running_sum()
    concept_learning_rate()

    df = load_labeled()
    y = df["reception_class"]
    train_ids, test_ids = split_ids(df)
    tr, te = df["id"].isin(train_ids).values, df["id"].isin(test_ids).values
    assert not (tr & te).any()

    raw = raw_frame(df)
    X, onehot, _ = encode(raw, tr)
    labeled = pd.concat([df[["id", "title"]], X, y], axis=1)
    labeled.to_csv(PREP_DIR / "gb_labeled.csv", index=False)
    labeled[tr].to_csv(PREP_DIR / "gb_train.csv", index=False)
    labeled[te].to_csv(PREP_DIR / "gb_test.csv", index=False)
    print(f"  {len(df)} movies, {X.shape[1]} features, train {tr.sum()}, test {te.sum()}")

    show = ["title", "budget_musd", "runtime", "release_year", "original_language_en", "primary_country_US",
            "release_season_summer", "genre_drama", "genre_animation", "reception_class"]
    save_table_image(labeled[show], IMG_DIR / "data_labeled.png",
                     f"Labeled all-numeric data for gradient boosting ({X.shape[1]} features, sample shown)",
                     float_fmt="{:.1f}")
    small = ["id", "title", "budget_musd", "runtime", "original_language_en", "genre_drama", "reception_class"]
    save_table_image(labeled[tr][small], IMG_DIR / "train_sample.png",
                     f"Training set sample ({tr.sum()} movies)", max_rows=6, float_fmt="{:.1f}")
    save_table_image(labeled[te][small], IMG_DIR / "test_sample.png",
                     f"Testing set sample ({te.sum()} movies)", max_rows=6, float_fmt="{:.1f}")
    save_split_image(y[tr], y[te], IMG_DIR / "train_test_split.png",
                     "Stratified 75 / 25 split (same movies as every supervised tab)")

    X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]
    baseline = y_test.value_counts(normalize=True).max()

    print("\nTuning (5-fold CV on the training set)...")
    acc, loss, tacc, best, best_n = tune(X_train, y_train)
    tuning_figures(acc, loss, tacc, best, best_n)

    default = GradientBoostingClassifier(random_state=SEED).fit(X_train, y_train)
    default_acc = default.score(X_test, y_test)
    print(f"\n  default GB (100 trees, lr 0.1, depth 3): test {default_acc:.3f}")

    model = GradientBoostingClassifier(n_estimators=best_n, learning_rate=best[0], max_depth=best[1],
                                       random_state=SEED)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    save_predictions("gradient_boosting", df.loc[te, "id"].values, y_test.values, pred)
    gb_acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=CLASSES)
    print(f"  tuned GB: test accuracy {gb_acc:.3f} (train {model.score(X_train, y_train):.3f}), baseline {baseline:.3f}")
    print(classification_report(y_test, pred, labels=CLASSES, digits=3))
    print(cm)
    plot_confusion(cm, IMG_DIR / "cm_gradient_boosting.png",
                   f"Gradient boosting ({best_n} trees, lr {best[0]}, depth {best[1]})\naccuracy = {gb_acc:.1%}")

    # test accuracy as trees are added (shown AFTER choosing, never used to choose)
    staged = [accuracy_score(y_test, p) for p in model.staged_predict(X_test)]
    print(f"  test acc at 50/100/{best_n}: {staged[49]:.3f}, {staged[min(99, best_n - 1)]:.3f}, {staged[-1]:.3f}")

    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    imp = imp[imp > 0.005]
    plt.figure(figsize=(7.5, 0.33 * len(imp) + 1.5))
    plt.barh(imp.index, imp.values, color=ACCENT_RED)
    plt.xlabel("Importance (share of total loss reduction from splits on the feature)")
    plt.title("Tuned gradient boosting: feature importance")
    plt.tight_layout()
    savefig("feature_importance.png")
    print(imp.sort_values(ascending=False).round(3).head(12).to_string())

    # comparison with AdaBoost (its saved test predictions)
    ada = pd.read_csv(PREP_DIR / "predictions" / "adaboost.csv")
    ada = ada.set_index("id").loc[df.loc[te, "id"].values]
    ada_acc = (ada["actual"] == ada["predicted"]).mean()
    ada_cm = confusion_matrix(ada["actual"], ada["predicted"], labels=CLASSES)
    both = (pred == y_test.values) & (ada["predicted"].values == y_test.values)
    agree = (pred == ada["predicted"].values).mean()
    print(f"\n  AdaBoost {ada_acc:.3f} vs GB {gb_acc:.3f}; agree on {agree:.1%} of test movies; both right {both.mean():.3f}")
    print("  recall ada:", (ada_cm.diagonal() / ada_cm.sum(1)).round(3), " gb:", (cm.diagonal() / cm.sum(1)).round(3))

    plt.figure(figsize=(8, 4.2))
    names = ["Baseline", "Decision Tree 2", "AdaBoost\n(426 stumps)", "Gradient boosting\n(default)",
             f"Gradient boosting\ntuned ({best_n} trees)"]
    accs = [baseline, 0.501, ada_acc, default_acc, gb_acc]
    bars = plt.bar(names, accs, color=["#9c8c6c", "#c9b27a", ACCENT_GOLD, "#b5562b", ACCENT_RED])
    for bar, a in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, a + 0.01, f"{a:.1%}", ha="center")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy on the testing set")
    plt.title(f"Same {te.sum()} test movies: gradient boosting vs AdaBoost")
    plt.xticks(fontsize=9)
    plt.tight_layout()
    savefig("gb_vs_adaboost.png")
    print("Done.")


if __name__ == "__main__":
    main()
