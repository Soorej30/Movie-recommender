"""
Plain-language figures for the Introduction Q&A and the Conclusions tab.
Run after clean_data.py and xgboost_model.py (reads data/prepared/model_comparison.csv).

No model names or technical terms appear in these charts; they are meant for
readers with any background.

Outputs: website/assets/img/story/*.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "website" / "assets" / "img" / "story"
IMG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

RED, GOLD, DARK, SAND = "#8a1c1c", "#ae8625", "#241f38", "#c9b27a"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def savefig(name):
    plt.savefig(IMG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {name}")


def main():
    df = pd.read_csv(ROOT / "data" / "clean" / "tmdb_movies_clean.csv")

    # 1. genre: attention vs audience score
    g = df.assign(genre=df["genres"].str.split("|")).explode("genre")
    gs = g.groupby("genre").agg(n=("id", "size"), rating=("vote_average", "mean"),
                                votes=("vote_count", "median"))
    gs = gs[gs["n"] >= 25]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.scatter(gs["votes"], gs["rating"], s=gs["n"] * 1.4, color=GOLD, edgecolor=DARK, alpha=0.85)
    for name, r in gs.iterrows():
        off = {"Animation": (0, -16), "Drama": (-22, 10), "Western": (0, 9), "Comedy": (0, 14),
               "Thriller": (0, -15)}.get(name, (0, 11))
        ax.annotate(name, (r["votes"], r["rating"]), fontsize=10, ha="center", va="center",
                    xytext=off, textcoords="offset points")
    ax.axhline(df["vote_average"].mean(), color="grey", ls=":", lw=1)
    ax.set_xlabel("How many people rated a typical film in this genre (median number of ratings)")
    ax.set_ylabel("Average audience score (out of 10)")
    ax.set_title("Crowds and critics want different things\n"
                 "spectacle genres draw the most viewers; serious genres earn the best scores", fontsize=12)
    plt.tight_layout()
    savefig("genre_attention_vs_score.png")

    # 2. budget: box office and money back per dollar
    b = df.dropna(subset=["budget", "revenue"])
    b = b[b["revenue"] >= 1e6].copy()
    b["band"] = pd.cut(b["budget"] / 1e6, [0, 20, 60, 120, 1000],
                       labels=["Under $20M", "$20M to $60M", "$60M to $120M", "Over $120M"])
    s = b.groupby("band", observed=True).apply(
        lambda x: pd.Series({"rev": x["revenue"].median() / 1e6, "mult": (x["revenue"] / x["budget"]).median(),
                             "score": x["vote_average"].mean()}))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, col, color, title, fmt in [
            (axes[0], "rev", RED, "Typical box office ($ millions)", "${:.0f}M"),
            (axes[1], "mult", GOLD, "Box office earned per $1 spent\n(typical film)", "${:.2f}"),
            (axes[2], "score", DARK, "Average audience score", "{:.2f}")]:
        bars = ax.bar(s.index.astype(str).str.replace("$", r"\$", regex=False), s[col], color=color)
        for bar, v in zip(bars, s[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.01, fmt.format(v), ha="center", va="bottom", fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", labelsize=9)
    axes[2].set_ylim(6, 7.3)
    fig.suptitle("Bigger budgets bring bigger box office, but smaller returns per dollar and no better reviews",
                 fontsize=13, weight="bold")
    plt.tight_layout()
    savefig("budget_payoff.png")

    # 3. release month
    m = df.groupby("release_month").agg(rev=("revenue", "median"), rating=("vote_average", "mean"))
    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    ax1.bar(MONTHS, m["rev"] / 1e6, color=[RED if v in (5, 6, 11, 12) else SAND for v in m.index])
    ax1.set_ylabel("Typical box office ($ millions)")
    ax2 = ax1.twinx()
    ax2.plot(MONTHS, m["rating"], color=DARK, marker="o", lw=2.5)
    ax2.set_ylabel("Average audience score", color=DARK)
    ax2.set_ylim(6.5, 7.3)
    ax2.grid(False)
    ax1.set_title("Early summer and the holidays bring the biggest box office (red bars);\n"
                  "the best-reviewed films tend to arrive from September to December (line)", fontsize=12)
    plt.tight_layout()
    savefig("release_month.png")

    # 4. language: reach vs score
    lang = df.assign(group=np.where(df["original_language"] == "en", "English-language films",
                                    "Films in other languages"))
    ls = lang.groupby("group").agg(n=("id", "size"), votes=("vote_count", "median"),
                                   score=("vote_average", "mean"), high=("vote_average", lambda v: (v > 7.2).mean()))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title, fmt in [(axes[0], "votes", "How many people rated a typical film", "{:,.0f}"),
                                (axes[1], "score", "Average audience score", "{:.2f}"),
                                (axes[2], "high", "Share of films scoring above 7.2", "{:.0%}")]:
        bars = ax.bar(ls.index, ls[col], color=[DARK, RED])
        for bar, v in zip(bars, ls[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", labelsize=9)
    axes[1].set_ylim(6, 7.6)
    fig.suptitle(f"Fewer people see films from outside the English-speaking world, but the ones that travel are loved "
                 f"({ls.loc['Films in other languages', 'n']} of {len(df)} films)", fontsize=12.5, weight="bold")
    plt.tight_layout()
    savefig("language_reach_vs_score.png")

    # 5. how predictable is reception
    comp = pd.read_csv(ROOT / "data" / "prepared" / "model_comparison.csv")
    best = comp.sort_values("accuracy", ascending=False).iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = ["Blind guess\n(always pick the\nmost common outcome)", "Best prediction from\npre-release facts",
              "Best prediction is\nright or only one\nstep away"]
    off_by_two = 22 / 457
    vals = [0.352, best["accuracy"], 1 - off_by_two]
    bars = ax.barh(labels, vals, color=[SAND, RED, DARK])
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.0%}", va="center", fontsize=12)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of 457 films the predictions never saw (poorly, moderately or highly rated)")
    ax.set_title("Before a single ticket is sold, about 6 in 10 films can be placed correctly,\n"
                 "and almost none are placed at the wrong end of the scale", fontsize=12)
    ax.invert_yaxis()
    plt.tight_layout()
    savefig("how_predictable.png")

    # 6. vote count vs score: the two kinds of "gap" films
    d = df.copy()
    d["vr"], d["rr"] = d["vote_count"].rank(pct=True), d["vote_average"].rank(pct=True)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.scatter(d["vote_count"], d["vote_average"], s=8, color=SAND, alpha=0.5)
    crowd = d[(d["vr"] > 0.85) & (d["rr"] < 0.3)]
    gems = d[(d["vr"] < 0.2) & (d["rr"] > 0.85)]
    ax.scatter(crowd["vote_count"], crowd["vote_average"], s=28, color=DARK,
               label=f"widely seen, lukewarm scores ({len(crowd)} films)")
    ax.scatter(gems["vote_count"], gems["vote_average"], s=28, color=RED,
               label=f"seldom seen, top scores ({len(gems)} films)")
    for t, off in [("Batman v Superman: Dawn of Justice", (-60, -22)), ("Twilight", (8, 8)),
                   ("Farewell My Concubine", (-40, 22)), ("Infernal Affairs", (10, 14))]:
        r = d[d["title"] == t]
        if len(r):
            ax.annotate(t, (r["vote_count"].iloc[0], r["vote_average"].iloc[0]), fontsize=9,
                        xytext=off, textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color="grey", lw=0.8))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Number of people who rated the film (each gridline is 10 times more people)")
    ax.set_ylabel("Average audience score (out of 10)")
    ax.set_title("Being seen by many and being loved by many are not the same thing", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    savefig("seen_vs_loved.png")
    print("Done.")


if __name__ == "__main__":
    main()
