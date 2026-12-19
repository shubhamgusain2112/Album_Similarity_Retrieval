"""Run all six balance analyses with python -m album_similarity.retrieval_experiments."""

import csv
import json
from pathlib import Path

import numpy as np

from album_similarity.evaluation import SERIES, TOP_K, _pyplot, _save, select_query_albums
from album_similarity.representation import _sort_id
from album_similarity.retrieval import (
    compute_genre_similarities, compute_similarities, compute_track_matching,
    filter_candidates, load_retrieval_artifacts, normalize_audio_scores,
)
from album_similarity.utils import run_module

METHODS = ("mean", "medoid")
ALPHAS = np.array([0, .25, .5, .75, 1])
WEIGHTS = np.array([0, .01, .025, .05, .1, .15, .2, .25, .5, .75, 1])
BINS = ("1–3", "4–7", "8-12", "13+")


BALANCE_FIGURES = {
    "Album–track similarity balance": [
        ("alpha_sensitivity.png", f"With w = 0, $\\alpha$ moves from track matching (0) to album similarity (1)."),
        ("aggregation_agreement.png", "Fraction of the top five shared by mean and medoid."),
        ("candidate_size.png", "Share of library albums and recommendation slots by valid track count.")],
    "Audio–genre similarity balance": [
        ("genre_sensitivity.png", f"At $\\alpha$ = 0.5, w moves from audio (0) to genre (1). Steps are uneven."),
        ("top1_change.png", "Percentage of queries whose first result changes between adjacent weights.")],
    "Interaction between $\\alpha$ and w": [
        ("alpha_genre_overlap.png", "Each row compares against album-only audio at the same genre weight.")],
}


def sweep(config, data):
    """Rank the full alpha and genre weight grid for each labeled query.

    Args:
        config: Evaluation settings for sampling and artist exclusion.
        data: Shared retrieval artifacts with full album and track vectors.

    Returns:
        Query IDs, candidate IDs, track counts, top indices and mean top-five scores.
        Grid axes are aggregation, query, alpha and genre weight.
    """
    albums = {i: data["albums"][i] for i in sorted(data["album_ids"], key=_sort_id)
              if data["has_genres"][i]}
    ids = list(albums)
    index = {aid: i for i, aid in enumerate(ids)}
    queries = select_query_albums(ids, config)
    counts = np.array([len(data["valid_track_ids"][i]) for i in ids])
    shape = (len(METHODS), len(queries), len(ALPHAS), len(WEIGHTS))
    top = np.empty((*shape, TOP_K), dtype=np.int32)
    scores = np.empty((*shape, 4))
    genres = data["album_genres"]
    for q, query in enumerate(queries):
        candidates = filter_candidates(query, albums, config["exclude_same_artist"])
        rows = [data["album_row"][i] for i in candidates]
        row = data["album_row"][query]
        tracks = data["track_embeddings"][data["album_track_rows"][query]]
        track = compute_track_matching(tracks, candidates, data)
        genre = np.array(compute_genre_similarities(genres[row], genres[rows], np.ones(len(rows), bool)))
        indices = np.array([index[i] for i in candidates])
        for m, method in enumerate(METHODS):
            matrix = data["album_matrices"][method]
            album = compute_similarities(matrix[row], matrix[rows])
            raw = ALPHAS[:, None] * album + (1 - ALPHAS[:, None]) * track
            audio = normalize_audio_scores(raw.ravel()).reshape(raw.shape)
            w = WEIGHTS[:, None]
            final = (1 - w) * audio[:, None, :] + w * genre
            # stable sorting preserves the numeric album id tie break
            best = np.argsort(-final, kind="stable")[..., :TOP_K]
            top[m, q] = indices[best]
            scores[m, q] = np.stack([album[best], track[best],
                                      raw[np.arange(len(ALPHAS))[:, None, None], best],
                                      genre[best]], axis=-1).mean(axis=-2)
    return np.array(queries), np.array(ids), counts, top, scores


def overlap(left, right):
    """Return the fraction of shared albums for each pair of top-five lists."""
    return (left[..., :, None] == right[..., None, :]).any(axis=-1).mean(axis=-1)


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def sensitivity(out, name, values, queries, ids, top, scores, panels):
    """Save per-query rankings and plot component scores and top-five overlaps."""
    previous = overlap(top[:, :, 1:], top[:, :, :-1])
    baseline = overlap(top, top[:, :, :1])
    last = overlap(top, top[:, :, -1:])
    save_csv(out / f"{name}_sensitivity.csv",
             f"album_id aggregation {name} previous_{name} {panels[0][0]} {panels[1][0]} "
             "top5_overlap_previous top5_overlap_zero top5_overlap_one retrieved_album_ids",
             ((query, method, value, values[i-1] if i else None, *scores[m, q, i],
               previous[m, q, i-1] if i else None, baseline[m, q, i], last[m, q, i],
               json.dumps(ids[top[m, q, i]].tolist()))
              for m, method in enumerate(METHODS) for q, query in enumerate(queries)
              for i, value in enumerate(values)))

    fig, axes = _pyplot().subplots(2, 2, figsize=(8, 5), layout="constrained")
    alpha = name == "alpha"
    x = np.arange(len(values))
    metrics = [(title, scores[..., i]) for i, (_, title) in enumerate(panels)]
    metrics += [("Overlap with previous setting", previous),
                ("Overlap with track-only" if alpha else "Overlap with audio-only", baseline)]
    for ax, (title, series) in zip(axes.flat, metrics):
        for method, y in zip(METHODS, series.mean(axis=1)):
            ax.plot(x[-len(y):], y, "o-", color=SERIES[method], label=method, ms=4)
        ax.set_xticks(x, [f"{v:g}" for v in values], rotation=0 if alpha else 45)
        ax.set_title(title, loc="left")
        ax.set_xlabel(f"Album weight $\\alpha$" if alpha else "Genre weight $w$")
    for ax in axes[0]:
        ax.set_ylim(0.8 if alpha else 0, 1)
    for ax in axes[1]:
        ax.set_ylim(0, 1.05 if alpha else 1)
    axes[0, 0].legend()
    fig.suptitle("Album vs track $w$ = 0" if alpha else "Audio vs genre $\\alpha$ = 0.5")
    _save(fig, out / "figures" / f"{name}_sensitivity.png")


def report(out, queries, ids, counts, top, scores):
    """Summarize the sweep into CSV tables and six figures in the experiment directory."""
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mid = list(ALPHAS).index(.5)
    sensitivity(out, "alpha", ALPHAS, queries, ids, top[:, :, :, 0], scores[:, :, :, 0, :2],
                [("mean_album_similarity_raw", "Top-5 album cosine"),
                 ("mean_track_similarity_raw", "Top-5 track matching")])
    ranked = top[:, :, mid]
    sensitivity(out, "genre", WEIGHTS, queries, ids, ranked, scores[:, :, mid, :, 2:],
                [("mean_audio_similarity_raw", "Top-5 audio similarity"),
                 ("mean_genre_score", "Top-5 genre score")])

    plt = _pyplot()
    agreement = overlap(top[0, :, :, 0], top[1, :, :, 0]).mean(axis=0)
    save_csv(out / "aggregation_agreement.csv", "alpha mean_medoid_overlap", zip(ALPHAS, agreement))
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(ALPHAS, agreement, "o-", color="#15803d")
    ax.set(title="Mean vs medoid $w$ = 0", xlabel="Album weight $\\alpha$", ylabel="Top-5 overlap",
           xticks=ALPHAS, ylim=(0, 1.08))
    for a, y in zip(ALPHAS, agreement):
        ax.annotate(f"{y:.1%}", (a, y), xytext=(0, 5), textcoords="offset points", ha="center")
    _save(fig, figures / "aggregation_agreement.png")

    changes = (ranked[:, :, 1:, 0] != ranked[:, :, :-1, 0]).mean(axis=1)
    save_csv(out / "top1_change.csv", "previous_w w mean medoid", zip(WEIGHTS, WEIGHTS[1:], *changes))
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    x = np.arange(len(WEIGHTS) - 1)
    for m, method in enumerate(METHODS):
        bars = ax.bar(x + (m - .5) * .4, changes[m] * 100, .4, label=method, color=SERIES[method])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, rotation=90, padding=3)
    ax.set_xticks(x, [f"{a:g}->{b:g}" for a, b in zip(WEIGHTS, WEIGHTS[1:])], rotation=25)
    ax.set(title="Queries with a new first result $\\alpha$ = 0.5", ylabel="Top-1 change (%)",
           xlabel="Genre weight transition", ylim=(0, changes.max() * 120 + 5))
    ax.legend()
    _save(fig, figures / "top1_change.png")

    grid = overlap(top, top[:, :, -1:]).mean(axis=1)
    save_csv(out / "alpha_genre_overlap.csv", "aggregation alpha w overlap_with_alpha_one",
             ((method, a, w, grid[m, i, j]) for m, method in enumerate(METHODS)
              for i, a in enumerate(ALPHAS) for j, w in enumerate(WEIGHTS)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, method, values in zip(axes, METHODS, grid):
        ax.grid(False)
        ax.imshow(values.T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(ALPHAS)), ALPHAS)
        ax.set_yticks(range(len(WEIGHTS)), WEIGHTS)
        ax.set(title=method.capitalize(), xlabel="Album weight $\\alpha$", ylabel="Genre weight $w$")
        for (i, j), value in np.ndenumerate(values):
            ax.text(i, j, f"{value:.1%}", ha="center", va="center", color="white" if value > .6 else "black")
    fig.suptitle("Top-5 overlap with $\\alpha$ = 1 at the same genre weight")
    _save(fig, figures / "alpha_genre_overlap.png")

    groups = np.digitize(counts, [4, 8, 13])
    library = np.bincount(groups, minlength=4) / len(ids)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained", sharey=True)
    rows = []
    for m, (ax, method) in enumerate(zip(axes, METHODS)):
        ax.bar(np.arange(4) - .3, library * 100, .2, color="#999999", label="Library")
        for k, i in enumerate((0, mid, len(ALPHAS)-1)):
            selected = groups[top[m, :, i, 0]].ravel()
            share = np.bincount(selected, minlength=4) / len(selected)
            rows.extend((method, ALPHAS[i], *row) for row in zip(BINS, library, share))
            ax.bar(np.arange(4) + (k - .5) * .2, share * 100, .2, label=f"$\\alpha$={ALPHAS[i]:g}",
                   color=("#257de0", "#15803d", "#f47230")[k])
        ax.set_xticks(range(4), BINS)
        ax.set(title=method.capitalize(), xlabel="Valid tracks per candidate")
    axes[0].set_ylabel("Share (%)")
    axes[1].legend(ncol=2)
    fig.suptitle("Candidate album size in the library and top five $w$ = 0")
    save_csv(out / "candidate_size.csv", "aggregation alpha tracks library_share top5_share", rows)
    _save(fig, figures / "candidate_size.png")


def plot_surprise(rows, figures):
    """Compare query coverage and raw audio similarity of returned top picks.

    Args:
        rows: Surprise comparison records from the CSV or evaluation pipeline.
        figures: Destination directory for the chart.

    Returns:
        Path to the saved comparison figure.
    """
    strategies = ("surprise_a", "surprise_b")
    colors = [SERIES[s] for s in strategies]
    groups = [[r for r in rows if r["strategy"] == s] for s in strategies]
    audio = [[float(r["audio_similarity_raw"]) for r in group if r["recommended_album_id"]]
             for group in groups]
    coverage = [100 * len(picks) / len(group) for picks, group in zip(audio, groups)]

    fig, (left, right) = _pyplot().subplots(1, 2, figsize=(6, 4), layout="constrained")
    bars = left.bar([1, 2], coverage, width=.55, color=colors)
    left.bar_label(bars, fmt="%.2f%%", padding=4, weight="bold", fontsize=9)
    left.set(title="Query coverage (%)", ylim=(0, 112))

    boxes = right.boxplot(audio, widths=.6, patch_artist=True, medianprops={"color": "black"},
                          flierprops={"markersize": 2, "alpha": .35})
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
    right.set_title("Top pick · audio cosine")
    right.set_xlabel("Median by strategy", fontsize=9)
    right.set_xticks([1, 2], [f"{s} · {np.median(v):.3f}" for s, v in zip("AB", audio)], fontsize=9)
    left.set_xticks([1, 2], ["A", "B"])
    for ax in (left, right):
        ax.grid(axis="x", visible=False)
    fig.suptitle("Surprise Me\nA · Same genre, new sound    B · Same sound, new genre", fontsize=10)
    return _save(fig, Path(figures) / "surprise_comparison.png")


def redraw_surprise(out=Path("outputs/experiments")):
    """Read the saved comparison CSV and return the updated chart path."""
    with (out / "surprise_comparison.csv").open(encoding="utf-8") as file:
        return plot_surprise(list(csv.DictReader(file)), out / "figures")


def run_pipeline(config, root):
    """Load the evaluation library and write all six analyses to its output directory."""
    paths = config["paths"]
    data = load_retrieval_artifacts(root / paths["representation_dir"], root / paths["prepared_dir"])
    report(root / paths["output_dir"], *sweep(config, data))


if __name__ == "__main__":
    run_module("evaluation", run_pipeline)
