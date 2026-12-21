"""Summarize FMA metadata and prepared albums with python -m album_similarity.data_statistics."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from album_similarity.evaluation import _pyplot, _save
from album_similarity.retrieval_experiments import save_csv
from album_similarity.ui import GREEN, top_genres, track_count_buckets
from album_similarity.utils import read_table


def album_counts(path):
    """Count tracks per album in the full FMA metadata and its Medium subset."""
    full, medium = Counter(), Counter()
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        columns = list(zip(next(rows), next(rows)))
        album, subset = columns.index(("album", "id")), columns.index(("set", "subset"))
        next(rows)  # skip the track id header
        for row in rows:
            full[row[album]] += 1
            if row[subset] in ("small", "medium"):
                medium[row[album]] += 1
    return full, medium


def plot_overview(metadata, labels, out):
    """Save album size and genre distributions from the prepared metadata."""
    panels = [
        ("Tracks per album", track_count_buckets(metadata)),
        ("Genre labels per album", sorted(Counter(np.minimum(labels, 4)).items())),
        ("Most common genres", top_genres(metadata, 8)),
    ]
    fig, axes = _pyplot().subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (title, items) in zip(axes, panels):
        names, counts = zip(*items)
        bars = ax.barh([str(n) if n != 4 else "4+" for n in names], counts, color=GREEN)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.invert_yaxis()
        ax.set(title=title, xlabel="Albums", xlim=(0, max(counts) * 1.28))
        ax.grid(axis="y", visible=False)
    _save(fig, out / "album_overview.png")


def main():
    """Read raw and prepared FMA metadata and write tables, a figure and a short report."""
    root = Path(__file__).resolve().parents[1]
    prepared = root / "data/prepared"
    out = root / "outputs/data_stats"
    out.mkdir(parents=True, exist_ok=True)
    full, medium = album_counts(root / "data/raw/fma_metadata/tracks.csv")
    quality = json.loads((prepared / "quality_report.json").read_text())
    albums = read_table(prepared / "albums.csv", "albums")
    names = {r["genre_id"]: r["name"] for r in read_table(prepared / "genres.csv", "genres")}
    metadata = {r["album_id"]: {"track_count": len(r["track_ids"]),
                                "genre_names": [names[g] for g in r["genre_ids"]]} for r in albums}
    sizes = np.array([len(r["track_ids"]) for r in albums])
    labels = np.array([len(r["genre_ids"]) for r in albums])
    artists = {a for r in albums for a in r["artist_ids"]}
    genres = Counter(g for r in albums for g in r["genre_ids"])
    partial = sum(m["track_count"] < full[i] for i, m in metadata.items())
    n = len(albums)
    stages = [("FMA Medium", medium.total(), len(medium)),
              ("Prepared catalog", sizes.sum(), n)]
    save_csv(out / "preprocessing.csv", "stage tracks albums", stages)
    save_csv(out / "album_counts.csv", "album_id prepared_tracks fma_tracks artists genre_labels",
             ((r["album_id"], len(r["track_ids"]), full[r["album_id"]], len(r["artist_ids"]),
               len(r["genre_ids"])) for r in albums))
    save_csv(out / "genres.csv", "genre_id genre albums share",
             ((g, names[g], count, count / n) for g, count in genres.most_common()))
    save_csv(out / "summary.csv", "metric value", [
        ("tracks", sizes.sum()), ("albums", n), ("artists", len(artists)),
        ("observed_genres", len(genres)), ("genre_vocabulary", len(names)),
        ("mean_tracks", sizes.mean()), ("median_tracks", np.median(sizes)),
        ("min_tracks", sizes.min()), ("max_tracks", sizes.max()),
        ("mean_labels", labels.mean()), ("multi_label_albums", (labels > 1).sum()),
        ("partial_albums", partial)])
    plot_overview(metadata, labels, out)


if __name__ == "__main__":
    main()
