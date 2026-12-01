import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from album_similarity import baseline, evaluation as ev
from album_similarity import representation
from album_similarity.contracts import RetrievalResponse, RetrievalResult
from album_similarity.utils import read_table, write_table

DIM = 16


def response(ids, selected=("1",)):
    return RetrievalResponse(
        query_album_id="q", selected_track_ids=list(selected), actual_track_count=len(selected),
        diversity=0.0,
        results=[RetrievalResult(rank=i + 1, album_id=a, audio_similarity_raw=0.9,
                                 audio_score=0.9, genre_score=None, final_score=0.9)
                 for i, a in enumerate(ids)])


# --- metrics ------------------------------------------------------------------------

def test_stability_overlap_and_cosine():
    out = ev.compute_stability(response(["1", "2", "3", "4", "5"]), response(["5", "4", "9", "8", "1"]),
                               np.array([1.0, 0.0]), np.array([1.0, 1.0]))
    assert out["top5_overlap"] == pytest.approx(3 / 5)
    assert out["embedding_cosine"] == pytest.approx(2 ** -0.5)


def test_stability_requires_five_results():
    with pytest.raises(ValueError, match="need 5"):
        ev.compute_stability(response(["1", "2", "3", "4"]), response(list("12345")),
                             np.ones(2), np.ones(2))


def test_stability_rejects_zero_vector():
    with pytest.raises(ValueError):
        ev.compute_stability(response(list("12345")), response(list("12345")), np.zeros(2), np.ones(2))


@pytest.mark.parametrize("partial,full,expected", [
    (["a", "b", "c"], ["a", "b", "c"], 1.0),
    (["a", "b", "c"], ["c", "b", "a"], -1.0),
    (["a", "x", "b", "c"], ["a", "c", "b", "y"], 0.5),  # shared a,b,c; ranks (0,1,2) vs (0,2,1)
    (["a", "b"], ["a", "z"], None),
    (["a"], ["b"], None),
])
def test_ranking_consistency(partial, full, expected):
    result = ev.compute_ranking_consistency(partial, full)
    assert result == (None if expected is None else pytest.approx(expected))


def test_ranking_consistency_rejects_duplicates():
    with pytest.raises(ValueError):
        ev.compute_ranking_consistency(["a", "a"], ["a"])


def test_query_subset_is_deterministic_and_sized():
    ids = [str(i) for i in range(100)]
    cfg = {"seed": 42, "max_query_albums": 10}
    first = ev.select_query_albums(ids, cfg)
    assert first == ev.select_query_albums(list(reversed(ids)), cfg)
    assert len(first) == 10 and first == sorted(first, key=int)
    assert ev.select_query_albums(ids, {"seed": 42, "max_query_albums": None}) == ids


# --- synthetic catalogue ------------------------------------------------------------

def catalogue(n_albums=12, tracks_per_album=6, spread=None, seed=0):
    """Artifacts dict in baseline format. Albums sit around random centres; album i's
    tracks scatter by spread[i], so diversity varies across albums."""
    rng = np.random.default_rng(seed)
    spread = spread or [0.05 + 0.6 * i / max(n_albums - 1, 1) for i in range(n_albums)]
    album_ids = [str(10 * (i + 1)) for i in range(n_albums)]
    track_ids, vectors, valid = [], [], {}
    for i, album in enumerate(album_ids):
        centre = rng.normal(size=DIM)
        ids = [str(1000 * (i + 1) + t) for t in range(tracks_per_album)]
        for _ in ids:
            v = centre / np.linalg.norm(centre) + spread[i] * rng.normal(size=DIM)
            vectors.append(v / np.linalg.norm(v))
        track_ids += ids
        valid[album] = ids
    tracks = np.asarray(vectors, dtype=np.float32)
    row = {t: i for i, t in enumerate(track_ids)}
    matrices = {m: np.stack([representation.aggregate(tracks[[row[t] for t in valid[a]]], m, valid[a])
                             for a in album_ids]) for m in ("mean", "medoid")}
    return {
        "album_ids": album_ids, "album_row": {a: i for i, a in enumerate(album_ids)},
        "album_matrices": matrices, "track_ids": track_ids, "track_row": row,
        "track_embeddings": tracks, "valid_track_ids": valid,
        "diversity": {a: representation.compute_diversity(tracks[[row[t] for t in valid[a]]]) for a in album_ids},
        "albums": {a: {"artist_ids": [a]} for a in album_ids},
        "has_genres": {a: True for a in album_ids}, "album_genres": None, "genre_row": {},
    }


def config(**overrides):
    base = {"experiments": ["stability", "diversity", "weight_sensitivity", "surprise_comparison"],
            "aggregations": ["mean", "medoid"], "track_settings": ["one", "three", "half", "full"],
            "repeats": 3, "seed": 42, "genre_weights": [0.0, 0.5, 1.0],
            "primary_stability_genre_weight": 0.0, "exclude_same_artist": False,
            "stability_threshold": 0.8, "max_query_albums": None, "retrieval_backend": "baseline"}
    base.update(overrides)
    return base


def fake_full_backend(empty_for=()):
    """A stand-in for D's retrieve with genre fusion and Surprise, for exercising RQ3 code."""
    def retrieve(request, artifacts, cfg=None):
        audio = baseline.retrieve(replace(request, genre_weight=0.0, mode="standard",
                                          top_k=len(artifacts["album_ids"])), artifacts)
        results = list(audio.results)
        if request.mode != "standard":
            results = [] if request.query_album_id in empty_for else results[::-1]
        elif request.genre_weight > 0:   # pretend genre reorders by album id parity
            results.sort(key=lambda r: (int(r.album_id) // 10 % 2, -r.audio_similarity_raw))
        results = [replace(r, rank=i + 1, genre_score=request.genre_weight,
                           surprise_score=0.5 if request.mode != "standard" else None)
                   for i, r in enumerate(results[:request.top_k])]
        return replace(audio, results=results)
    return ev.Backend("fake_full", retrieve, baseline.build_query_representation, True)


# --- stability ----------------------------------------------------------------------

def test_stability_rows_cover_the_plan_and_full_is_perfect():
    art = catalogue()
    rows, skipped = ev.run_stability_experiment(config(), art)
    assert skipped == []
    assert len(rows) == 12 * 2 * (1 + 3 * 3)
    full = [r for r in rows if r["track_setting"] == "full"]
    assert all(r["top5_overlap"] == 1.0 and r["embedding_cosine"] == pytest.approx(1.0) for r in full)
    assert all(r["ranking_consistency"] == pytest.approx(1.0) for r in full)
    assert all(0.0 <= r["top5_overlap"] <= 1.0 for r in rows)


def test_stability_rows_use_the_saved_plan_seeds():
    art = catalogue()
    cfg = config()
    rows, _ = ev.run_stability_experiment(cfg, art)
    plan, _ = representation.build_sampling_plan(
        [{"album_id": a, "valid_track_ids": art["valid_track_ids"][a]} for a in art["album_ids"]],
        cfg["track_settings"], cfg["repeats"], cfg["seed"])
    plan_keys = {(p["album_id"], p["setting"], p["repeat_id"], p["seed"]) for p in plan}
    assert {(r["album_id"], r["track_setting"], r["repeat_id"], r["seed"]) for r in rows} == plan_keys


def test_stability_detects_backend_breaking_the_seed_convention():
    def wrong_seed(request, artifacts, cfg=None):
        return baseline.retrieve(replace(request, seed=request.seed + 1), artifacts)
    backend = ev.Backend("wrong", wrong_seed, baseline.build_query_representation, False)
    with pytest.raises(RuntimeError, match="sample_tracks"):
        ev.run_stability_experiment(config(), catalogue(), backend)


def test_stability_skips_when_fewer_than_five_candidates():
    rows, skipped = ev.run_stability_experiment(config(), catalogue(n_albums=5))
    assert rows == [] and skipped
    assert all("need 5" in s["reason"] for s in skipped)


# --- diversity analysis -------------------------------------------------------------

def synthetic_rows():
    """Overlap falls as diversity rises; album 1 has many repeats but must count once."""
    rows = []
    for i in range(30):
        album = str(i + 1)
        diversity = i / 30
        repeats = 10 if i == 0 else 2
        for r in range(repeats):
            rows.append({"album_id": album, "aggregation": "mean", "track_setting": "three",
                         "actual_track_count": 3, "repeat_id": r, "seed": r,
                         "top5_overlap": 1 - diversity, "embedding_cosine": 1 - diversity / 2,
                         "diversity": diversity, "valid_track_count": 10, "ranking_consistency": None})
        rows.append({"album_id": album, "aggregation": "mean", "track_setting": "full",
                     "actual_track_count": 10, "repeat_id": 0, "seed": 0, "top5_overlap": 1.0,
                     "embedding_cosine": 1.0, "diversity": diversity, "valid_track_count": 10,
                     "ranking_consistency": 1.0})
    return rows


def test_diversity_analysis_finds_negative_correlation_at_album_level():
    analysis = ev.analyze_diversity_stability(synthetic_rows(), config())
    corr = [c for c in analysis["correlations"] if c["metric"] == "top5_overlap"]
    assert len(corr) == 1 and corr[0]["track_setting"] == "three"   # full excluded
    assert corr[0]["spearman_rho"] == pytest.approx(-1.0)
    assert corr[0]["n_albums"] == 30                                   # not 30 + extra repeats
    sizes = [g["n_albums"] for g in analysis["groups"]]
    assert sum(sizes) == 30 and min(sizes) >= 9
    low = next(g for g in analysis["groups"] if g["diversity_group"] == "low")
    high = next(g for g in analysis["groups"] if g["diversity_group"] == "high")
    assert low["mean_top5_overlap"] > high["mean_top5_overlap"]
    json.dumps(analysis)  # must be serializable for analysis.json


def test_coverage_separates_albums_where_three_is_the_whole_album():
    rows = synthetic_rows()
    for row in rows:
        if row["album_id"] in ("1", "2") and row["track_setting"] == "three":
            row["valid_track_count"], row["top5_overlap"] = 3, 1.0
    cov = ev.analyze_diversity_stability(rows, config())["coverage"]
    three = next(c for c in cov if c["track_setting"] == "three")
    assert three["albums_where_setting_is_whole_album"] == 2
    assert three["n_albums_excluding_whole_album"] == 28
    assert three["mean_top5_overlap_excluding_whole_album"] < three["mean_top5_overlap"]


def test_summary_aggregates_within_album_first():
    rows = [
        {"album_id": "1", "aggregation": "mean", "track_setting": "one", "top5_overlap": v,
         "embedding_cosine": 1.0, "ranking_consistency": None} for v in (0.0, 0.0, 0.0, 0.0)
    ] + [{"album_id": "2", "aggregation": "mean", "track_setting": "one", "top5_overlap": 1.0,
          "embedding_cosine": 1.0, "ranking_consistency": None}]
    summary = ev.summarize_results({"stability": rows})
    overlap = next(s for s in summary if s["metric"] == "top5_overlap")
    assert overlap["count"] == 2
    assert overlap["mean"] == pytest.approx(0.5)          # not 0.2 from pooling 5 rows
    assert overlap["std"] == pytest.approx(np.std([0, 1], ddof=1))
    assert not any(s["metric"] == "ranking_consistency" for s in summary)


def test_summary_std_empty_for_single_album():
    rows = [{"album_id": "1", "aggregation": "mean", "track_setting": "one", "top5_overlap": 0.4,
             "embedding_cosine": 0.9, "ranking_consistency": 0.5}]
    assert all(s["std"] is None for s in ev.summarize_results({"stability": rows}))


# --- weight and surprise ------------------------------------------------------------

def test_weight_and_surprise_are_skipped_under_baseline():
    results = ev.run_experiments(config(), catalogue())
    assert results["weight_sensitivity"] == [] and results["surprise_comparison"] == []
    assert {s["experiment"] for s in results["skipped"]} == {"weight_sensitivity", "surprise_comparison"}


def test_weight_experiment_with_full_backend():
    rows, skipped = ev.run_weight_experiment(config(), catalogue(), fake_full_backend())
    assert skipped == [] and len(rows) == 12 * 2 * 3
    first = [r for r in rows if r["genre_weight"] == 0.0]
    later = [r for r in rows if r["genre_weight"] == 0.5]
    assert all(r["previous_genre_weight"] is None and r["top5_overlap_previous"] is None for r in first)
    assert all(r["previous_genre_weight"] == 0.0 and 0 <= r["top5_overlap_previous"] <= 1 for r in later)
    assert all(len(r["retrieved_album_ids"]) == 5 for r in rows)


def test_surprise_experiment_keeps_empty_cases():
    rows, _ = ev.run_surprise_experiment(config(), catalogue(), fake_full_backend(empty_for={"10"}))
    assert len(rows) == 12 * 2
    empty = [r for r in rows if r["album_id"] == "10"]
    assert all(r["candidate_count"] == 0 and r["recommended_album_id"] == ""
               and r["evaluation_note"] == "no_candidates" for r in empty)
    full = [r for r in rows if r["album_id"] == "20"]
    assert all(r["candidate_count"] == 11 and r["recommended_album_id"] for r in full)


def test_plots_render_for_every_experiment(tmp_path):
    results = ev.run_experiments(config(), catalogue(), fake_full_backend(empty_for={"10"}))
    paths = ev.plot_results(results, tmp_path)
    names = sorted(p.name for p in paths)
    assert names == ["diversity_groups.png", "diversity_scatter_mean.png", "diversity_scatter_medoid.png",
                     "stability_by_fraction.png", "stability_by_setting.png",
                     "surprise_comparison.png", "weight_sensitivity.png"]
    assert all(p.stat().st_size > 5000 for p in paths)


# --- end to end ---------------------------------------------------------------------

def write_project(root, n_albums=12, tracks_per_album=6):
    art = catalogue(n_albums, tracks_per_album)
    albums = [{"album_id": a, "title": f"Album {a}", "artist_ids": [a], "track_ids": art["valid_track_ids"][a],
               "genre_ids": ["1"], "usable_track_count": tracks_per_album} for a in art["album_ids"]]
    write_table(root / "data/prepared/albums.csv", "albums", albums)
    write_table(root / "data/prepared/album_genre_index.csv", "album_genre_index",
                [{"row_index": i, "album_id": a, "has_genres": True} for i, a in enumerate(art["album_ids"])])
    # A's multi-hot genre matrix (float32, aligned with album_genre_index.csv), as data.py writes it.
    genres = np.zeros((n_albums, 4), dtype=np.float32)
    genres[np.arange(n_albums), np.arange(n_albums) % 4] = 1.0
    np.save(root / "data/prepared/album_genres.npy", genres)
    emb = root / "data/embeddings/default"
    emb.mkdir(parents=True)
    np.save(emb / "track_embeddings.npy", art["track_embeddings"])
    write_table(emb / "track_index.csv", "track_index",
                [{"row_index": i, "track_id": t} for i, t in enumerate(art["track_ids"])])
    rep_cfg = {"paths": {"albums": "data/prepared/albums.csv",
                         "genre_index": "data/prepared/album_genre_index.csv",
                         "embeddings_dir": "data/embeddings/default",
                         "output_dir": "data/representations/default"},
               "min_tracks": 3, "aggregations": ["mean", "medoid"],
               "track_settings": ["one", "three", "half", "full"], "repeats": 3, "seed": 42,
               "diversity_center": "full_mean"}
    representation.run_pipeline(rep_cfg, root)


def eval_config(**overrides):
    cfg = config(**overrides)
    cfg["paths"] = {"prepared_dir": "data/prepared", "embeddings_dir": "data/embeddings/default",
                    "representation_dir": "data/representations/default", "output_dir": "outputs/experiments"}
    return cfg


def test_pipeline_end_to_end_and_reproducible(tmp_path):
    write_project(tmp_path)
    manifest = ev.run_pipeline(eval_config(), tmp_path)
    out = tmp_path / "outputs/experiments"
    assert manifest["retrieval_backend"] == "baseline_audio_only"
    assert manifest["counts"]["stability"] == 12 * 2 * 10
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    stability = read_table(out / "stability.csv", "stability")
    assert len(stability) == manifest["counts"]["stability"]
    first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    ev.run_pipeline(eval_config(), tmp_path)
    second = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert first == second


def test_baseline_loads_genre_matrix_with_three_column_index(tmp_path):
    write_project(tmp_path)
    art = baseline.load_baseline_artifacts(tmp_path / "data/representations/default",
                                           tmp_path / "data/prepared", tmp_path / "data/embeddings/default")
    assert art["album_genres"].shape == (12, 4) and art["album_genres"].dtype == np.float32
    assert art["genre_row"]["10"] == 0 and art["album_genres"][art["genre_row"]["20"]][1] == 1.0


def test_baseline_rejects_misaligned_genre_matrix(tmp_path):
    write_project(tmp_path)
    np.save(tmp_path / "data/prepared/album_genres.npy", np.zeros((5, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="rows"):
        baseline.load_baseline_artifacts(tmp_path / "data/representations/default",
                                         tmp_path / "data/prepared", tmp_path / "data/embeddings/default")


def test_pipeline_refuses_config_that_differs_from_representations(tmp_path):
    write_project(tmp_path)
    with pytest.raises(ValueError, match="seed"):
        ev.run_pipeline(eval_config(seed=7), tmp_path)
    with pytest.raises(ValueError, match="repeats"):
        ev.run_pipeline(eval_config(repeats=20), tmp_path)


def test_shared_backend_requested_but_missing_raises(tmp_path):
    write_project(tmp_path)
    with pytest.raises(NotImplementedError):
        ev.run_pipeline(eval_config(retrieval_backend="shared"), tmp_path)


def test_diversity_groups_plot_places_points_on_their_own_ticks(tmp_path, monkeypatch):
    """Settings not run (e.g. five) must not shift points off their x-axis labels."""
    import matplotlib.axes
    plotted = []
    original = matplotlib.axes.Axes.plot
    monkeypatch.setattr(matplotlib.axes.Axes, "plot",
                        lambda self, xs, *a, **k: plotted.append(list(xs)) or original(self, xs, *a, **k))
    results = ev.run_experiments(config(), catalogue())
    ev.plot_diversity(results["stability"], results["analysis"]["diversity"], tmp_path)
    assert plotted and all(xs == [0, 1, 2] for xs in plotted)   # one, three, half

def test_plot_font_is_installed_so_matplotlib_never_warns(caplog):
    import logging
    plt = ev._pyplot()
    assert plt.rcParams["font.family"][0] in ev.PLOT_FONTS
    with caplog.at_level(logging.WARNING, logger="matplotlib.font_manager"):
        fig, ax = plt.subplots()
        ax.set_title("x")
        fig.savefig(__import__("io").BytesIO(), format="png")
        plt.close(fig)
    assert not [r for r in caplog.records if "findfont" in r.getMessage()]