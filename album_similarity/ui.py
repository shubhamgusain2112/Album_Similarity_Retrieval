import json
import random
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _package_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if str(Path(p or ".").resolve()) != _package_dir]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from album_similarity.contracts import RetrievalRequest
from album_similarity.representation import _sort_id
from album_similarity.utils import read_table, run_module

SETTINGS = ("full", "half", "three", "one")
SETTING_LABELS = {"full": "Whole album", "half": "Half the tracks", "three": "Three tracks", "one": "One track"}
STRATEGY_LABELS = {"surprise_a": "Strategy A", "surprise_b": "Strategy B"}
FIGURES = {
    "rq1": [("stability_by_setting.png", "Top-5 overlap and vector cosine with the full album, per setting (95% CI)."),
            ("stability_by_fraction.png", "Top-5 overlap against the fraction of the album heard.")],
    "rq2": [("diversity_groups.png", "Stability per diversity tertile."),
            ("diversity_scatter_mean.png", "Each dot is an album (mean aggregation)."),
            ("diversity_scatter_medoid.png", "Each dot is an album (medoid aggregation).")],
    "rq3": [("weight_sensitivity.png", "How the Top-5 changes as genre weight grows.")],
    "surprise": [("surprise_comparison.png", "Surprise strategies A and B compared.")],
}


def album_label(album_id, meta):
    """Text shown in the album picker, e.g. 'Night Drives - album 1889 (6 tracks)'."""
    title = meta.get("title") or "Untitled album"
    return f"{title} - album {album_id} ({meta['track_count']} tracks)"


def format_artists(artist_ids, limit=3):
    """'12, 40, 7 +5 more' so compilation albums don't flood the table."""
    artist_ids = list(artist_ids)
    shown = ", ".join(artist_ids[:limit])
    return shown + (f" +{len(artist_ids) - limit} more" if len(artist_ids) > limit else "")


def diversity_percentile(value, all_values):
    """Share of albums (0-100) that are less varied than this one."""
    values = np.asarray(all_values, dtype=float)
    return float(100.0 * np.mean(values < value)) if len(values) else 0.0


def genre_name_map(album_metadata):
    names = {}
    for meta in album_metadata.values():
        names.update(zip(meta["genre_ids"], meta["genre_names"]))
    return names


def _fmt(value, digits=3):
    return None if value is None else round(float(value), digits)


def results_table(response, album_metadata):
    """Rows for the Top-K table; metadata joined by album_id only."""
    names = genre_name_map(album_metadata)
    rows = []
    for result in response.results:
        meta = album_metadata.get(result.album_id, {})
        rows.append({
            "Rank": result.rank,
            "Album": meta.get("title") or "Untitled album",
            "Album ID": result.album_id,
            "Artist IDs": format_artists(meta.get("artist_ids", [])),
            "Audio similarity": _fmt(result.audio_similarity_raw),
            "Audio score": _fmt(result.audio_score),
            "Genre score": _fmt(result.genre_score),
            "Final score": _fmt(result.final_score),
            "Shared genres": ", ".join(names.get(g, g) for g in result.shared_genre_ids),
        })
    return rows


def summary_pivot(summary_rows, experiment, metric):
    """{setting/weight group: {aggregation: mean}} from summary.csv rows, for small tables."""
    table = {}
    for row in summary_rows:
        if row["experiment"] == experiment and row["metric"] == metric:
            aggregation, _, group = row["group"].partition("/")
            table.setdefault(group or aggregation, {})[aggregation if group else "value"] = float(row["mean"])
    return table


def surprise_explanation(result):
    """One factual sentence on why a Surprise pick is cross-modal."""
    audio = result.audio_score
    genre = result.genre_score
    if genre is None:
        return (f"Audio score {audio:.2f}. One of the two albums has no genre labels, so the "
                "genre side of the comparison is unknown.")
    if audio >= genre:
        return (f"It sounds close to your album (audio score {audio:.2f}) while sharing fewer "
                f"genre labels (genre score {genre:.2f}).")
    return (f"It shares genre labels with your album (genre score {genre:.2f}) while sounding "
            f"different (audio score {audio:.2f}).")


def load_demo_data(config, project_root):
    """Read precomputed artifacts and optional experiment summaries; return
    artifacts/album_metadata/experiment_results without running MERT.

    Returns:
        dict with backend, artifacts, retrieval_config, album_metadata (keyed by album_id:
        title, artist_ids, genre_ids, genre_names, track_count, has_genres, diversity),
        and experiment_results (None when the experiments have not been run).
    """
    from album_similarity.evaluation import open_backend
    root = Path(project_root)
    paths = config["paths"]
    backend, artifacts, retrieval_config = open_backend(paths, root, config.get("retrieval_backend", "auto"))

    genre_names = {}
    genres_path = root / paths["prepared_dir"] / "genres.csv"
    if genres_path.is_file():
        genre_names = {row["genre_id"]: row["name"] for row in read_table(genres_path, "genres")}

    album_metadata = {}
    for album_id in artifacts["album_ids"]:
        record = artifacts["albums"][album_id]
        genre_ids = list(record.get("genre_ids", []))
        album_metadata[album_id] = {
            "title": record.get("title", ""),
            "artist_ids": list(record.get("artist_ids", [])),
            "genre_ids": genre_ids,
            "genre_names": [genre_names.get(g, f"genre {g}") for g in genre_ids],
            "track_count": len(artifacts["valid_track_ids"][album_id]),
            "has_genres": bool(artifacts["has_genres"].get(album_id, bool(genre_ids))),
            "diversity": float(artifacts["diversity"][album_id]),
        }
    return {
        "backend": backend,
        "artifacts": artifacts,
        "retrieval_config": retrieval_config,
        "album_metadata": album_metadata,
        "experiment_results": _with_directory(load_experiment_results(root / paths["experiment_dir"]),
                                              paths["experiment_dir"]),
    }


def _with_directory(results, shown_path):
    if results is not None:
        results["directory"] = shown_path   # project-relative, for display
    return results


def load_experiment_results(experiment_dir):
    """Summary, analysis, skipped cases, and figure paths, or None if never run."""
    experiment_dir = Path(experiment_dir)
    if not (experiment_dir / "summary.csv").is_file():
        return None

    def load_json(name, default):
        path = experiment_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    figures_dir = experiment_dir / "figures"
    return {
        "directory": str(experiment_dir),
        "summary": read_table(experiment_dir / "summary.csv", "summary"),
        "analysis": load_json("analysis.json", {}),
        "skipped": load_json("skipped.json", []),
        "manifest": load_json("manifest.json", {}),
        "figures": {p.name: str(p) for p in sorted(figures_dir.glob("*.png"))} if figures_dir.is_dir() else {},
    }



def _st():
    import streamlit as st
    return st


def render_query_controls(album_metadata, config):
    """Render query, aggregation, track setting, seed, weight, and artist-exclusion controls;
    return a validated RetrievalRequest.

    config["runtime"]["genre_available"] (set by build_app) enables the genre slider;
    without it the weight is fixed at 0.0, the only value the baseline supports.
    """
    st = _st()
    runtime = config.get("runtime", {})
    album_ids = sorted(album_metadata, key=_sort_id)
    if "query_album" not in st.session_state or st.session_state["query_album"] not in album_metadata:
        st.session_state["query_album"] = album_ids[0]

    def pick_random():
        st.session_state["query_album"] = random.choice(album_ids)

    side = st.sidebar
    side.header("Query")
    side.selectbox("Album (type to search)", album_ids, key="query_album",
                   format_func=lambda a: album_label(a, album_metadata[a]))
    side.button("Random album", on_click=pick_random)

    setting = side.selectbox("How much of the album to use", SETTINGS,
                             format_func=SETTING_LABELS.get, key="track_setting",
                             help="Fewer tracks simulates having heard only part of the album.")
    seed = side.number_input("Sampling seed", min_value=0, value=int(config.get("seed", 42)), step=1,
                             disabled=setting == "full", key="seed",
                             help="Which tracks get picked. Same seed, same tracks.")
    aggregation = side.radio("Album vector", ("mean", "medoid"), horizontal=True, key="aggregation",
                             format_func={"mean": "Mean", "medoid": "Medoid"}.get,
                             help="Mean averages the tracks; medoid uses the most typical single track.")
    genre_available = runtime.get("genre_available", False)
    default_weight = float(runtime.get("default_genre_weight", 0.5)) if genre_available else 0.0
    weight = side.slider("Genre weight", 0.0, 1.0, default_weight, 0.05, key="genre_weight",
                         disabled=not genre_available,
                         help="0 = sound only, 1 = genre labels only.")
    if not genre_available:
        side.caption("Genre weighting turns on once the full retrieval module is in place; "
                     "results are currently sound-only.")
    exclude = side.checkbox("Hide albums by the same artist", key="exclude_same_artist")

    return RetrievalRequest(
        query_album_id=st.session_state["query_album"], aggregation=aggregation,
        track_setting=setting, seed=int(seed), genre_weight=float(weight if genre_available else 0.0),
        top_k=int(config.get("top_k", 5)), exclude_same_artist=bool(exclude))


def render_query_details(request, response, album_metadata):
    """Display the query album, actual tracks, seed, diversity, and missing-label warnings;
    update the page and return None."""
    st = _st()
    meta = album_metadata[request.query_album_id]
    st.subheader(meta["title"] or "Untitled album")
    st.caption(f"Album {request.query_album_id} · artist {format_artists(meta['artist_ids']) or 'unknown'} · "
               f"{', '.join(meta['genre_names']) or 'no genre labels'}")

    percentile = diversity_percentile(meta["diversity"], [m["diversity"] for m in album_metadata.values()])
    used, total = response.actual_track_count, meta["track_count"]
    cols = st.columns(3)
    cols[0].metric("Tracks used", f"{used} of {total}")
    cols[1].metric("Seed", "-" if request.track_setting == "full" else str(request.seed))
    cols[2].metric("Diversity", f"{meta['diversity']:.3f}",
                   help=f"Mean cosine distance of tracks to the album average. More varied than "
                        f"{percentile:.0f}% of albums. Varied albums give less stable results "
                        "when only part of them is used.")
    with st.expander(f"Track IDs used ({used})"):
        st.write(", ".join(response.selected_track_ids))
    if not meta["has_genres"]:
        st.warning("This album has no genre labels, so its genre score is unavailable.")
    for warning in response.warnings:
        st.warning(warning)


def render_results(response, album_metadata):
    """Display Top-K, audio/genre/fusion scores, and shared genres; join metadata only by
    album_id and return None."""
    st = _st()
    rows = results_table(response, album_metadata)
    if not rows:
        st.info("No candidate albums matched these settings.")
        return
    if all(row["Genre score"] is None for row in rows):
        rows = [{k: v for k, v in row.items() if k not in ("Audio score", "Genre score", "Shared genres")}
                for row in rows]
    st.dataframe(rows, hide_index=True)


def render_surprise_controls(config):
    """Render the Surprise button and strategy selector; return None before a click, otherwise
    surprise_a or surprise_b. Do not silently choose an undecided default."""
    st = _st()
    runtime = config.get("runtime", {})
    st.subheader("Surprise me")
    if not runtime.get("surprise_available", False):
        st.info("Surprise Me will be available once the full retrieval module is in place.")
        return None
    default = runtime.get("default_strategy")
    options = list(STRATEGY_LABELS)
    strategy = st.radio("Strategy", options, horizontal=True, key="surprise_strategy",
                        format_func=STRATEGY_LABELS.get,
                        index=options.index(default) if default in options else None)
    clicked = st.button("Surprise me", type="primary", disabled=strategy is None)
    if strategy is None:
        st.caption("Pick a strategy first; neither is the default until the team chooses one.")
    return strategy if clicked and strategy else None


def render_surprise_result(response, album_metadata):
    """Display the Surprise recommendation and cross-modal explanation, or explain an empty
    result; return None."""
    st = _st()
    if not response.results:
        st.info("No album met this strategy's thresholds for this query. Try the other "
                "strategy or another album.")
        return
    pick = response.results[0]
    meta = album_metadata.get(pick.album_id, {})
    st.markdown(f"**{meta.get('title') or 'Untitled album'}** (album {pick.album_id})")
    st.write(surprise_explanation(pick))
    if pick.surprise_score is not None:
        st.caption(f"Surprise score {pick.surprise_score:.3f}")


def render_experiment_summary(experiment_results):
    """Display existing experiment plots and summaries, reporting missing data without
    rerunning experiments; return None."""
    st = _st()
    if experiment_results is None:
        st.info("No experiment results yet. Generate them with:\n\n"
                "`python -m album_similarity.evaluation --config configs/evaluation.yaml`")
        return
    backend = experiment_results["manifest"].get("retrieval_backend", "unknown")
    st.caption(f"Results from `{experiment_results['directory']}` · retrieval backend: {backend}")
    figures = experiment_results["figures"]

    def show(section):
        shown = False
        for name, caption in FIGURES[section]:
            if name in figures:
                st.image(figures[name], caption=caption)
                shown = True
        return shown

    rq1, rq2, rq3, surprise = st.tabs(["RQ1 · Partial albums", "RQ2 · Diversity",
                                       "RQ3 · Genre weight", "Surprise Me"])
    with rq1:
        overlap = summary_pivot(experiment_results["summary"], "stability", "top5_overlap")
        if overlap:
            st.dataframe([{"Setting": SETTING_LABELS.get(s, s), **{a: round(v, 3) for a, v in vals.items()}}
                          for s, vals in sorted(overlap.items(), key=lambda kv: SETTINGS[::-1].index(kv[0]))],
                         hide_index=True)
            st.caption("Mean top-5 overlap with the full-album result (1.0 = identical).")
        show("rq1")
        coverage = experiment_results["analysis"].get("diversity", {}).get("coverage", [])
        whole = [c for c in coverage if c["albums_where_setting_is_whole_album"]]
        for c in whole:
            st.caption(f"Note: for {c['albums_where_setting_is_whole_album']} albums, '{c['track_setting']}' "
                       f"is the whole album. Without them, {c['aggregation']} overlap is "
                       f"{c['mean_top5_overlap_excluding_whole_album']:.3f} instead of {c['mean_top5_overlap']:.3f}.")
    with rq2:
        correlations = [c for c in experiment_results["analysis"].get("diversity", {}).get("correlations", [])
                        if c["metric"] == "top5_overlap"]
        if correlations:
            st.dataframe([{"Aggregation": c["aggregation"], "Setting": SETTING_LABELS.get(c["track_setting"]),
                           "Spearman rho": _fmt(c["spearman_rho"]), "Albums": c["n_albums"]}
                          for c in correlations], hide_index=True)
            st.caption("Correlation between album diversity and top-5 overlap. Negative = varied "
                       "albums are less stable.")
        show("rq2")
    with rq3:
        if not show("rq3"):
            st.info(_skipped_reason(experiment_results, "weight_sensitivity"))
    with surprise:
        if not show("surprise"):
            st.info(_skipped_reason(experiment_results, "surprise_comparison"))


def _skipped_reason(experiment_results, experiment):
    for item in experiment_results["skipped"]:
        if item.get("experiment") == experiment and "album_id" not in item:
            return f"Not run yet: {item['reason']}."
    return "No results for this experiment yet."


def build_app(config, project_root):
    """Build the Streamlit page using precomputed data, controls, and shared retrieve; return
    None without launching a nested server."""
    st = _st()
    st.set_page_config(page_title="Album Similarity", layout="wide")

    @st.cache_resource(show_spinner="Loading album vectors...")
    def cached(paths_key, root_key, backend_choice):
        return load_demo_data(config, Path(root_key))

    try:
        data = cached(json.dumps(config["paths"], sort_keys=True), str(project_root),
                      config.get("retrieval_backend", "auto"))
    except FileNotFoundError as exc:
        st.error(f"Missing data: {exc}")
        st.info("Run the adapter, data, and representation steps first "
                "(docs/representation_and_evaluation.md, section 1).")
        return None

    backend = data["backend"]
    surprise_cfg = data["retrieval_config"].get("surprise", {}) or {}
    runtime_config = dict(config, runtime={
        "genre_available": backend.supports_genre_and_surprise,
        "surprise_available": backend.supports_genre_and_surprise,
        "default_genre_weight": data["retrieval_config"].get("genre_weight", 0.5),
        "default_strategy": surprise_cfg.get("default_strategy"),
    })

    st.title("Album Similarity")
    st.caption(f"{len(data['album_metadata'])} albums · retrieval: {backend.name}")
    search_tab, results_tab = st.tabs(["Find similar albums", "Experiment results"])

    request = render_query_controls(data["album_metadata"], runtime_config)
    with search_tab:
        try:
            response = backend.retrieve(request, data["artifacts"], data["retrieval_config"])
        except (ValueError, NotImplementedError) as exc:
            st.error(f"Retrieval failed: {exc}")
            response = None
        if response is not None:
            render_query_details(request, response, data["album_metadata"])
            st.markdown(f"#### Top {request.top_k} similar albums")
            render_results(response, data["album_metadata"])
        st.divider()
        strategy = render_surprise_controls(runtime_config)
        if strategy:
            surprise_request = RetrievalRequest(
                query_album_id=request.query_album_id, aggregation=request.aggregation,
                track_setting=request.track_setting, seed=request.seed,
                genre_weight=request.genre_weight, top_k=1,
                exclude_same_artist=request.exclude_same_artist, mode=strategy)
            try:
                render_surprise_result(backend.retrieve(surprise_request, data["artifacts"],
                                                        data["retrieval_config"]), data["album_metadata"])
            except (ValueError, NotImplementedError) as exc:
                st.error(f"Surprise failed: {exc}")
    with results_tab:
        render_experiment_summary(data["experiment_results"])
    return None


def launch(config, project_root, config_path=None):
    """Explicitly launch Streamlit to execute this file via build_app; use the internal
    --render branch to prevent repeated launches and return None."""
    import importlib.util
    if importlib.util.find_spec("streamlit") is None:
        raise SystemExit('Streamlit is not installed. Run: python -m pip install -e ".[ui]"')
    root = Path(project_root)
    config_path = Path(config_path) if config_path else root / "configs" / "ui.yaml"
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
               "--", "--config", str(config_path), "--render"]
    subprocess.run(command, cwd=root, check=False)
    return None


def run_pipeline(config, project_root):
    """Run the UI CLI workflow via launch; the internal render branch calls build_app directly.
    Return None."""
    if config.get("framework", "streamlit") != "streamlit":
        raise ValueError("only framework: streamlit is supported")
    return launch(config, project_root)


def main(argv=None):
    """The sole CLI entry point; supports --config, --help, and --check-config.

    Args:
        argv: Command-line argument list, or None to use the process arguments.
    """
    return run_module("ui", run_pipeline, argv)


if __name__ == "__main__":
    main()