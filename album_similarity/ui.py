"""Streamlit front end: search for an album, see its Top-5 neighbours, try Surprise Me,
and browse the experiment results.
 
Run with:  python -m album_similarity.ui --config configs/ui.yaml
(needs the ui extra: python -m pip install -e ".[ui]")
 
Look and feel come from .streamlit/config.toml at the repository root: light theme only
(the theme menu is removed), white / black / green, JetBrains Mono. The page is a single
centred column with the search near the top, like a search engine's start page.
 
The UI never samples tracks, aggregates vectors, or scores albums itself: every query
goes through retrieve() with a RetrievalRequest, exactly like the experiments. The
backend is chosen as in evaluation (retrieval_backend: auto): Person D's retrieval when
implemented, otherwise the audio-only baseline, under which the genre weight and
Surprise Me are disabled and say why.
 
Data-shaping helpers (album_label, filter_albums, result_cards, ...) are plain functions
without Streamlit, so they are unit-tested directly.
"""
import html
import json
import random
import subprocess
import sys
from pathlib import Path
 
if __name__ == "__main__" and __package__ in (None, ""):
    # `streamlit run album_similarity/ui.py` executes this file as a script. Put the
    # project root on the path so the package imports, and take the package folder off
    # it: Streamlit adds the script's folder, which would expose data.py, utils.py, ...
    # as top-level modules that could shadow third-party imports of the same name.
    _package_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if str(Path(p or ".").resolve()) != _package_dir]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
 
import numpy as np
 
from album_similarity.contracts import RetrievalRequest
from album_similarity.representation import _sort_id, resolve_track_count
from album_similarity.utils import read_table, run_module
 
# Order shown in the "how many tracks" control.
SETTINGS = ("one", "three", "five", "half", "full")
SETTING_LABELS = {"one": "1 track", "three": "3 tracks", "five": "5 tracks",
                  "half": "half of the album", "full": "full album"}
STRATEGY_LABELS = {"surprise_a": "strategy A", "surprise_b": "strategy B"}
GREEN = "#15803d"
FIGURES = {
    "rq1": [("stability_by_setting.png", "Top-5 overlap and vector cosine with the full album, per setting (95% CI)."),
            ("stability_by_fraction.png", "Top-5 overlap against the fraction of the album heard.")],
    "rq2": [("diversity_groups.png", "Stability per diversity tertile."),
            ("diversity_scatter_mean.png", "Each dot is an album (mean aggregation)."),
            ("diversity_scatter_medoid.png", "Each dot is an album (medoid aggregation).")],
    "rq3": [("weight_sensitivity.png", "How the Top-5 changes as genre weight grows.")],
    "surprise": [("surprise_comparison.png", "Surprise strategies A and B compared.")],
}
 
# Layout only; colours and font come from .streamlit/config.toml. Selectors cover both
# the older (.block-container) and newer (data-testid) Streamlit class names.
PAGE_CSS = f"""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{ display: none; }}
.block-container, [data-testid="stMainBlockContainer"] {{ max-width: 880px; padding-top: 1.5rem; }}
.as-hero {{ text-align: center; margin: 7vh 0 1.6rem 0; }}
.as-hero h1 {{ font-size: 2.5rem; font-weight: 700; letter-spacing: -0.03em; margin: 0; padding: 0; }}
.as-hero h1 .as-accent {{ color: {GREEN}; }}
.as-hero p {{ color: #555555; margin: 0.5rem 0 0 0; font-size: 0.95rem; }}
.as-muted {{ color: #555555; font-size: 0.85rem; }}
.as-rank {{ color: {GREEN}; font-weight: 700; font-size: 1.25rem; }}
.as-title {{ font-weight: 700; font-size: 1.02rem; }}
.as-score {{ color: {GREEN}; font-weight: 700; font-size: 1.1rem; text-align: right; }}
.as-score-label {{ color: #555555; font-size: 0.72rem; text-align: right; }}
.as-tag {{ display: inline-block; border: 1px solid {GREEN}; color: {GREEN}; border-radius: 999px;
          padding: 0 0.5rem; margin: 0.15rem 0.25rem 0 0; font-size: 0.75rem; }}
</style>
"""
 
 
# --- plain helpers (no Streamlit) ---------------------------------------------------
 
def album_label(album_id, meta):
    """Text in the search box. Genres are part of it, so typing a genre name also finds
    albums: 'Night Drives · Ambient, Drone · album 1889'."""
    title = meta.get("title") or "Untitled album"
    genres = ", ".join(meta.get("genre_names", [])) or "no genre"
    return f"{title} · {genres} · album {album_id}"
 
 
def format_artists(artist_ids, limit=3):
    """'12, 40, 7 +5 more' so compilation albums don't flood the page."""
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
 
 
def genre_tree(genre_rows):
    """{genre_id: set of itself and every descendant} from genres.csv rows."""
    children = {}
    for row in genre_rows:
        if row.get("parent_id"):
            children.setdefault(row["parent_id"], set()).add(row["genre_id"])
    tree = {}
 
    def collect(genre_id, seen):
        if genre_id in seen:              # guard against cycles in bad metadata
            return set()
        seen.add(genre_id)
        found = {genre_id}
        for child in children.get(genre_id, ()):
            found |= collect(child, seen)
        return found
 
    for row in genre_rows:
        tree[row["genre_id"]] = collect(row["genre_id"], set())
    return tree
 
 
def genre_options(album_metadata, genre_rows):
    """Genre tags worth offering: [(genre_id, name, album_count)] for every genre that
    matches at least one album directly or through a subgenre, most albums first."""
    tree = genre_tree(genre_rows)
    names = {row["genre_id"]: row["name"] for row in genre_rows}
    names.update(genre_name_map(album_metadata))
    album_genres = [set(meta["genre_ids"]) for meta in album_metadata.values()]
    options = []
    for genre_id in sorted(set(tree) | set(names), key=_sort_id):
        family = tree.get(genre_id, {genre_id})
        count = sum(1 for genres in album_genres if genres & family)
        if count:
            options.append((genre_id, names.get(genre_id, f"genre {genre_id}"), count))
    options.sort(key=lambda o: (-o[2], o[1].lower()))
    return options
 
 
def filter_albums(album_metadata, selected_genre_ids, tree):
    """Album IDs (numeric order) tagged with any selected genre or one of its subgenres;
    every album when nothing is selected."""
    album_ids = sorted(album_metadata, key=_sort_id)
    if not selected_genre_ids:
        return album_ids
    wanted = set()
    for genre_id in selected_genre_ids:
        wanted |= tree.get(genre_id, {genre_id})
    return [a for a in album_ids if wanted & set(album_metadata[a]["genre_ids"])]
 
 
def available_settings(track_count):
    """Track settings this album supports, in display order (5 tracks needs 5 tracks)."""
    out = []
    for setting in SETTINGS:
        try:
            resolve_track_count(track_count, setting)
            out.append(setting)
        except ValueError:
            pass
    return out
 
 
def setting_caption(setting, track_count):
    used = resolve_track_count(track_count, setting)
    return f"uses {used} of {track_count} tracks"
 
 
def result_cards(response, album_metadata):
    """Display data for each result; metadata joined by album_id only."""
    names = genre_name_map(album_metadata)
    cards = []
    for result in response.results:
        meta = album_metadata.get(result.album_id, {})
        cards.append({
            "rank": result.rank,
            "album_id": result.album_id,
            "title": meta.get("title") or "Untitled album",
            "artists": format_artists(meta.get("artist_ids", [])),
            "genres": list(meta.get("genre_names", [])),
            "shared_genres": [names.get(g, g) for g in result.shared_genre_ids],
            "audio_similarity": float(result.audio_similarity_raw),
            "genre_score": None if result.genre_score is None else float(result.genre_score),
            "final_score": float(result.final_score),
        })
    return cards
 
 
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
 
 
def markdown_table(rows):
    """Small GitHub-style table: no index column, and it uses the theme font."""
    if not rows:
        return ""
    columns = list(rows[0])
    clean = lambda v: str(v).replace("|", "/")
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(clean(row[c]) for c in columns) + " |" for row in rows]
    return "\n".join(lines)
 
 
def _fmt(value, digits=3):
    return None if value is None else round(float(value), digits)
 
 
def _tags(names):
    return "".join(f'<span class="as-tag">{html.escape(n)}</span>' for n in names)
 
 
# --- data loading -------------------------------------------------------------------
 
def load_demo_data(config, project_root):
    """Read precomputed artifacts and optional experiment summaries; return
    artifacts/album_metadata/experiment_results without running MERT.
 
    Returns:
        dict with backend, artifacts, retrieval_config, genres (genres.csv rows, or []),
        album_metadata (keyed by album_id: title, artist_ids, genre_ids, genre_names,
        track_count, has_genres, diversity), and experiment_results (None when the
        experiments have not been run).
    """
    from album_similarity.evaluation import open_backend
    root = Path(project_root)
    paths = config["paths"]
    backend, artifacts, retrieval_config = open_backend(paths, root, config.get("retrieval_backend", "auto"))
 
    genres_path = root / paths["prepared_dir"] / "genres.csv"
    genres = read_table(genres_path, "genres") if genres_path.is_file() else []
    genre_names = {row["genre_id"]: row["name"] for row in genres}
 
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
        "genres": genres,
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
 
 
# --- Streamlit rendering ------------------------------------------------------------
 
def _st():
    import streamlit as st
    return st
 
 
def render_query_controls(album_metadata, config):
    """Render the centred search (name or genre text, genre tags, random album) and the
    query settings; return a RetrievalRequest, or None until an album is chosen.
 
    config["runtime"] (set by build_app) carries genres (genres.csv rows) and whether
    genre weighting is available; without it the weight is fixed at 0.0.
    """
    st = _st()
    runtime = config.get("runtime", {})
    genre_rows = runtime.get("genres", [])
    tree = genre_tree(genre_rows)
    options = genre_options(album_metadata, genre_rows)
    option_label = {genre_id: f"{name} ({count})" for genre_id, name, count in options}
 
    # Drop stored tags that are no longer offered (e.g. after the data changed): Streamlit
    # rejects widget values outside the options, and the summary line needs their names.
    if "genre_tags" in st.session_state:
        st.session_state["genre_tags"] = [g for g in st.session_state["genre_tags"] if g in option_label]
    selected_genres = st.multiselect(
        "Genre tags", [genre_id for genre_id, _, _ in options], key="genre_tags",
        format_func=lambda g: option_label.get(g, g), placeholder="filter by genre tags (optional)",
        label_visibility="collapsed")
    candidates = filter_albums(album_metadata, selected_genres, tree)
    current = st.session_state.get("query_album")
    if current is not None and current not in album_metadata:
        st.session_state["query_album"] = current = None
    shown = candidates if current is None or current in candidates else [current] + candidates
 
    def pick_random():
        pool = filter_albums(album_metadata, st.session_state.get("genre_tags", []), tree)
        if pool:
            st.session_state["query_album"] = random.choice(pool)
 
    search_col, random_col = st.columns([5, 1], vertical_alignment="bottom")
    with search_col:
        # Only pass index=None on first load: once "random" has set the value through
        # session_state, also passing a default makes Streamlit show a warning.
        first_load = {} if "query_album" in st.session_state else {"index": None}
        st.selectbox("Search", shown, key="query_album", **first_load,
                     format_func=lambda a: album_label(a, album_metadata[a]),
                     placeholder="search albums by name or genre...", label_visibility="collapsed")
    with random_col:
        st.button("random", on_click=pick_random, disabled=not candidates,
                  help="Pick a random album (within the selected genre tags).")
    tag_note = f" tagged {', '.join(option_label[g].rsplit(' (', 1)[0] for g in selected_genres)}" \
        if selected_genres else ""
    st.markdown(f'<div class="as-muted" style="text-align:center">{len(candidates)} albums{html.escape(tag_note)}'
                "</div>", unsafe_allow_html=True)
 
    album_id = st.session_state.get("query_album")
    if album_id is None:
        return None
    track_count = album_metadata[album_id]["track_count"]
    allowed = available_settings(track_count)
    if st.session_state.get("track_setting") not in allowed:
        st.session_state["track_setting"] = "full"
 
    st.markdown("**How many tracks should be used?**")
    setting = st.segmented_control("How many tracks should be used?", allowed, key="track_setting",
                                   format_func=SETTING_LABELS.get, label_visibility="collapsed")
    setting = setting or "full"     # clicking the selected option again clears it
    note = setting_caption(setting, track_count)
    if "five" not in allowed:
        note += " · 5 tracks needs an album with at least 5"
    st.caption(note)
 
    genre_available = runtime.get("genre_available", False)
    with st.expander("more options"):
        left, right = st.columns(2)
        with left:
            seed = st.number_input("sampling seed", min_value=0, value=int(config.get("seed", 42)), step=1,
                                   disabled=setting == "full", key="seed",
                                   help="Which tracks get picked. Same seed, same tracks.")
            aggregation = st.radio("album vector", ("mean", "medoid"), horizontal=True, key="aggregation",
                                   help="Mean averages the tracks; medoid uses the most typical single track.")
        with right:
            default_weight = float(runtime.get("default_genre_weight", 0.5)) if genre_available else 0.0
            weight = st.slider("genre weight", 0.0, 1.0, default_weight, 0.05, key="genre_weight",
                               disabled=not genre_available, help="0 = sound only, 1 = genre labels only.")
            exclude = st.toggle("hide albums by the same artist", key="exclude_same_artist")
        if not genre_available:
            st.caption("Genre weighting turns on once the full retrieval module is in place; "
                       "results are currently sound-only.")
 
    return RetrievalRequest(
        query_album_id=album_id, aggregation=aggregation, track_setting=setting, seed=int(seed),
        genre_weight=float(weight if genre_available else 0.0), top_k=int(config.get("top_k", 5)),
        exclude_same_artist=bool(exclude))
 
 
def render_query_details(request, response, album_metadata):
    """Display the query album, actual tracks, seed, diversity, and missing-label warnings;
    update the page and return None."""
    st = _st()
    meta = album_metadata[request.query_album_id]
    percentile = diversity_percentile(meta["diversity"], [m["diversity"] for m in album_metadata.values()])
    with st.container(border=True):
        st.markdown(f'<div class="as-muted">your album</div>'
                    f'<div class="as-title">{html.escape(meta["title"] or "Untitled album")}</div>'
                    f'<div class="as-muted">album {html.escape(request.query_album_id)} · artist '
                    f'{html.escape(format_artists(meta["artist_ids"]) or "unknown")}</div>'
                    f'<div>{_tags(meta["genre_names"]) or "<span class=as-muted>no genre labels</span>"}</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3)
        cols[0].metric("tracks used", f"{response.actual_track_count} of {meta['track_count']}")
        cols[1].metric("seed", "-" if request.track_setting == "full" else str(request.seed))
        cols[2].metric("diversity", f"{meta['diversity']:.3f}",
                       help=f"Mean cosine distance of tracks to the album average. More varied than "
                            f"{percentile:.0f}% of albums. Varied albums give less stable results "
                            "when only part of them is used.")
        with st.expander(f"track IDs used ({response.actual_track_count})"):
            st.write(", ".join(response.selected_track_ids))
    if not meta["has_genres"]:
        st.warning("This album has no genre labels, so its genre score is unavailable.")
    for warning in response.warnings:
        st.warning(warning)
 
 
def render_results(response, album_metadata):
    """Display Top-K, audio/genre/fusion scores, and shared genres; join metadata only by
    album_id and return None."""
    st = _st()
    cards = result_cards(response, album_metadata)
    if not cards:
        st.info("No candidate albums matched these settings.")
        return
    genre_mode = any(card["genre_score"] is not None for card in cards)
    for card in cards:
        with st.container(border=True):
            rank_col, body_col, score_col = st.columns([0.7, 6, 1.8], vertical_alignment="center")
            rank_col.markdown(f'<div class="as-rank">#{card["rank"]}</div>', unsafe_allow_html=True)
            shared = (f'<div class="as-muted">shared: {html.escape(", ".join(card["shared_genres"]))}</div>'
                      if card["shared_genres"] else "")
            body_col.markdown(
                f'<div class="as-title">{html.escape(card["title"])}</div>'
                f'<div class="as-muted">album {html.escape(card["album_id"])} · artist '
                f'{html.escape(card["artists"] or "unknown")}</div>'
                f'<div>{_tags(card["genres"])}</div>{shared}', unsafe_allow_html=True)
            if genre_mode:
                genre_text = "-" if card["genre_score"] is None else f'{card["genre_score"]:.2f}'
                score_html = (f'<div class="as-score">{card["final_score"]:.3f}</div>'
                              f'<div class="as-score-label">final · audio {card["audio_similarity"]:.3f}'
                              f' · genre {genre_text}</div>')
            else:
                score_html = (f'<div class="as-score">{card["audio_similarity"]:.3f}</div>'
                              '<div class="as-score-label">audio similarity</div>')
            score_col.markdown(score_html, unsafe_allow_html=True)
 
 
def render_surprise_controls(config):
    """Render the Surprise button and strategy selector; return None before a click, otherwise
    surprise_a or surprise_b. Do not silently choose an undecided default."""
    st = _st()
    runtime = config.get("runtime", {})
    st.markdown("#### surprise me")
    if not runtime.get("surprise_available", False):
        st.caption("Surprise Me will be available once the full retrieval module is in place.")
        return None
    default = runtime.get("default_strategy")
    options = list(STRATEGY_LABELS)
    strategy = st.radio("strategy", options, horizontal=True, key="surprise_strategy",
                        format_func=STRATEGY_LABELS.get,
                        index=options.index(default) if default in options else None)
    clicked = st.button("surprise me", type="primary", disabled=strategy is None)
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
    with st.container(border=True):
        st.markdown(f'<div class="as-title">{html.escape(meta.get("title") or "Untitled album")}</div>'
                    f'<div class="as-muted">album {html.escape(pick.album_id)}</div>'
                    f'<div>{_tags(meta.get("genre_names", []))}</div>', unsafe_allow_html=True)
        st.write(surprise_explanation(pick))
        if pick.surprise_score is not None:
            st.caption(f"surprise score {pick.surprise_score:.3f}")
 
 
def render_experiment_summary(experiment_results):
    """Display existing experiment plots and summaries, reporting missing data without
    rerunning experiments; return None."""
    st = _st()
    if experiment_results is None:
        st.info("No experiment results yet. Generate them with:\n\n"
                "`python -m album_similarity.evaluation --config configs/evaluation.yaml`")
        return
    backend = experiment_results["manifest"].get("retrieval_backend", "unknown")
    st.caption(f"results from `{experiment_results['directory']}` · retrieval backend: {backend}")
    figures = experiment_results["figures"]
 
    def show(section):
        shown = False
        for name, caption in FIGURES[section]:
            if name in figures:
                st.image(figures[name], caption=caption)
                shown = True
        return shown
 
    rq1, rq2, rq3, surprise = st.tabs(["RQ1 · partial albums", "RQ2 · diversity",
                                       "RQ3 · genre weight", "surprise me"])
    with rq1:
        overlap = summary_pivot(experiment_results["summary"], "stability", "top5_overlap")
        if overlap:
            st.markdown(markdown_table(
                [{"tracks used": SETTING_LABELS.get(s, s), **{a: f"{v:.3f}" for a, v in vals.items()}}
                 for s, vals in sorted(overlap.items(), key=lambda kv: SETTINGS.index(kv[0]))]))
            st.caption("Mean top-5 overlap with the full-album result (1.000 = identical).")
        show("rq1")
        coverage = experiment_results["analysis"].get("diversity", {}).get("coverage", [])
        for c in (c for c in coverage if c["albums_where_setting_is_whole_album"]):
            st.caption(f"Note: for {c['albums_where_setting_is_whole_album']} albums, "
                       f"'{SETTING_LABELS.get(c['track_setting'], c['track_setting'])}' is the whole album. "
                       f"Without them, {c['aggregation']} overlap is "
                       f"{c['mean_top5_overlap_excluding_whole_album']:.3f} instead of {c['mean_top5_overlap']:.3f}.")
    with rq2:
        correlations = [c for c in experiment_results["analysis"].get("diversity", {}).get("correlations", [])
                        if c["metric"] == "top5_overlap"]
        if correlations:
            st.markdown(markdown_table(
                [{"album vector": c["aggregation"],
                  "tracks used": SETTING_LABELS.get(c["track_setting"], c["track_setting"]),
                  "Spearman rho": f"{c['spearman_rho']:.3f}", "albums": c["n_albums"]}
                 for c in correlations]))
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
 
 
# --- app ----------------------------------------------------------------------------
 
def build_app(config, project_root):
    """Build the Streamlit page using precomputed data, controls, and shared retrieve; return
    None without launching a nested server."""
    st = _st()
    st.set_page_config(page_title="album similarity", layout="centered",
                       initial_sidebar_state="collapsed")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
 
    @st.cache_resource(show_spinner="loading album vectors...")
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
        "genres": data["genres"],
        "genre_available": backend.supports_genre_and_surprise,
        "surprise_available": backend.supports_genre_and_surprise,
        "default_genre_weight": data["retrieval_config"].get("genre_weight", 0.5),
        "default_strategy": surprise_cfg.get("default_strategy"),
    })
 
    search_tab, results_tab = st.tabs(["search", "experiment results"])
    with search_tab:
        st.markdown('<div class="as-hero"><h1>Album Similarity</h1>'
                    f'<p>find albums that sound alike - {len(data["album_metadata"])} albums - '
                    f'{html.escape(backend.name)}</p></div>', unsafe_allow_html=True)
        request = render_query_controls(data["album_metadata"], runtime_config)
        if request is not None:
            try:
                response = backend.retrieve(request, data["artifacts"], data["retrieval_config"])
            except (ValueError, NotImplementedError) as exc:
                st.error(f"Retrieval failed: {exc}")
                response = None
            if response is not None:
                render_query_details(request, response, data["album_metadata"])
                st.markdown(f"#### top {request.top_k} similar albums")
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
    --render branch to prevent repeated launches and return None.
 
    Runs from the project root so Streamlit picks up .streamlit/config.toml (theme, font).
    """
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
 