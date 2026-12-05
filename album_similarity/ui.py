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
 
The Apple Music tab (ui_apple.py) takes an album from Apple Music instead, embeds its
previews and searches the same library through the query pipeline.

Data-shaping helpers (album_label, filter_albums, result_cards, ...) are plain functions
without Streamlit, so they are unit-tested directly.
"""
import html
import json
import mimetypes
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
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
STRATEGY_LABELS = {"surprise_a": "A · Same genre, different sound",
                   "surprise_b": "B · Similar sound, different genres"}
GREEN = "#15803d"
LIGHT_GREEN = "#e3f3e8"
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
@import url("https://fonts.googleapis.com/css2?family=Sixtyfour&display=swap");
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{ display: none; }}
.block-container, [data-testid="stMainBlockContainer"] {{ max-width: 1040px; padding-top: 5rem; }}
.as-hero {{ text-align: center; margin: 3vh 0 1.6rem 0; }}
.as-hero h1 {{ font-family: 'Sixtyfour', 'Jetbrains Mono', monospace !important; color: {GREEN};
                font-size: clamp(1.3rem, 4vw, 2.7rem); font-weight: 400;
                letter-spacing: 0.02em; line-height: 1.5; overflow-wrap: anywhere;
                margin: 0; padding: 0.15em 0; }}
.as-hero h1 .as-accent {{ color: {GREEN}; }}
.as-hero p {{ color: #555555; margin: 0.5rem 0 0 0; font-size: 0.95rem; }}
.as-muted {{ color: #555555; font-size: 0.85rem; }}
.as-pool-note {{ text-align: center; margin-bottom: 1.75rem; }}
.as-meta {{ color: #555555; font-size: 0.8rem; margin-top: 0.2rem; overflow-wrap: anywhere; }}
.as-title {{ font-weight: 700; font-size: 1.05rem; line-height: 1.3; overflow-wrap: anywhere; }}
.as-tags {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.55rem; }}
.as-tag {{ border: 2px solid {GREEN}; color: {GREEN}; border-radius: 999px; padding: 0.1rem 0.6rem;
          font-size: 0.72rem; line-height: 1.4; white-space: nowrap; }}
.as-query {{ border: 2px solid {GREEN}; border-radius: 14px; padding: 1.3rem 1.5rem 1.2rem;
            margin: 1.2rem 0 0.4rem 0; background: #ffffff; }}
.as-eyebrow {{ color: {GREEN}; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
              text-transform: uppercase; }}
.as-query-title {{ text-align: center; font-size: 1.85rem; font-weight: 700; line-height: 1.15; letter-spacing: -0.02em;
                  margin: 0.25rem 0 0.15rem 0; overflow-wrap: anywhere; }}
.as-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1.1rem;
            padding-top: 1rem; border-top: 2px solid #e2e8e4; }}
.as-stat-value {{ font-size: 1.3rem; font-weight: 700; }}
.as-stat-label {{ color: #555555; font-size: 0.74rem; margin-top: 0.1rem; }}
.as-card {{ display: flex; align-items: stretch; gap: 0.75rem; border: 2px solid #d5ded8;
           border-radius: 12px; padding: 0.85rem; margin: 0 0 0.65rem 0; background: #ffffff; }}
.as-rank {{ flex: 0 0 1.6rem; display: flex; align-items: center; justify-content: center;
           color: {GREEN}; font-weight: 700; font-size: 1.35rem; border-right: 2px solid #e2e8e4;
           padding-right: 0.65rem; box-sizing: content-box; }}
.as-card-body {{ flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; justify-content: center; }}
.as-card-score {{ flex: 0 0 auto; display: flex; flex-direction: column; justify-content: center;
                 align-items: flex-end; text-align: right; }}
.as-score {{ color: {GREEN}; font-weight: 700; font-size: 1.2rem; }}
.as-score-label {{ color: #555555; font-size: 0.7rem; }}
.as-card-surprise {{ border: 2px dashed {GREEN}; }}
.as-explain {{ margin-top: 0.55rem; color: #111111; }}
/* Experiment-results tabs only (tabs inside a tab): "|" between them, light green when selected. */
[data-testid="stTabs"] [data-testid="stTabs"] [role="tablist"] {{ gap: 1.5rem; }}
[data-testid="stTabs"] [data-testid="stTabs"] [data-testid="stTab"] {{ padding: 0 0.85rem; border-radius: 8px 8px 0 0; }}
[data-testid="stTabs"] [data-testid="stTabs"] [data-testid="stTab"] + [data-testid="stTab"]::before {{
  content: "|"; position: absolute; left: -0.75rem; top: 50%; transform: translate(-50%, -50%);
  color: #9aa5a0; pointer-events: none; }}
[data-testid="stTabs"] [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stTabs"] [data-testid="stTabs"] [data-testid="stTab"][data-selected] {{ background: {LIGHT_GREEN}; }}
.as-data-tiles {{ border-width: 2px; margin-top: 0.5rem; }}
.as-data-tiles .as-stats {{ margin-top: 0; padding-top: 0; border-top: none; }}
.as-data-tiles .as-stat {{ text-align: center; }}
.as-stats-4 {{ grid-template-columns: repeat(4, 1fr); }}
.as-steps {{ display: flex; flex-direction: column; gap: 0.55rem; margin: 0.2rem 0 0.4rem 0; }}
.as-step {{ display: flex; align-items: baseline; gap: 1rem; padding-left: 0.9rem; border-left: 3px solid {GREEN}; }}
.as-step-count {{ flex: 0 0 5.5rem; text-align: right; color: {GREEN}; font-weight: 700; font-size: 1.1rem; }}
.as-kv {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.45rem 1.4rem; font-size: 0.88rem; }}
.as-kv-key {{ color: {GREEN}; font-weight: 700; }}
.as-query-meta {{ text-align: center; }}
.as-query .as-stat {{ text-align: center; }}
[data-testid="stTabs"] [role="tablist"] {{ gap: 2.5rem; }}
.as-data-text {{ color: #555555; font-size: 0.9rem; line-height: 1.6; }}
.as-data-text strong {{ color: #555555; }}
.as-data-tiles {{ padding: 1.1rem 1.5rem; }}
.as-section {{ font-weight: 700; font-size: 1.12rem; margin: 2.6rem 0 0.7rem 0; }}
.as-section-first {{ margin-top: 0.8rem; }}
.as-figure-note {{ margin: 0.3rem 0 0.4rem 0; }}
.as-gap {{ height: 1.6rem; }}
.as-gap-lg {{ height: 2.4rem; }}
.as-data-tiles {{ margin: 1.4rem 0 0.4rem 0; }}
@media (max-width: 640px) {{
  .as-card {{ flex-wrap: wrap; }}
  .as-card-score {{ flex-basis: 100%; align-items: flex-start; text-align: left; }}
  .as-stats, .as-stats-4 {{ grid-template-columns: 1fr 1fr; }}
}}
</style>"""
 
 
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
 
 
def esc(text):
    """HTML-escape, and neutralise $ and : so Streamlit's markdown never turns a title
    into maths or an emoji shortcode."""
    return html.escape(str(text)).replace("$", "&#36;").replace(":", "&#58;")


def _tags(names):
    if not names:
        return ""
    return '<div class="as-tags">' + "".join(f'<span class="as-tag">{esc(n)}</span>' for n in names) + "</div>"


def query_card_html(request, response, meta, percentile):
    """The 'Your album' card as one HTML block: one element, so nothing can spill out."""
    seed = "-" if request.track_setting == "full" else str(request.seed)
    tags = _tags(meta["genre_names"]) or '<div class="as-meta">No genre labels</div>'
    tip = ("Mean cosine distance of the tracks to the album average. Varied albums give "
           "less stable results when only part of them is used.")
    stats = (
        f'<div class="as-stat"><div class="as-stat-value">{response.actual_track_count} of '
        f'{meta["track_count"]}</div><div class="as-stat-label">tracks used</div></div>'
        f'<div class="as-stat"><div class="as-stat-value">{esc(seed)}</div>'
        '<div class="as-stat-label">seed</div></div>'
        f'<div class="as-stat" title="{esc(tip)}"><div class="as-stat-value">{meta["diversity"]:.3f}</div>'
        '<div class="as-stat-label">diversity</div>'
        f'<div class="as-stat-label">more varied than {percentile:.0f}% of albums</div></div>')
    return ('<div class="as-query"><div class="as-eyebrow">Selected album</div>'
            f'<div class="as-query-title">{esc(meta["title"] or "Untitled album")}</div>'
            f'<div class="as-meta as-query-meta">Album {esc(request.query_album_id)} - Artist '
            f'{esc(format_artists(meta["artist_ids"]) or "unknown")}</div>'
            f'{tags}<div class="as-stats">{stats}</div></div>')


def result_card_html(card, genre_mode):
    """One result as a flex row: rank (centred vertically), details, score."""
    shared = (f'<div class="as-meta">Shared genres: {esc(", ".join(card["shared_genres"]))}</div>'
              if card["shared_genres"] else "")
    if genre_mode:
        genre_text = "-" if card["genre_score"] is None else f'{card["genre_score"]:.2f}'
        score = (f'<div class="as-score">{card["final_score"]:.3f}</div>'
                 f'<div class="as-score-label">final score</div>'
                 f'<div class="as-score-label">audio {card["audio_similarity"]:.3f} - genre {genre_text}</div>')
    else:
        score = (f'<div class="as-score">{card["audio_similarity"]:.3f}</div>'
                 '<div class="as-score-label">audio similarity</div>')
    return (f'<div class="as-card"><div class="as-rank">#{card["rank"]}</div>'
            f'<div class="as-card-body"><div class="as-title">{esc(card["title"])}</div>'
            f'<div class="as-meta">Album {esc(card["album_id"])} - Artist {esc(card["artists"] or "unknown")}</div>'
            f'{_tags(card["genres"])}{shared}</div>'
            f'<div class="as-card-score">{score}</div></div>')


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
    tracks_path = root / paths["prepared_dir"] / "tracks.csv"
    tracks = {row["track_id"]: row for row in read_table(tracks_path, "tracks")} if tracks_path.is_file() else {}
 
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
            "tracks": [{"track_id": tid, "label": f"Track {i + 1} · {tid}",
                        "audio_path": str(root / tracks[tid]["audio_path"]) if tid in tracks else None}
                       for i, tid in enumerate(artifacts["valid_track_ids"][album_id])],
        }
    return {
        "backend": backend,
        "artifacts": artifacts,
        "retrieval_config": retrieval_config,
        "genres": genres,
        "album_metadata": album_metadata,
        "dataset": load_dataset_info(root, paths),
        "dataset_figures": dataset_figures(album_metadata),
        "experiment_results": _with_directory(load_experiment_results(root / paths["experiment_dir"]),
                                              paths["experiment_dir"]),
    }
 
 
def _with_directory(results, shown_path):
    if results is not None:
        results["directory"] = shown_path   # project-relative, for display
    return results
 
 
def load_dataset_info(root, paths):
    """The reports each pipeline step saved; any that are missing are None."""
    def read(path):
        path = Path(path)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    embeddings_dir = Path(root) / paths["embeddings_dir"]
    return {
        "quality_report": read(Path(root) / paths["prepared_dir"] / "quality_report.json"),
        "extraction": read(embeddings_dir.parent / "manifest.json"),
        "adapted": read(embeddings_dir / "manifest.json"),
        "representation": read(Path(root) / paths["representation_dir"] / "manifest.json"),
    }


def pipeline_steps(dataset):
    """[(count, what it is, note)] from download to search index, skipping unknown steps."""
    quality = dataset.get("quality_report") or {}
    extraction = dataset.get("extraction") or {}
    representation = (dataset.get("representation") or {}).get("counts", {})
    steps = [
        (quality.get("metadata_track_count"), "Total tracks in the metadata", ""),
        (quality.get("audio_valid_track_count") or extraction.get("num_tracks"),
         "Total tracks with a readable audio file", "rest are missing or unreadable"),
        (quality.get("prepared_album_count"), "Albums with at least 3 such tracks", ""),
        (extraction.get("successful_tracks"), "Tracks turned into MERT embeddings",
         f"{extraction['failed_tracks']} failed during extraction" if extraction.get("failed_tracks") else ""),
        (representation.get("eligible_albums"), "Albums in the search index",
         f"{representation['excluded_albums']} dropped, fewer than 3 tracks left after failed extractions"
         if representation.get("excluded_albums") else ""),
    ]
    return [step for step in steps if step[0] is not None]


TRACK_BUCKETS = ((3, 3, "3"), (4, 4, "4"), (5, 5, "5"), (6, 8, "6-8"), (9, 12, "9-12"),
                 (13, 20, "13-20"), (21, None, "21+"))


def track_count_buckets(album_metadata):
    """[(label, albums)] for the tracks-per-album chart."""
    counts = [meta["track_count"] for meta in album_metadata.values()]
    return [(label, sum(1 for c in counts if c >= low and (high is None or c <= high)))
            for low, high, label in TRACK_BUCKETS]


def top_genres(album_metadata, n=10):
    """[(genre name, albums)] most common genre labels on albums, most first."""
    counts = {}
    for meta in album_metadata.values():
        for name in set(meta["genre_names"]):
            counts[name] = counts.get(name, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))[:n]


def dataset_figures(album_metadata):
    """Three PNG figures of the albums, styled like the experiment figures (same matplotlib
    setup, first series colour). Returns {name: png bytes}, or {} without matplotlib."""
    try:
        from album_similarity.evaluation import INK, INK_2, SERIES, _pyplot
        plt = _pyplot()
    except ModuleNotFoundError:
        return {}
    import io
    blue = SERIES["mean"]
    figures = {}

    def finish(fig, name):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
        figures[name] = buffer.getvalue()

    counts = [meta["track_count"] for meta in album_metadata.values()]
    if counts:
        cap = 25
        xs = list(range(min(counts), cap + 1))
        ys = [sum(1 for c in counts if (c == x if x < cap else c >= cap)) for x in xs]
        fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
        ax.bar(xs, ys, width=0.72, color=blue)
        ax.set_xticks(xs[::2], [str(x) if x < cap else f"{cap}+" for x in xs[::2]])
        ax.set_xlabel("Usable tracks on the album")
        ax.set_ylabel("Albums")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Tracks per album (median {int(np.median(counts))}, "
                     f"{sum(1 for c in counts if c >= cap)} albums with {cap} or more)", loc="left")
        finish(fig, "tracks_per_album")

    genres = top_genres(album_metadata, n=15)
    if genres:
        fig, ax = plt.subplots(figsize=(9, 0.32 * len(genres) + 0.9), layout="constrained")
        names = [name for name, _ in genres][::-1]
        values = [value for _, value in genres][::-1]
        ax.barh(names, values, height=0.65, color=blue)
        for y, value in enumerate(values):
            ax.annotate(f"{value:,}", (value, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_2)
        ax.set_xlabel("Albums carrying the genre label (an album can have several)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(values) * 1.1)
        ax.set_title(f"Most common genres (top {len(genres)})", loc="left")
        finish(fig, "top_genres")

    diversity = [meta["diversity"] for meta in album_metadata.values()]
    if len(diversity) > 1:
        median = float(np.median(diversity))
        fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
        ax.hist(diversity, bins=40, color=blue, edgecolor="white", linewidth=0.6)
        ax.axvline(median, color=INK, linewidth=1.2, linestyle="--")
        ax.annotate(f"median {median:.3f}", (median, 1), xycoords=("data", "axes fraction"),
                    xytext=(6, -12), textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlabel("Album diversity (mean cosine distance of tracks to the album average)")
        ax.set_ylabel("Albums")
        ax.grid(axis="x", visible=False)
        ax.set_title("How varied albums are", loc="left")
        finish(fig, "diversity")
    return figures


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
 
 
OPTION_DEFAULTS = {"opt_aggregation": "mean", "opt_genre_weight": None, "opt_exclude_same_artist": False}


def _init_options(st, config, runtime):
    """Initialize shared search settings before rendering their page controls."""
    if "opt_seed" not in st.session_state:
        st.session_state["opt_seed"] = int(config.get("seed", 42))
    for key, value in OPTION_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    if st.session_state["opt_genre_weight"] is None:
        st.session_state["opt_genre_weight"] = (float(runtime.get("default_genre_weight", 0.5))
                                                if runtime.get("genre_available") else 0.0)


def options_summary(setting, state):
    parts = [state["opt_aggregation"]]
    if setting != "full":
        parts.append(f"seed {state['opt_seed']}")
    if state["opt_genre_weight"]:
        parts.append(f"genre weight {state['opt_genre_weight']:.2f}")
    if state["opt_exclude_same_artist"]:
        parts.append("same artist hidden")
    return " - ".join(parts)


def render_query_controls(album_metadata, config):
    """Render the search (name first, then genre tags with Random) and the track-count
    control; return a RetrievalRequest, or None until an album is chosen."""
    st = _st()
    runtime = config.get("runtime", {})
    genre_rows = runtime.get("genres", [])
    tree = genre_tree(genre_rows)
    options = genre_options(album_metadata, genre_rows)
    option_label = {genre_id: f"{name} ({count})" for genre_id, name, count in options}
    state = st.session_state
    _init_options(st, config, runtime)

    # Drop stored tags that are no longer offered: Streamlit rejects widget values
    # outside the options, and the summary line needs their names.
    if "genre_tags" in state:
        state["genre_tags"] = [g for g in state["genre_tags"] if g in option_label]
    if state.get("query_album") is not None and state["query_album"] not in album_metadata:
        state["query_album"] = None

    def album_genre_tags(album_id):
        return [g for g in album_metadata[album_id]["genre_ids"] if g in option_label]

    def on_album_change():
        if state.get("query_album") is not None:
            state["genre_tags"] = album_genre_tags(state["query_album"])
            state["genre_tags_from_album"] = True

    def on_tags_change():
        state["genre_tags_from_album"] = False

    def pick_random():
        pool = filter_albums(album_metadata, state.get("genre_tags", []), tree)
        if pool:
            state["query_album"] = random.choice(pool)
            on_album_change()

    # Tags copied from the selected album only steer Random; tags picked by hand also
    # narrow the search, so typing another album's name never comes up empty.
    tags = state.get("genre_tags", [])
    tags_narrow_search = bool(tags) and not state.get("genre_tags_from_album", False)
    searchable = filter_albums(album_metadata, tags if tags_narrow_search else [], tree)
    current = state.get("query_album")
    shown = searchable if current is None or current in searchable else [current] + searchable

    first_load = {} if "query_album" in state else {"index": None}
    st.selectbox("Search", shown, key="query_album", on_change=on_album_change, **first_load,
                 format_func=lambda a: album_label(a, album_metadata[a]),
                 placeholder="Search albums by name or genre", label_visibility="collapsed")

    tags_col, random_col = st.columns([5, 1])
    with tags_col:
        selected_genres = st.multiselect(
            "Genre tags", [genre_id for genre_id, _, _ in options], key="genre_tags",
            on_change=on_tags_change, format_func=lambda g: option_label.get(g, g),
            placeholder="Filter by genre tags (optional)", label_visibility="collapsed")
    pool = filter_albums(album_metadata, selected_genres, tree)
    with random_col:
        st.button("Random", on_click=pick_random, disabled=not pool, use_container_width=True,
                  help="Pick a random album with any of the genre tags shown.")
    if selected_genres:
        names = ", ".join(option_label[g].rsplit(" (", 1)[0] for g in selected_genres)
        source = "this album's genres" if state.get("genre_tags_from_album") else "your tags"
        note = f"Random picks from {len(pool)} albums tagged {names} ({source})"
    else:
        note = f"{len(pool)} albums"
    st.markdown(f'<div class="as-muted as-pool-note">{esc(note)}</div>', unsafe_allow_html=True)

    album_id = state.get("query_album")
    if album_id is None:
        return None
    track_count = album_metadata[album_id]["track_count"]
    allowed = available_settings(track_count)
    if state.get("track_setting") not in allowed:
        state["track_setting"] = "full"

    st.markdown("**How many tracks should be used?**")
    setting = st.radio("How many tracks should be used?", allowed, key="track_setting",
                       index=allowed.index(state["track_setting"]), horizontal=True,
                       format_func=SETTING_LABELS.get, label_visibility="collapsed")
    with st.container():
        render_search_options(album_id, setting, runtime)
    note = f"{setting_caption(setting, track_count)} - {options_summary(setting, state)}"
    if "five" not in allowed:
        note += " - 5 tracks needs an album with at least 5"
    st.caption(note)

    genre_available = runtime.get("genre_available", False)
    return RetrievalRequest(
        query_album_id=album_id, aggregation=state["opt_aggregation"], track_setting=setting,
        seed=int(state["opt_seed"]),
        genre_weight=float(state["opt_genre_weight"] if genre_available else 0.0),
        top_k=int(config.get("top_k", 5)), exclude_same_artist=bool(state["opt_exclude_same_artist"]))


def render_search_options(album_id, setting, runtime):
    """Render search settings and Surprise controls directly on the page.

    Args:
        album_id: Current query album ID.
        setting: Selected track-count setting, used to disable an unused seed.
        runtime: Backend availability, default weight and Surprise configuration.

    Returns:
        None. Updates shared settings and records a clicked Surprise strategy.
    """
    st = _st()
    state = st.session_state
    genre_available = runtime.get("genre_available", False)
    st.markdown("**Search settings**")
    left, right = st.columns(2)
    with left:
        seed = st.number_input("Sampling seed", min_value=0, value=int(state["opt_seed"]), step=1,
                               key="dlg_seed", disabled=setting == "full",
                               help="Which tracks get picked. Same seed, same tracks. "
                                    "Not used for the full album.")
        aggregation = st.radio("Album vector", ("mean", "medoid"), horizontal=True, key="dlg_aggregation",
                               index=("mean", "medoid").index(state["opt_aggregation"]),
                               format_func=str.capitalize,
                               help="Mean averages the tracks; medoid uses the most typical single track.")
    with right:
        weight = st.slider("Genre weight", 0.0, 1.0, float(state["opt_genre_weight"]), 0.05,
                           key="dlg_genre_weight", disabled=not genre_available,
                           help="0 = sound only, 1 = genre labels only.")
        exclude = st.checkbox("Hide albums by the same artist", value=bool(state["opt_exclude_same_artist"]),
                              key="dlg_exclude_same_artist")
    if not genre_available:
        st.caption("Genre weighting not yet implemented.")
    state.update(opt_seed=int(seed), opt_aggregation=aggregation,
                 opt_genre_weight=float(weight), opt_exclude_same_artist=bool(exclude))

    st.divider()
    strategy = render_surprise_controls({"runtime": runtime})
    if strategy:
        state["surprise_run"] = {"album_id": album_id, "strategy": strategy}


def render_query_details(request, response, album_metadata):
    """Display the query album, actual tracks, seed, diversity, and missing-label warnings;
    update the page and return None."""
    st = _st()
    meta = album_metadata[request.query_album_id]
    percentile = diversity_percentile(meta["diversity"], [m["diversity"] for m in album_metadata.values()])
    st.markdown(query_card_html(request, response, meta, percentile), unsafe_allow_html=True)
    with st.expander(f"Track IDs used ({response.actual_track_count})"):
        st.write(", ".join(response.selected_track_ids))
    if not meta["has_genres"]:
        st.warning("This album has no genre labels, so its genre score is unavailable.")
    for warning in response.warnings:
        st.warning(warning)


def render_album_row(markup, album_id, album_metadata, key_prefix="result"):
    """Display compact album details beside a track selector and native audio player.

    Args:
        markup: Existing escaped album-card HTML.
        album_id: Local album ID used to look up its playable tracks.
        album_metadata: Album records containing track IDs, labels and audio paths.
        key_prefix: Widget namespace separating Top-K and Surprise track selections.

    Returns:
        None. Displays an unavailable message when the selected audio is missing.
    """
    st = _st()
    details, preview = st.columns([3, 2], gap="medium")
    with details:
        st.markdown(markup, unsafe_allow_html=True)
    with preview:
        tracks = {track["track_id"]: track for track in album_metadata.get(album_id, {}).get("tracks", [])}
        if not tracks:
            st.caption("No tracks available for preview.")
            return
        key = f"{key_prefix}_track_{album_id}"
        if key in st.session_state and st.session_state[key] not in tracks:
            del st.session_state[key]
        selected = st.selectbox("Preview track", list(tracks), key=key,
                                format_func=lambda tid: tracks[tid]["label"])
        audio_path = tracks[selected].get("audio_path")
        if audio_path and Path(audio_path).is_file():
            st.audio(str(audio_path), format=mimetypes.guess_type(str(audio_path))[0] or "audio/wav")
        else:
            st.caption("Audio is unavailable for this track.")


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
        render_album_row(result_card_html(card, genre_mode), card["album_id"], album_metadata)


def render_surprise_controls(config):
    """Explain both strategies and return the explicitly selected strategy after a click.

    Args:
        config: Runtime settings with backend availability and Surprise thresholds.

    Returns:
        surprise_a or surprise_b after a click, otherwise None.
    """
    st = _st()
    runtime = config.get("runtime", {})
    thresholds = runtime.get("surprise_config", {})
    high, low = thresholds.get("high_percentile", 80), thresholds.get("low_percentile", 30)
    st.markdown("**Surprise me**")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{STRATEGY_LABELS['surprise_a']}**")
        st.caption(f"Stay in a familiar genre, but explore a different sound. Genre similarity must be at or above "
                   f"the {high}th percentile and audio similarity at or below the {low}th percentile. "
                   "Eligible albums are ranked by genre score minus audio score.")
    with right:
        st.markdown(f"**{STRATEGY_LABELS['surprise_b']}**")
        st.caption(f"Find a familiar sound across genre boundaries. Audio similarity must be at or above "
                   f"the {high}th percentile and genre similarity at or below the {low}th percentile. "
                   "Eligible albums are ranked by audio score minus genre score.")
    st.caption("Percentiles are relative to this query's eligible albums. Missing genre labels are excluded, "
               "and the score difference must be positive. No qualifying album means no Surprise pick.")
    if not runtime.get("surprise_available", False):
        st.caption("Surprise requires the audio-and-genre retrieval backend.")
        return None
    default = runtime.get("default_strategy")
    options = list(STRATEGY_LABELS)
    choice, action = st.columns([3, 1])
    with choice:
        strategy = st.radio("Strategy", options, horizontal=True, key="dlg_surprise_strategy",
                            format_func=STRATEGY_LABELS.get,
                            index=options.index(default) if default in options else None)
    with action:
        clicked = st.button("Surprise me", disabled=strategy is None, use_container_width=True)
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
    score = "" if pick.surprise_score is None else (
        f'<div class="as-card-score"><div class="as-score">{pick.surprise_score:.3f}</div>'
        '<div class="as-score-label">surprise score</div></div>')
    markup = (
        '<div class="as-card as-card-surprise"><div class="as-card-body">'
        f'<div class="as-title">{esc(meta.get("title") or "Untitled album")}</div>'
        f'<div class="as-meta">Album {esc(pick.album_id)}</div>'
        f'{_tags(meta.get("genre_names", []))}'
        f'<div class="as-meta as-explain">{esc(surprise_explanation(pick))}</div>'
        f'</div>{score}</div>')
    render_album_row(markup, pick.album_id, album_metadata, key_prefix="surprise")


def section_title(text, first=False):
    """Heading with generous space above it, so sections don't run together."""
    _st().markdown(f'<div class="as-section{" as-section-first" if first else ""}">{esc(text)}</div>',
                   unsafe_allow_html=True)


def render_data_overview(data):
    """The Data tab: what the dataset is and what the pipeline kept from it."""
    st = _st()
    album_metadata = data["album_metadata"]
    dataset = data.get("dataset") or {}
    extraction = dataset.get("extraction") or {}
    adapted = dataset.get("adapted") or {}
    quality = dataset.get("quality_report") or {}
    representation = dataset.get("representation") or {}

    section_title("FMA Dataset", first=True)
    st.markdown(
        '<div class="as-data-text">This project uses the <strong>medium subset of the Free Music '
        "Archive (FMA)</strong>, an open research dataset of Creative Commons-licensed music: 25,000 "
        "clips of 30 seconds, taken from the middle of each track, covering 16 top-level genres. "
        "Every track belongs to an album, and the search works on whole albums rather than single "
        "tracks.</div>", unsafe_allow_html=True)

    artists = {a for meta in album_metadata.values() for a in meta["artist_ids"]}
    genres_used = {g for meta in album_metadata.values() for g in meta["genre_ids"]}
    tracks_used = adapted.get("retained_track_count") or sum(m["track_count"] for m in album_metadata.values())
    vocabulary = quality.get("genre_vocabulary_count")
    tiles = [(f"{len(album_metadata):,}", "albums"), (f"{tracks_used:,}", "tracks"),
             (f"{len(artists):,}", "artists"),
             (f"{len(genres_used):,}", f"genres (of {vocabulary})" if vocabulary else "genres")]
    st.markdown('<div class="as-query as-data-tiles"><div class="as-stats as-stats-4">' + "".join(
        f'<div class="as-stat"><div class="as-stat-value">{esc(v)}</div>'
        f'<div class="as-stat-label">{esc(label)}</div></div>' for v, label in tiles) + "</div></div>",
        unsafe_allow_html=True)

    steps = pipeline_steps(dataset)
    if steps:
        section_title("Dataset Details")
        st.markdown('<div class="as-steps as-data-text">' + "".join(
            f'<div class="as-step"><div class="as-step-count">{count:,}</div><div>{esc(what)}'
            + (f'<div class="as-meta">{esc(note)}</div>' if note else "") + "</div></div>"
            for count, what, note in steps) + "</div>", unsafe_allow_html=True)

    if extraction:
        section_title("Audio features")
        hours = extraction.get("extraction_time_seconds")
        shape = adapted.get("embedding_shape") or extraction.get("embedding_shape") or []
        sample_rate = extraction.get("sample_rate")
        rows = [
            ("Model", f"{extraction.get('model_name', '-')} (pretrained, not fine-tuned)"),
            ("Input", f"whole 30s clip, mono, {sample_rate:,} Hz" if isinstance(sample_rate, int)
             else "whole 30 s clip, mono"),
            ("Per track", f"{shape[-1] if shape else '-'} embeddings: the last layer, averaged over time"),
            ("Per album", "mean of its track vectors, or its most representative track (medoid)"),
        ]
        if hours:
            rows.append(("Extraction time", f"about {hours / 3600:.1f} hours for all tracks"))
        st.markdown('<div class="as-kv as-data-text">' + "".join(
            f'<div class="as-kv-key">{esc(k)}</div><div>{esc(v)}</div>' for k, v in rows) + "</div>",
            unsafe_allow_html=True)

    figures = data.get("dataset_figures") or {}
    diversity = representation.get("diversity_summary")
    captions = {
        "tracks_per_album": ("Albums", "Most albums are shorter, every album needs at least 3 usable "
                             "tracks to be included, and only a few have 20 or more."),
        "top_genres": ("Genres", "Genre labels are derived from FMA and are reused for genre similarity and "
                       "Surprise-Me."),
        "diversity": ("Diversity", "Diversity is the average distance of an album's tracks from the "
                      "album's average sound. Values are small because MERT gives most tracks fairly "
                      "similar vectors; what matters is how albums compare with each other."
                      + (f" Range {diversity['min']:.3f} to {diversity['max']:.3f}." if diversity else "")),
    }
    if figures:
        for name, (title, caption) in captions.items():
            if name in figures:
                section_title(title)
                st.image(figures[name])
                st.markdown(f'<div class="as-data-text as-figure-note">{esc(caption)}</div>',
                            unsafe_allow_html=True)
    else:
        section_title("Figures")
        st.info('Figures need matplotlib: python -m pip install -e ".[analysis]"')

    st.markdown('<div class="as-gap-lg"></div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Source: M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson, \"FMA: A Dataset for "
               "Music Analysis\", ISMIR 2017. Data and code: https://github.com/mdeff/fma. "
               "Each track keeps the Creative Commons license chosen by its artist.")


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
                st.markdown('<div class="as-gap"></div>', unsafe_allow_html=True)
                st.image(figures[name], caption=caption)
                shown = True
        return shown
 
    rq1, rq2, rq3, surprise = st.tabs(["Partial albums", "Diversity",
                                       "Genre weight", "Surprise-Me!"])
    with rq1:
        overlap = summary_pivot(experiment_results["summary"], "stability", "top5_overlap")
        if overlap:
            st.markdown(markdown_table(
                [{"tracks used": SETTING_LABELS.get(s, s), **{a: f"{v:.3f}" for a, v in vals.items()}}
                 for s, vals in sorted(overlap.items(), key=lambda kv: SETTINGS.index(kv[0]))]))
            st.caption("Mean top-5 overlap with the full-album result (1.000 = identical).")
            st.markdown('<div class="as-gap"></div>', unsafe_allow_html=True)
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
            st.markdown('<div class="as-gap"></div>', unsafe_allow_html=True)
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
        "surprise_config": surprise_cfg,
    })
 
    search_tab, apple_tab, results_tab, data_tab = st.tabs(["Search", "Apple Music", "Experiment Results", "Data"])
    with search_tab:
        st.markdown('<div class="as-hero"><h1>Album Similarity</h1>'
                    f'<p>{len(data["album_metadata"])} albums - {html.escape(backend.name)}</p></div>', unsafe_allow_html=True)
        request = render_query_controls(data["album_metadata"], runtime_config)
        if request is not None:
            try:
                response = backend.retrieve(request, data["artifacts"], data["retrieval_config"])
            except (ValueError, NotImplementedError) as exc:
                st.error(f"Retrieval failed: {exc}")
                response = None
            if response is not None:
                render_query_details(request, response, data["album_metadata"])
                st.markdown(f"#### Top {request.top_k} similar albums")
                render_results(response, data["album_metadata"])
            surprise = st.session_state.get("surprise_run")
            if surprise and surprise["album_id"] != request.query_album_id:
                st.session_state["surprise_run"] = surprise = None
            if surprise:
                head, clear = st.columns([5, 1])
                head.markdown(f"#### Surprise pick ({STRATEGY_LABELS[surprise['strategy']]})")
                if clear.button("Clear", use_container_width=True):
                    st.session_state["surprise_run"] = None
                    st.rerun()
                surprise_request = RetrievalRequest(
                    query_album_id=request.query_album_id, aggregation=request.aggregation,
                    track_setting=request.track_setting, seed=request.seed,
                    genre_weight=request.genre_weight, top_k=1,
                    exclude_same_artist=request.exclude_same_artist, mode=surprise["strategy"])
                try:
                    render_surprise_result(backend.retrieve(surprise_request, data["artifacts"],
                                                            data["retrieval_config"]), data["album_metadata"])
                except (ValueError, NotImplementedError) as exc:
                    st.error(f"Surprise failed: {exc}")
    with data_tab:
        render_data_overview(data)
    with results_tab:
        render_experiment_summary(data["experiment_results"])
    with apple_tab:
        from album_similarity.ui_apple import render_apple_tab
        render_apple_tab(data, config, project_root)
    return None
 
 
def launch(config, project_root, config_path=None):
    """Explicitly launch Streamlit to execute this file via build_app; use the internal
    --render branch to prevent repeated launches and return None.
 
    Runs from the project root so Streamlit picks up .streamlit/config.toml (theme, font).
    """
    import importlib.util
    if importlib.util.find_spec("streamlit") is None:
        raise SystemExit('Streamlit is not installed. Run: python -m pip install -e ".[ui]"')
    from importlib.metadata import version
    if tuple(int(part) for part in version("streamlit").split(".")[:2]) < (1, 28):
        raise SystemExit('Streamlit >= 1.28 is required. Run: python -m pip install "streamlit>=1.28"')
    root = Path(project_root)
    with TemporaryDirectory(prefix="album-ui-") as temporary:
        if config_path is None:
            config_path = Path(temporary) / "ui.yaml"
            runtime_config = dict(config, project_root=str(root.resolve()))
            config_path.write_text(json.dumps(runtime_config), encoding="utf-8")
        command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
                   "--", "--config", str(Path(config_path).resolve()), "--render"]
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