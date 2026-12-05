"""Apple Music as a query source in the Search tab: pick an album on Apple Music, embed its
30 s previews with MERT and find the most similar FMA albums.

Everything after the lookup goes through the query pipeline's own functions
(load_album_input, prepare_track_embeddings, build_external_query) and retrieval.retrieve,
exactly like `python -m album_similarity.query_pipeline` with the apple_music adapter, so
this module adds no scoring of its own; ui.render_search shows the results. Embeddings are
cached by preview content, so a second look at the same album skips MERT.

Plain helpers (no Streamlit) come first so they are unit-tested directly.
"""
import importlib.util
import json
import sys
from pathlib import Path

from album_similarity import apple_music
from album_similarity.contracts import RetrievalRequest
from album_similarity.utils import load_config

QUERY_PIPELINE_CONFIG = "configs/query_pipeline.yaml"
AUDIO_PACKAGES = ("torch", "transformers", "librosa")


# --- plain helpers (no Streamlit) ---------------------------------------------------

def load_query_settings(config, project_root):
    """configs/query_pipeline.yaml: embedding profile path, cache_dir, genre_mapping."""
    path = config.get("apple_music", {}).get("query_pipeline_config", QUERY_PIPELINE_CONFIG)
    settings, _ = load_config(Path(project_root) / path, "query_pipeline")
    return settings


def missing_audio_packages():
    """Audio packages MertEncoder needs that this Python environment doesn't have."""
    return [name for name in AUDIO_PACKAGES if importlib.util.find_spec(name) is None]


def local_genre_names(genre_rows):
    """{lowercased FMA genre name: [genre_id, ...]}, as query_pipeline.run_pipeline builds it."""
    names = {}
    for row in genre_rows:
        names.setdefault(row["name"].casefold(), []).append(row["genre_id"])
    return names


def album_option_label(record):
    year = f" ({record['release_date'][:4]})" if record.get("release_date") else ""
    tracks = f" · {record['track_count']} tracks" if record.get("track_count") else ""
    return f"{record['artist']} – {record['title']}{year}{tracks}"


def embed_album(payload, project_root, profile, settings, encoder):
    """Normalize the Apple payload and embed its previews.

    Returns:
        (album, track_ids, [T,D] vectors, statuses, warnings) from the pipeline's
        load_album_input and prepare_track_embeddings.
    """
    from album_similarity.query_pipeline import load_album_input, prepare_track_embeddings
    root = Path(project_root)
    album, base = load_album_input({"source": apple_music.SOURCE}, root,
                                   providers={apple_music.SOURCE: lambda _config, _root: payload})
    ids, vectors, statuses, _, warnings = prepare_track_embeddings(
        album, base, profile, root / settings["paths"]["cache_dir"], encoder,
        bool(settings.get("fail_on_track_error", False)))
    return album, ids, vectors, statuses, warnings


def build_query(embedded, request, artifacts, profile, settings, genre_rows):
    """The QueryRepresentation for one set of track settings (pipeline's build_external_query)."""
    from album_similarity.query_pipeline import build_external_query
    query_settings = dict(settings, local_genre_names=local_genre_names(genre_rows))
    return build_external_query(embedded["album"], embedded["ids"], embedded["vectors"], request,
                                dict(artifacts, embedding_profile=profile), profile, query_settings,
                                embedded["warnings"])


def search_fma(embedded, request, artifacts, profile, settings, genre_rows, retrieval_config):
    """Build the query vector for the chosen settings and rank the FMA albums.

    Returns:
        (QueryRepresentation, RetrievalResponse).
    """
    from album_similarity.retrieval import retrieve
    query = build_query(embedded, request, artifacts, profile, settings, genre_rows)
    return query, retrieve(request, dict(artifacts, embedding_profile=profile), retrieval_config,
                           query_representation=query)


def mapped_genres(fma_names, genre_rows):
    """(genre IDs, FMA names) of the translated names that genres.csv has."""
    by_name = local_genre_names(genre_rows)
    ids, names = [], []
    for name in fma_names:
        for genre_id in by_name.get(name.casefold(), []):
            if genre_id not in ids:
                ids.append(genre_id)
                names.append(name)
    return ids, names


def apple_card_meta(info, embedded, genre_names):
    """Query-card fields for an Apple Music album, in the FMA card's format."""
    from album_similarity.representation import compute_diversity
    album = info["album"]
    return {
        "eyebrow": "Selected album - Apple Music",
        "title": album["title"],
        "album_text": f"Apple Music {album['album_id']}",
        "artist_text": album["artist"] or "unknown",
        "genre_names": list(genre_names),
        "track_count": len(embedded["ids"]),
        "diversity": float(compute_diversity(embedded["vectors"])),
        "has_genres": bool(genre_names),
        "no_genre_note": (f"Apple's genre '{album['genre'] or 'none'}' has no FMA match, so the genre "
                          "score is unavailable and ranking uses sound only. Add it to "
                          "configs/apple_genres.yaml to change that."),
    }


def apple_track_options(info, embedded, query_vector, used=()):
    """Player choices for the Apple album: its previews, closest to the query vector first."""
    from album_similarity.ui import ranked_tracks, track_options
    previews = {t["track_id"]: {"label": f"{t['number']}. {t['title']}", "source": t["preview_url"]}
                for t in info["tracks"] if t["preview_url"]}
    used = {str(u).rsplit(":track:", 1)[-1] for u in used}
    if query_vector is None or not embedded["ids"]:
        return track_options(previews, None, used)
    return track_options(previews, ranked_tracks(embedded["ids"], embedded["vectors"], query_vector), used)


# --- Streamlit ----------------------------------------------------------------------

APPLE_HELP = {
    "find": "Look up the pasted link, or search Apple Music for the text. The small box is the "
            "two-letter Apple Music storefront (us, nl, de, ...); a pasted link uses its own.",
    "embed": "Downloads the album's 30-second previews and runs MERT on them; the first run also loads "
             "the model. Embeddings are cached, so this album never needs MERT again.",
}


def _reset_album(state):
    for key in ("am_info", "am_track_setting"):
        state.pop(key, None)


def _find(st, state, lookup, search):
    """Handle the Find button: a link or ID looks the album up, other text searches."""
    text = (state.get("am_query") or "").strip()
    country = (state.get("am_country") or apple_music.DEFAULT_COUNTRY).strip().lower()
    state["am_results"] = []
    state.pop("am_pick", None)
    if not text:
        return
    parsed = apple_music.parse_album_link(text)
    try:
        if parsed:
            album_id, link_country = parsed
            state["am_lookup"] = (album_id, link_country or country)
            _reset_album(state)
            return
        state["am_results"] = search(text, country)
        state["am_results_country"] = country
        state.pop("am_lookup", None)
        _reset_album(state)
        if not state["am_results"]:
            st.info(f"No albums found for '{text}' in the '{country}' storefront.")
    except (OSError, ValueError) as exc:
        st.error(f"Apple Music search failed: {exc}")


def render_apple_query(data, config, project_root, encoder=None, lookup=None, search=None,
                       fetch=None, convert=None):
    """Apple Music input for the Search tab: find the album, embed its previews, then render
    the shared settings. Returns the query dict ui.render_search takes, or None.

    encoder, lookup, search, fetch and convert replace MERT and the network in tests.
    """
    from album_similarity.retrieval import retrieve
    from album_similarity.ui import _st, esc, render_settings
    st = _st()
    state = st.session_state
    lookup = lookup or apple_music.lookup_album
    search = search or apple_music.search_albums
    fetch = fetch or apple_music.download
    convert = convert or apple_music.to_wav
    root = Path(project_root)
    apple_config = config.get("apple_music", {})

    if not data["backend"].supports_genre_and_surprise:
        st.info("Outside albums need the shared retrieval backend (album_similarity/retrieval.py); "
                "the audio-only baseline can only search FMA albums.")
        return None
    try:
        settings = load_query_settings(config, root)
        from album_similarity.query_pipeline import resolve_embedding_profile
        profile = resolve_embedding_profile(data["artifacts"], settings, root)
    except (OSError, ValueError) as exc:
        st.warning(f"Can't embed outside audio yet: {exc}")
        st.caption("The query pipeline needs the library's embedding profile, a JSON file at "
                   "paths.embedding_profile in configs/query_pipeline.yaml "
                   "(see docs/query_pipeline_and_ui.md, section Apple Music).")
        return None

    state.setdefault("am_country", apple_config.get("country", apple_music.DEFAULT_COUNTRY))
    query_col, country_col, find_col = st.columns([6, 1, 1], vertical_alignment="bottom")
    with query_col:
        st.text_input("Apple Music album", key="am_query", label_visibility="collapsed",
                      placeholder="Paste an Apple Music album link, or type artist and album")
    with country_col:
        st.text_input("Store", key="am_country", max_chars=2, label_visibility="collapsed",
                      placeholder="us")
    with find_col:
        clicked = st.button("Find", key="am_find", use_container_width=True, help=APPLE_HELP["find"])
    if clicked:
        _find(st, state, lookup, search)

    results = state.get("am_results") or []
    if results:
        by_id = {r["album_id"]: r for r in results}
        picked = st.selectbox("Search results", list(by_id), key="am_pick", index=None,
                              format_func=lambda a: album_option_label(by_id[a]), label_visibility="collapsed",
                              placeholder=f"{len(results)} albums found on Apple Music - pick one")
        if picked and state.get("am_lookup") != (picked, state.get("am_results_country")):
            state["am_lookup"] = (picked, state.get("am_results_country", apple_music.DEFAULT_COUNTRY))
            _reset_album(state)

    target = state.get("am_lookup")
    if not target:
        return None
    album_id, country = target
    info = state.get("am_info")
    if info is None or info["album"]["album_id"] != album_id:
        try:
            info = state["am_info"] = lookup(album_id, country)
        except (OSError, ValueError) as exc:
            st.error(f"Apple Music lookup failed: {exc}")
            return None
    album, tracks = info["album"], info["tracks"]
    with_preview = [t for t in tracks if t["preview_url"]]
    genre_map = apple_music.load_genre_map(root / apple_config.get("genre_map", apple_music.DEFAULT_GENRE_MAP))
    fma_names = apple_music.translate_genre(album["genre"], genre_map)
    genre_ids, genre_names = mapped_genres(fma_names, data["genres"])

    art_col, info_col = st.columns([1, 6], vertical_alignment="center")
    with art_col:
        if album["artwork_url"]:
            st.image(album["artwork_url"], width=96)
    with info_col:
        year = f" ({album['release_date'][:4]})" if album["release_date"] else ""
        genre_line = (f"Apple genre {album['genre'] or 'none'} -> FMA {', '.join(genre_names)}" if genre_names
                      else f"Apple genre {album['genre'] or 'none'} -> no FMA match")
        link = (f' - <a href="{esc(album["url"])}" target="_blank">open in Apple Music</a>'
                if album["url"] else "")
        st.markdown(f'<div class="as-title">{esc(album["title"])}{esc(year)}</div>'
                    f'<div class="as-meta">{esc(album["artist"])} - {len(tracks)} songs, '
                    f'{len(with_preview)} with a preview - {esc(genre_line)}{link}</div>',
                    unsafe_allow_html=True)
    if not with_preview:
        st.warning("Apple has no previews for this album in this storefront, so it can't be embedded. "
                   "Try another storefront.")
        return None

    cache_key = f"{country}:{album_id}"
    embedded_all = state.setdefault("am_embedded", {})
    embedded = embedded_all.get(cache_key)
    if embedded is None:
        if not st.button(f"Embed {len(with_preview)} previews", key="am_embed", type="primary",
                         help=APPLE_HELP["embed"]):
            return None
        if encoder is None:
            encoder = _load_encoder(st, profile)
            if encoder is None:
                return None
        directory = apple_music.preview_dir_for(root, apple_config, country, album_id)
        bar = st.progress(0.0, text="Downloading previews...")
        progress = (lambda done, total, title: bar.progress(done / total, text=f"Downloading {title}")
                    ) if bar is not None else None
        files, download_warnings = apple_music.fetch_previews(tracks, directory, fetch, convert, progress)
        payload = apple_music.album_payload(info, country, files, directory, fma_names)
        try:
            with st.spinner("Embedding previews with MERT..."):
                album_q, ids, vectors, statuses, warnings = embed_album(payload, root, profile, settings, encoder)
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Embedding failed: {exc}")
            for warning in download_warnings:
                st.caption(warning)
            return None
        if bar is not None:
            bar.empty()
        embedded = embedded_all[cache_key] = {
            "album": album_q, "ids": ids, "vectors": vectors, "statuses": statuses,
            "warnings": download_warnings + warnings}

    query_id = f"{apple_music.SOURCE}:{album_id}"
    request = RetrievalRequest(query_album_id=query_id, top_k=int(config.get("top_k", 5)),
                               **render_settings(config, len(embedded["ids"]), "am_track_setting", query_id,
                                                 allow_artist=False))
    artifacts = dict(data["artifacts"], embedding_profile=profile)
    built = {}

    def query_for(req):
        key = (req.aggregation, req.track_setting, req.seed)
        if key not in built:
            built[key] = build_query(embedded, req, data["artifacts"], profile, settings, data["genres"])
        return built[key]

    return {
        "request": request,
        "run": lambda req: retrieve(req, artifacts, data["retrieval_config"], query_representation=query_for(req)),
        "vector": lambda req: query_for(req).embedding,
        "meta": apple_card_meta(info, embedded, genre_names),
        "query_options": lambda vector, used: apple_track_options(info, embedded, vector, used),
    }



def _load_encoder(st, profile):
    """The cached MertEncoder with its model loaded, or None after showing one error."""
    missing = missing_audio_packages()
    if missing:
        st.error(f"Embedding needs {', '.join(missing)}, which the Python running this app doesn't have "
                 f"({sys.executable}). Stop the app, install them into that environment with "
                 '`python -m pip install -e ".[audio]"` (or `uv sync --extra audio --extra ui --extra analysis`), '
                 "then start it again.")
        return None
    encoder = _cached_encoder(st, profile)
    try:
        with st.spinner("Loading MERT (the first run downloads about 400 MB)..."):
            encoder._load()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        cause = f" Cause: {exc.__cause__}" if exc.__cause__ else ""
        st.error(f"Could not load MERT: {exc}.{cause}")
        return None
    return encoder


def _cached_encoder(st, profile):
    """One MertEncoder per profile for the whole server; the model loads on first use."""
    @st.cache_resource(show_spinner=False)
    def encoder(profile_json):
        from album_similarity.query_audio import MertEncoder
        return MertEncoder(json.loads(profile_json))
    return encoder(json.dumps(profile, sort_keys=True))