"""The Apple Music tab: pick an album on Apple Music, embed its 30 s previews with MERT and
find the most similar FMA albums.

Everything after the lookup goes through the query pipeline's own functions
(load_album_input, prepare_track_embeddings, build_external_query) and retrieval.retrieve,
exactly like `python -m album_similarity.query_pipeline` with the apple_music adapter, so
the tab adds no scoring of its own. Embeddings are cached by preview content, so a second
look at the same album skips MERT.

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


def search_fma(embedded, request, artifacts, profile, settings, genre_rows, retrieval_config):
    """Build the query vector for the chosen settings and rank the FMA albums.

    Returns:
        (QueryRepresentation, RetrievalResponse).
    """
    from album_similarity.query_pipeline import build_external_query
    from album_similarity.retrieval import retrieve
    artifacts = dict(artifacts, embedding_profile=profile)
    query_settings = dict(settings, local_genre_names=local_genre_names(genre_rows))
    query = build_external_query(embedded["album"], embedded["ids"], embedded["vectors"], request,
                                 artifacts, profile, query_settings, embedded["warnings"])
    return query, retrieve(request, artifacts, retrieval_config, query_representation=query)


def apple_query_card_html(info, query, response, percentile, genre_names):
    """The 'Your album' card for an Apple Music album, in the Search tab's style."""
    from album_similarity.ui import _tags, esc
    album = info["album"]
    seed = "-" if query.track_setting == "full" else str(query.seed)
    fma = (_tags(genre_names) if genre_names
           else '<div class="as-meta">No matching FMA genre, so ranking uses sound only</div>')
    stats = (
        f'<div class="as-stat"><div class="as-stat-value">{response.actual_track_count} of '
        f'{query.metadata["declared_track_count"]}</div><div class="as-stat-label">tracks used</div>'
        f'<div class="as-stat-label">{query.metadata["usable_track_count"]} with a preview</div></div>'
        f'<div class="as-stat"><div class="as-stat-value">{esc(seed)}</div>'
        '<div class="as-stat-label">seed</div></div>'
        f'<div class="as-stat"><div class="as-stat-value">{response.diversity:.3f}</div>'
        '<div class="as-stat-label">diversity</div>'
        f'<div class="as-stat-label">more varied than {percentile:.0f}% of FMA albums</div></div>')
    return ('<div class="as-query"><div class="as-eyebrow">Apple Music album</div>'
            f'<div class="as-query-title">{esc(album["title"] or "Untitled album")}</div>'
            f'<div class="as-meta as-query-meta">{esc(album["artist"] or "Unknown artist")} - '
            f'Apple genre {esc(album["genre"] or "none")}</div>'
            f'{fma}<div class="as-stats">{stats}</div></div>')


# --- Streamlit ----------------------------------------------------------------------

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


def render_apple_tab(data, config, project_root, encoder=None, lookup=None, search=None,
                     fetch=None, convert=None):
    """Render the tab. encoder, lookup, search, fetch and convert replace the real MERT
    model and network calls in tests."""
    from album_similarity.ui import (SETTING_LABELS, _st, available_settings, diversity_percentile,
                                     esc, render_album_row, result_card_html, result_cards)
    st = _st()
    state = st.session_state
    lookup = lookup or apple_music.lookup_album
    search = search or apple_music.search_albums
    fetch = fetch or apple_music.download
    convert = convert or apple_music.to_wav
    root = Path(project_root)
    apple_config = config.get("apple_music", {})

    st.markdown('<div class="as-muted">Paste an Apple Music album link, or search by artist and '
                'album. Its 30-second previews go through the same MERT pipeline as the FMA clips, '
                'and the album is compared with every FMA album. Nothing is added to the library.</div>',
                unsafe_allow_html=True)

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
    query_col, country_col, find_col = st.columns([6, 1, 1])
    with query_col:
        st.text_input("Apple Music album", key="am_query", label_visibility="collapsed",
                      placeholder="music.apple.com/... link, or artist and album name")
    with country_col:
        st.text_input("Store", key="am_country", max_chars=2, label_visibility="collapsed",
                      help="Two-letter Apple Music storefront, e.g. us, nl, de.")
    with find_col:
        clicked = st.button("Find", key="am_find", use_container_width=True)
    if clicked:
        _find(st, state, lookup, search)

    results = state.get("am_results") or []
    if results:
        by_id = {r["album_id"]: r for r in results}
        picked = st.selectbox("Search results", list(by_id), key="am_pick", index=None,
                              format_func=lambda a: album_option_label(by_id[a]),
                              placeholder=f"{len(results)} albums found - pick one",
                              label_visibility="collapsed")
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

    art_col, info_col = st.columns([1, 3], gap="medium")
    with art_col:
        if album["artwork_url"]:
            st.image(album["artwork_url"], width=180)
    with info_col:
        year = f" ({album['release_date'][:4]})" if album["release_date"] else ""
        st.markdown(f'<div class="as-title">{esc(album["title"])}{esc(year)}</div>'
                    f'<div class="as-meta">{esc(album["artist"])} - {len(tracks)} songs, '
                    f'{len(with_preview)} with a preview - Apple genre {esc(album["genre"] or "none")}</div>',
                    unsafe_allow_html=True)
        if with_preview:
            preview_ids = {t["track_id"]: t for t in with_preview}
            chosen = st.selectbox("Listen", list(preview_ids), key=f"am_listen_{album_id}",
                                  format_func=lambda t: f"{preview_ids[t]['number']}. {preview_ids[t]['title']}")
            if chosen:
                st.audio(preview_ids[chosen]["preview_url"], format="audio/mp4")
        if album["url"]:
            st.markdown(f'<div class="as-meta"><a href="{esc(album["url"])}" target="_blank">'
                        'Open in Apple Music</a></div>', unsafe_allow_html=True)
    if not with_preview:
        st.warning("Apple has no previews for this album in this storefront, so it can't be embedded. "
                   "Try another storefront.")
        return None

    cache_key = f"{country}:{album_id}"
    embedded_all = state.setdefault("am_embedded", {})
    embedded = embedded_all.get(cache_key)
    if embedded is None:
        if not st.button(f"Embed {len(with_preview)} previews and find similar FMA albums",
                         key="am_embed", type="primary"):
            st.caption("Downloads the previews, then runs MERT; the first run also loads the model.")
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
        embedded = embedded_all[cache_key] = {
            "album": album_q, "ids": ids, "vectors": vectors, "statuses": statuses,
            "warnings": download_warnings + warnings}

    st.markdown("**How many tracks should be used?**")
    allowed = available_settings(len(embedded["ids"]))
    if state.get("am_track_setting") not in allowed:
        state["am_track_setting"] = "full"
    setting = st.radio("Apple tracks used", allowed, key="am_track_setting", horizontal=True,
                       format_func=SETTING_LABELS.get, label_visibility="collapsed")
    left, right = st.columns(2)
    with left:
        seed = st.number_input("Sampling seed", min_value=0, value=int(config.get("seed", 42)), step=1,
                               key="am_seed", disabled=setting == "full")
        aggregation = st.radio("Album vector", ("mean", "medoid"), horizontal=True, key="am_aggregation",
                               format_func=str.capitalize)
    with right:
        weight = st.slider("Genre weight", 0.0, 1.0,
                           float(data["retrieval_config"].get("genre_weight", 0.5)), 0.05, key="am_genre_weight",
                           help="0 = sound only, 1 = genre labels only.")

    request = RetrievalRequest(
        query_album_id=f"{apple_music.SOURCE}:{album_id}", aggregation=aggregation, track_setting=setting,
        seed=int(seed), genre_weight=float(weight), top_k=int(config.get("top_k", 5)))
    try:
        query, response = search_fma(embedded, request, data["artifacts"], profile, settings,
                                     data["genres"], data["retrieval_config"])
    except (ValueError, NotImplementedError) as exc:
        st.error(f"Retrieval failed: {exc}")
        return None

    names = {row["genre_id"]: row["name"] for row in data["genres"]}
    percentile = diversity_percentile(response.diversity,
                                      [m["diversity"] for m in data["album_metadata"].values()])
    st.markdown(apple_query_card_html(info, query, response, percentile,
                                      [names.get(g, g) for g in query.genre_ids]),
                unsafe_allow_html=True)
    for warning in response.warnings:
        st.warning(warning)
    with st.expander("Genre mapping"):
        st.write(f"Apple genre '{album['genre'] or 'none'}' -> FMA names {fma_names or '[]'} "
                 f"-> genre IDs {query.genre_ids or '[]'}. Edit configs/apple_genres.yaml to change it.")
        missing = apple_music.unknown_mapped_names(genre_map, data["genres"])
        if missing:
            st.caption("Names in configs/apple_genres.yaml that genres.csv doesn't have: " + ", ".join(missing))

    st.markdown(f"#### Top {request.top_k} similar FMA albums")
    cards = result_cards(response, data["album_metadata"])
    if not cards:
        st.info("No FMA album matched these settings.")
        return None
    genre_mode = any(card["genre_score"] is not None for card in cards)
    for card in cards:
        render_album_row(result_card_html(card, genre_mode), card["album_id"], data["album_metadata"],
                         key_prefix="apple_result")
    return None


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