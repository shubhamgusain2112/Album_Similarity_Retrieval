"""Apple Music source and tab. Offline: Apple's API answers are saved samples, MERT is a
fake encoder, and retrieval is the real query_pipeline + retrieval.retrieve."""
import json
import re
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest
import yaml

from album_similarity import apple_music as am
from album_similarity import query_pipeline as qp
from album_similarity import ui
from album_similarity import ui_apple
from album_similarity.contracts import RetrievalRequest
from album_similarity.utils import read_table, write_table

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "tests")
from test_evaluation import DIM, write_project  # noqa: E402
from test_ui import FakeStreamlit  # noqa: E402

ALBUM_ID = "1440857781"
LINK = f"https://music.apple.com/nl/album/some-album/{ALBUM_ID}?i=1440857790"
GENRES = [("1", "Rock"), ("2", "Electronic"), ("3", "Hip-Hop"), ("4", "Jazz")]
PROFILE = {"model_name": "m-a-p/MERT-v1-95M", "revision": "test-revision", "sample_rate": 24000,
           "layer": "last_hidden_state", "pooling": "mean", "segment_strategy": "full",
           "segment_seconds": None, "dimension": DIM, "l2_normalize": True, "decoder": "librosa",
           "resample_type": "soxr_hq", "mono": True, "amplitude_normalization": "none"}


def collection(**overrides):
    item = {"wrapperType": "collection", "collectionId": int(ALBUM_ID), "collectionName": "Night Drives",
            "artistId": 909253, "artistName": "Some Artist", "primaryGenreName": "Hip-Hop/Rap",
            "trackCount": 4, "releaseDate": "2019-05-03T07:00:00Z",
            "artworkUrl100": "https://is1.mzstatic.com/x/100x100bb.jpg",
            "collectionViewUrl": f"https://music.apple.com/nl/album/night-drives/{ALBUM_ID}"}
    item.update(overrides)
    return item


def song(track_id, number, disc=1, preview=True, kind="song"):
    item = {"wrapperType": "track", "kind": kind, "trackId": track_id, "trackName": f"Song {number}",
            "trackNumber": number, "discNumber": disc, "collectionId": int(ALBUM_ID)}
    if preview:
        item["previewUrl"] = f"https://audio.example/{track_id}.m4a"
    return item


LOOKUP = {"resultCount": 6, "results": [
    collection(), song(14, 2, disc=2), song(11, 1), song(12, 2), song(13, 3, preview=False),
    song(99, 4, kind="music-video")]}


def fake_fetch_json(responses, seen=None):
    def fetch(url, params):
        if seen is not None:
            seen.append((url, params))
        return responses[url]
    return fetch


def fake_download(url, path):
    path.write_bytes(url.encode())


def fake_convert(source, target):
    target.write_bytes(b"RIFF" + source.read_bytes())



@pytest.fixture(autouse=True)
def no_fma_requests(monkeypatch):
    """Tests never contact freemusicarchive.org; tests of the check itself patch urlopen."""
    monkeypatch.setattr(ui, "fma_page_status", lambda url, timeout=4.0: "unknown")

# --- links, lookup, search ----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    (LINK, (ALBUM_ID, "nl")),
    (f"https://music.apple.com/us/album/{ALBUM_ID}", (ALBUM_ID, "us")),
    (f"https://music.apple.com/us/album/1989/{ALBUM_ID}", (ALBUM_ID, "us")),
    (f"https://itunes.apple.com/gb/album/name/id{ALBUM_ID}?uo=4", (ALBUM_ID, "gb")),
    (f"https://music.apple.com/album/{ALBUM_ID}", (ALBUM_ID, None)),
    (f"  {ALBUM_ID} ", (ALBUM_ID, None)),
    ("radiohead kid a", None),
    ("https://music.apple.com/us/playlist/x/pl.123", None),
])
def test_parse_album_link(text, expected):
    assert am.parse_album_link(text) == expected


def test_lookup_orders_by_disc_and_track_and_keeps_songs_only():
    seen = []
    info = am.lookup_album(ALBUM_ID, "nl", fetch=fake_fetch_json({am.LOOKUP_URL: LOOKUP}, seen))
    assert [t["track_id"] for t in info["tracks"]] == ["11", "12", "13", "14"]
    assert info["tracks"][2]["preview_url"] == ""
    assert info["album"]["genre"] == "Hip-Hop/Rap" and info["album"]["release_date"] == "2019-05-03"
    assert info["album"]["artwork_url"].endswith("600x600bb.jpg")
    assert seen[0][1] == {"id": ALBUM_ID, "entity": "song", "country": "nl", "limit": 200}


def test_lookup_of_unknown_album_raises():
    with pytest.raises(ValueError, match="no Apple Music album"):
        am.lookup_album("1", fetch=fake_fetch_json({am.LOOKUP_URL: {"results": []}}))


def test_search_returns_albums_only():
    seen = []
    results = am.search_albums("night drives", "de", fetch=fake_fetch_json(
        {am.SEARCH_URL: {"results": [collection(), song(11, 1)]}}, seen))
    assert [r["album_id"] for r in results] == [ALBUM_ID]
    assert seen[0][1]["entity"] == "album" and seen[0][1]["country"] == "de"


# --- genres -------------------------------------------------------------------------

def test_genre_translation_maps_passes_through_and_handles_empty(tmp_path):
    path = tmp_path / "map.yaml"
    path.write_text(yaml.safe_dump({"apple_to_fma": {"Hip-Hop/Rap": ["Hip-Hop", "Rap"]}}))
    genre_map = am.load_genre_map(path)
    assert am.translate_genre("hip-hop / rap", genre_map) == ["Hip-Hop", "Rap"]
    assert am.translate_genre("Jazz", genre_map) == ["Jazz"]
    assert am.translate_genre("", genre_map) == []
    assert am.load_genre_map(tmp_path / "missing.yaml") == {}
    assert am.unknown_mapped_names(genre_map, [{"name": "hip-hop", "genre_id": "3"}]) == ["Rap"]


def test_shipped_genre_map_is_well_formed():
    root = __file__.rsplit("tests", 1)[0]
    data = yaml.safe_load(open(root + "configs/apple_genres.yaml", encoding="utf-8"))
    assert data["apple_to_fma"] and all(
        isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)
        for names in data["apple_to_fma"].values())


# --- previews -----------------------------------------------------------------------

def test_fetch_previews_skips_missing_reuses_files_and_reports_failures(tmp_path):
    info = am.lookup_album(ALBUM_ID, fetch=fake_fetch_json({am.LOOKUP_URL: LOOKUP}))
    files, warnings = am.fetch_previews(info["tracks"], tmp_path, fake_download, fake_convert)
    assert files == {"11": "11.wav", "12": "12.wav", "13": None, "14": "14.wav"}
    assert len(warnings) == 1 and "no Apple preview" in warnings[0]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["11.wav", "12.wav", "14.wav"]

    def broken(url, path):
        raise OSError("connection reset")
    (tmp_path / "12.wav").unlink()
    files, warnings = am.fetch_previews(info["tracks"], tmp_path, broken, fake_convert)
    assert files["11"] == "11.wav" and files["12"] is None          # 11 reused, 12 failed
    assert any("connection reset" in w for w in warnings)
    assert not list(tmp_path.glob("*.m4a"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_to_wav_keeps_rate_and_channels_and_is_deterministic(tmp_path):
    clip = tmp_path / "clip.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-ac", "2", "-ar", "44100", "-c:a", "aac", str(clip)], check=True)
    am.to_wav(clip, tmp_path / "a.wav")
    am.to_wav(clip, tmp_path / "b.wav")
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()
    header = (tmp_path / "a.wav").read_bytes()[:64]
    assert header[:4] == b"RIFF" and int.from_bytes(header[24:28], "little") == 44100
    assert int.from_bytes(header[22:24], "little") == 2
    with pytest.raises(ValueError, match="could not decode"):
        bad = tmp_path / "bad.m4a"
        bad.write_bytes(b"not audio")
        am.to_wav(bad, tmp_path / "bad.wav")


# --- library + fake MERT ------------------------------------------------------------

def write_library(root):
    """The evaluation test project plus genres.csv, consistent album genres, a profile
    sidecar and a query_pipeline config, so the real retrieval accepts external queries."""
    write_project(root)
    matrix = np.load(root / "data/prepared/album_genres.npy")
    index = read_table(root / "data/prepared/album_genre_index.csv", "album_genre_index")
    column = {row["album_id"]: int(np.argmax(matrix[int(row["row_index"])])) for row in index}
    albums = read_table(root / "data/prepared/albums.csv", "albums")
    for row in albums:
        row["genre_ids"] = [GENRES[column[row["album_id"]]][0]]
    write_table(root / "data/prepared/albums.csv", "albums", albums)
    tracks = []
    for row in albums:
        for tid in row["track_ids"]:
            path = root / f"data/raw/fma_medium/{int(tid):06d}.mp3"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ID3")
            tracks.append({"track_id": tid, "album_id": row["album_id"], "artist_id": row["artist_ids"][0],
                           "audio_path": str(path.relative_to(root)), "genre_ids": row["genre_ids"]})
    write_table(root / "data/prepared/tracks.csv", "tracks", tracks)
    write_table(root / "data/prepared/genres.csv", "genres",
                [{"genre_id": g, "name": n, "parent_id": "", "column_index": i} for i, (g, n) in enumerate(GENRES)])
    settings = yaml.safe_load(open(__file__.rsplit("tests", 1)[0] + "configs/query_pipeline.yaml"))
    (root / "configs").mkdir()
    (root / settings["paths"]["embedding_profile"]).write_text(json.dumps(PROFILE))
    (root / "configs/query_pipeline.yaml").write_text(yaml.safe_dump(settings))
    shutil.copy(__file__.rsplit("tests", 1)[0] + "configs/retrieval.yaml", root / "configs/retrieval.yaml")
    (root / "configs/apple_genres.yaml").write_text(
        yaml.safe_dump({"apple_to_fma": {"Hip-Hop/Rap": ["Hip-Hop", "Rap"]}}))
    return settings


class FakeEncoder:
    """Returns album 30's FMA track embeddings for the Apple tracks, so album 30 must rank first."""

    def __init__(self, root):
        from album_similarity.utils import load_indexed_vectors
        ids, matrix = load_indexed_vectors(root / "data/embeddings/default/track_embeddings.npy",
                                           root / "data/embeddings/default/track_index.csv", "track_id")
        row = {tid: i for i, tid in enumerate(ids)}
        source = ["3000", "3001", "3002", "3003"]
        self.vectors = {apple: matrix[row[fma]] * 3.0 for apple, fma in zip(("11", "12", "13", "14"), source)}
        self.profile = dict(PROFILE)
        self.calls = 0

    def __call__(self, audio_path):
        self.calls += 1
        return self.vectors[audio_path.stem]


@pytest.fixture
def library(tmp_path):
    write_library(tmp_path)
    return tmp_path


def payload_for(root, info):
    directory = am.preview_dir_for(root, {}, "nl", ALBUM_ID)
    files, _ = am.fetch_previews(info["tracks"], directory, fake_download, fake_convert)
    return am.album_payload(info, "nl", files, directory, am.translate_genre(info["album"]["genre"], {
        am._key("Hip-Hop/Rap"): ["Hip-Hop", "Rap"]}))


def test_payload_passes_load_album_input(library):
    info = am.lookup_album(ALBUM_ID, fetch=fake_fetch_json({am.LOOKUP_URL: LOOKUP}))
    payload = payload_for(library, info)
    album, base = qp.load_album_input({"source": "apple_music"}, library,
                                      providers={"apple_music": lambda c, r: payload})
    assert album["query_album_id"] == f"apple_music:{ALBUM_ID}"
    assert [t.get("audio_path") for t in album["tracks"]] == ["11.wav", "12.wav", None, "14.wav"]
    assert (base / "11.wav").is_file() and album["genre_names"] == ["Hip-Hop", "Rap"]
    assert album["artist_names"] == ["Some Artist"] and album["storefront"] == "nl"


def test_apple_album_ranks_the_fma_album_it_sounds_like(library):
    settings = yaml.safe_load((library / "configs/query_pipeline.yaml").read_text())
    from album_similarity.retrieval import load_retrieval_artifacts
    artifacts = load_retrieval_artifacts(library / "data/representations/default", library / "data/prepared")
    profile = qp.resolve_embedding_profile(artifacts, settings, library)
    info = am.lookup_album(ALBUM_ID, fetch=fake_fetch_json({am.LOOKUP_URL: LOOKUP}))
    encoder = FakeEncoder(library)
    album, ids, vectors, _, warnings = ui_apple.embed_album(payload_for(library, info), library, profile,
                                                            settings, encoder)
    assert ids == ["11", "12", "14"] and encoder.calls == 3
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)

    embedded = {"album": album, "ids": ids, "vectors": vectors, "warnings": warnings}
    genre_rows = read_table(library / "data/prepared/genres.csv", "genres")
    request = RetrievalRequest(query_album_id=f"apple_music:{ALBUM_ID}", genre_weight=0.0, top_k=3)
    query, response = ui_apple.search_fma(embedded, request, artifacts, profile, settings, genre_rows, {})
    assert response.results[0].album_id == "30"
    assert query.genre_ids == ["3"]                                  # Hip-Hop; Rap is not in genres.csv
    assert any("unmapped source genre: Rap" in w for w in response.warnings)
    assert any("3 usable tracks out of 4" in w for w in response.warnings)
    assert response.actual_track_count == 3

    weighted = RetrievalRequest(query_album_id=f"apple_music:{ALBUM_ID}", genre_weight=1.0, top_k=12)
    _, response = ui_apple.search_fma(embedded, weighted, artifacts, profile, settings, genre_rows, {})
    hiphop = {a for a in artifacts["album_ids"] if artifacts["albums"][a]["genre_ids"] == ["3"]}
    assert {r.album_id for r in response.results[:len(hiphop)]} == hiphop

    ui_apple.embed_album(payload_for(library, info), library, profile, settings, encoder)
    assert encoder.calls == 3                                        # cached by preview content


def test_cli_pipeline_with_the_apple_adapter(library, monkeypatch):
    settings = yaml.safe_load((library / "configs/query_pipeline.yaml").read_text())
    monkeypatch.setattr(am, "fetch_json", fake_fetch_json({am.LOOKUP_URL: LOOKUP}))
    monkeypatch.setattr(am, "download", fake_download)
    monkeypatch.setattr(am, "to_wav", fake_convert)
    settings["input"] = {"source": "apple_music", "url": LINK}
    settings["retrieval"]["top_k"] = 3
    response = qp.run_pipeline(settings, library, providers={"apple_music": am.provider},
                               encoder=FakeEncoder(library))
    assert response.query_album_id == f"apple_music:{ALBUM_ID}" and response.results[0].album_id == "30"
    query = json.loads(next((library / "outputs/queries").glob("*/query.json")).read_text())
    assert query["source"] == "apple_music" and query["storefront"] == "nl"
    assert (library / f"outputs/query_cache/apple_music/nl/{ALBUM_ID}/11.wav").is_file()


# --- Search tab: both sources --------------------------------------------------------

class TabStreamlit(FakeStreamlit):
    """FakeStreamlit plus the few widgets the Search tab uses; buttons click by key or label."""

    def _child(self, prefix):
        return TabStreamlit(self.log, self.session_state, self.clicks, prefix, self.context)

    def text_input(self, label, value="", key=None, **kw):
        return self._widget("text_input", label, value, key, **kw)

    def button(self, label, **kw):
        self._record("button", label, **kw)
        clicked = (self.clicks.get(kw.get("key")) or self.clicks.get(label, False)) and not kw.get("disabled")
        if clicked and kw.get("on_click"):
            kw["on_click"]()
        return bool(clicked)

    def spinner(self, text=""):
        return self._child("")

    def _keep_help(self, result, kw):
        self.log[-1][2]["help"] = kw.get("help")
        return result

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        return self._keep_help(super().selectbox(label, options, index, key, format_func, **kw), kw)

    def multiselect(self, label, options, default=None, key=None, format_func=str, **kw):
        return self._keep_help(super().multiselect(label, options, default, key, format_func, **kw), kw)

    def checkbox(self, label, value=False, key=None, **kw):
        return self._keep_help(super().checkbox(label, value, key, **kw), kw)

    def toggle(self, label, value=False, key=None, **kw):
        return self._keep_help(super().toggle(label, value, key, **kw), kw)

    def segmented_control(self, label, options, default=None, key=None, format_func=str, **kw):
        return self._keep_help(super().segmented_control(label, options, default, key, format_func, **kw), kw)

    def progress(self, value, text=None):
        self._record("progress", value, text=text)
        return None


@pytest.fixture
def tab_st(monkeypatch):
    st = TabStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    return st


def tab_config():
    return {"paths": {"prepared_dir": "data/prepared", "embeddings_dir": "data/embeddings/default",
                      "representation_dir": "data/representations/default",
                      "retrieval_config": "configs/retrieval.yaml", "experiment_dir": "outputs/experiments"},
            "framework": "streamlit", "retrieval_backend": "auto", "seed": 42, "top_k": 3,
            "apple_music": {"country": "us"}}


def fake_network(monkeypatch, encoder=None, fake_encoder=True):
    monkeypatch.setattr(am, "fetch_json", fake_fetch_json(
        {am.LOOKUP_URL: LOOKUP, am.SEARCH_URL: {"results": [collection()]}}))
    monkeypatch.setattr(am, "download", fake_download)
    monkeypatch.setattr(am, "to_wav", fake_convert)
    if fake_encoder:
        monkeypatch.setattr(ui_apple, "_load_encoder", lambda st, profile: encoder)


def markdown_text(st):
    return " ".join(str(c[1][0]) for c in st.calls("markdown"))


def boxes(st, kind):
    """{container key: [markdown and widget calls inside it]} for album boxes of one kind."""
    found = {}
    for name, args, kw in st.log:
        head = name.split(".")[0] if name.startswith("as-box-") else None
        if head is None:
            for part in name.split("."):
                if part.startswith("as-box-"):
                    head = part
        if head and head.startswith(f"as-box-{kind}-"):
            found.setdefault(head, []).append((name.split(".")[-1], args, kw))
    return found


class KeyedContainers(TabStreamlit):
    """Containers record their key as the prefix, so calls inside can be grouped per card."""

    def _child(self, prefix):
        return KeyedContainers(self.log, self.session_state, self.clicks, prefix, self.context)

    def container(self, key=None, **kw):
        parent = self.prefix or (self.context[-1] if self.context else "")
        return self._child(f"{parent}{key}." if key else parent)


@pytest.fixture
def keyed_st(monkeypatch):
    st = KeyedContainers()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    return st


def test_ranked_tracks_and_options_put_the_closest_first():
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.8, 0.6]])
    ranked = ui.ranked_tracks(["a", "b", "c"], vectors, np.array([0.0, 1.0]))
    assert [tid for tid, _ in ranked] == ["b", "c", "a"]
    tracks = {t: {"label": f"Track {i + 1}", "source": f"{t}.mp3"} for i, t in enumerate("abc")}
    options = ui.track_options(tracks, ranked, used={"c"})
    assert [o["track_id"] for o in options] == ["b", "c", "a"]
    assert options[0]["label"] == "Track 2 · similarity 0.80 · closest"
    assert options[1]["label"].endswith("· used") and "closest" not in options[1]["label"]
    assert [o["track_id"] for o in ui.track_options(tracks, None)] == ["a", "b", "c"]


def test_fma_search_has_players_that_start_on_the_closest_track(keyed_st, library):
    keyed_st.session_state["query_album"] = "30"
    ui.build_app(tab_config(), library)
    assert not keyed_st.calls("error"), keyed_st.calls("error")
    from album_similarity.retrieval import load_retrieval_artifacts, build_query_representation
    artifacts = load_retrieval_artifacts(library / "data/representations/default", library / "data/prepared")
    vector, _ = build_query_representation(RetrievalRequest(query_album_id="30"), artifacts)

    query_box = next(iter(boxes(keyed_st, "query").values()))
    assert any("as-query" in str(args[0]) for name, args, _ in query_box if name == "markdown")
    listen = [kw for name, args, kw in query_box if name == "selectbox"][0]
    assert len(listen["options"]) == 6 and listen["value"] == listen["options"][0]

    results = boxes(keyed_st, "result")
    assert len(results) == 3
    for calls in results.values():
        card = next(args[0] for name, args, _ in calls if name == "markdown")
        album_id = re.search(r"Album (\d+) - Artist", card).group(1)
        listen = next(kw for name, _, kw in calls if name == "selectbox")
        track_ids = artifacts["valid_track_ids"][album_id]
        rows = [artifacts["track_row"][t] for t in track_ids]
        sims = artifacts["track_embeddings"][rows] @ vector
        assert listen["value"] == track_ids[int(np.argmax(sims))]
        assert any(name == "audio" for name, _, _ in calls)          # dataset file played inside the card


def test_settings_row_matches_8ea15b0_and_every_setting_has_help(tab_st, library):
    tab_st.session_state["query_album"] = "30"
    ui.build_app(tab_config(), library)
    pills = tab_st.widget("How many tracks should be used?", "segmented_control")
    assert pills[2]["options"] == ["one", "three", "five", "half", "full"] and pills[2]["help"]
    assert [c[1][0] for c in tab_st.calls("popover")] == ["Settings", "Surprise me"]
    assert all(c[2]["help"] for c in tab_st.calls("popover"))
    inside = [c for c in tab_st.log if "popover:" in c[0] and c[0].split(".")[-1] in
              ("radio", "number_input", "slider", "toggle", "button")]
    assert {c[1][0] for c in inside} == {"Sampling seed", "Album vector", "Genre weight",
                                         "Hide albums by the same artist", *ui.SURPRISE_BUTTONS.values()}
    assert all(c[2].get("help") for c in inside)
    summary = [c[1][0] for c in tab_st.calls("caption") if "uses 6 of 6 tracks" in str(c[1][0])]
    assert summary == ["uses 6 of 6 tracks - mean vector - genre weight 0.50"]
    assert tab_st.widget("Query album from", "segmented_control")[2]["help"]


def test_surprise_pick_renders_in_its_own_box(keyed_st, library):
    keyed_st.session_state["query_album"] = "30"
    keyed_st.clicks[ui.SURPRISE_BUTTONS["surprise_a"]] = True
    ui.build_app(tab_config(), library)
    assert keyed_st.session_state["surprise_run"] == {"album_id": "30", "strategy": "surprise_a"}
    assert "Surprise pick (Same genre, new sound)" in markdown_text(keyed_st)
    assert not keyed_st.calls("error"), keyed_st.calls("error")
    picks = boxes(keyed_st, "surprise")
    infos = [c for c in keyed_st.calls("info") if "thresholds" in str(c[1][0])]
    assert len(picks) == 1 or infos                                  # a pick, or an explained empty result
    if picks:
        calls = next(iter(picks.values()))
        assert any(name == "selectbox" for name, _, _ in calls) and any(name == "audio" for name, _, _ in calls)
        order = [name for name, _, _ in keyed_st.log if "as-box-" in name]
        first_surprise = next(i for i, n in enumerate(order) if "as-box-surprise-" in n)
        first_result = next(i for i, n in enumerate(order) if "as-box-result-" in n)
        assert first_surprise < first_result                         # the pick sits above the Top-K
    text = markdown_text(keyed_st)
    assert text.index("Surprise pick") < text.index("Top 3 similar albums")


def test_apple_query_uses_the_fma_card_and_players(keyed_st, library, monkeypatch):
    fake_network(monkeypatch, FakeEncoder(library))
    keyed_st.session_state.update(query_source="apple", am_query=LINK)
    keyed_st.clicks["am_find"] = True
    ui.build_app(tab_config(), library)
    assert keyed_st.session_state["am_lookup"] == (ALBUM_ID, "nl") and not keyed_st.calls("error")
    assert "Night Drives" in markdown_text(keyed_st) and not boxes(keyed_st, "query")   # waits for Embed

    keyed_st.clicks.clear()
    keyed_st.clicks["am_embed"] = True
    keyed_st.log.clear()
    ui.build_app(tab_config(), library)
    assert not keyed_st.calls("error"), keyed_st.calls("error")
    query_box = next(iter(boxes(keyed_st, "query").values()))
    card = next(args[0] for name, args, _ in query_box if name == "markdown")
    assert 'class="as-query"' in card and "Selected album - Apple Music" in card and "3 of 3" in card
    assert "Artist Some Artist" in card and "Hip-Hop" in card
    listen = next(kw for name, _, kw in query_box if name == "selectbox")
    assert sorted(listen["options"]) == ["11", "12", "14"]
    results = boxes(keyed_st, "result")
    first = next(args[0] for name, args, _ in next(iter(results.values())) if name == "markdown")
    assert "#1" in first and "Album 30" in first
    assert keyed_st.widget("How many tracks should be used?", "segmented_control")[2]["options"][-1] == "full"
    assert not [c for c in keyed_st.log if c[1] and c[1][0] == "Hide albums by the same artist"]

    keyed_st.clicks.clear()                                  # settings change: no new embedding
    keyed_st.session_state["am_track_setting"] = "one"
    keyed_st.log.clear()
    fake_network(monkeypatch, None)
    ui.build_app(tab_config(), library)
    card = next(args[0] for name, args, _ in next(iter(boxes(keyed_st, "query").values())) if name == "markdown")
    assert "1 of 3" in card


def test_apple_search_text_offers_results(tab_st, library, monkeypatch):
    fake_network(monkeypatch)
    tab_st.session_state.update(query_source="apple", am_query="night drives")
    tab_st.clicks["am_find"] = True
    ui.build_app(tab_config(), library)
    assert tab_st.widget("Search results")[2]["options"] == [ALBUM_ID]
    assert "am_lookup" not in tab_st.session_state


def test_apple_query_explains_a_missing_embedding_profile(tab_st, library):
    (library / "configs/library_embedding_profile.json").unlink()
    tab_st.session_state["query_source"] = "apple"
    ui.build_app(tab_config(), library)
    assert tab_st.calls("warning") and "embedding profile" in str(tab_st.calls("caption"))
    assert not tab_st.calls("text_input")


def test_apple_query_needs_the_shared_backend(tab_st, library):
    data = ui.load_demo_data(tab_config(), library)
    data["backend"] = type("Baseline", (), {"supports_genre_and_surprise": False})()
    assert ui_apple.render_apple_query(data, tab_config(), library) is None
    assert "shared retrieval backend" in str(tab_st.calls("info"))


def test_apple_query_reports_missing_audio_packages_once(tab_st, library, monkeypatch):
    fake_network(monkeypatch, fake_encoder=False)
    monkeypatch.setattr(ui_apple, "missing_audio_packages", lambda: ["torch", "librosa"])
    tab_st.session_state.update(query_source="apple", am_lookup=(ALBUM_ID, "nl"))
    tab_st.clicks["am_embed"] = True
    ui.build_app(tab_config(), library)
    errors = tab_st.calls("error")
    assert len(errors) == 1 and "torch, librosa" in errors[0][1][0] and sys.executable in errors[0][1][0]
    assert not (library / "outputs/query_cache/apple_music").exists()     # nothing downloaded


def test_search_is_one_tab_and_the_page_starts_near_the_top(tab_st, library):
    ui.build_app(tab_config(), library)
    tops = {name.split(".")[0] for name, _, _ in tab_st.log if name.startswith("tab:")}
    assert tops == {"tab:Search", "tab:Data", "tab:Experiment Results"}
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert "padding-top: 1.25rem" in css and '[data-testid="stHeader"] { display: none; }' in css
    assert tab_st.widget("Query album from", "segmented_control")[2]["value"] == "fma"


def test_previews_are_deleted_when_the_app_quits(library, monkeypatch):
    previews = library / "outputs/query_cache/apple_music/nl" / ALBUM_ID
    previews.mkdir(parents=True)
    (previews / "11.wav").write_bytes(b"RIFF")
    seen = {}

    def run_streamlit(cmd, **kw):
        seen["during"] = (library / "outputs/query_cache/apple_music").exists()
        (previews.parent / "new").mkdir(parents=True)          # downloads made while running
        raise KeyboardInterrupt                                  # the user presses Ctrl+C
    monkeypatch.setattr(ui.subprocess, "run", run_streamlit)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.67.0")
    ui.launch(tab_config(), library)
    assert seen["during"] is False                              # leftovers cleared at start
    assert not (library / "outputs/query_cache/apple_music").exists()
    assert (library / "outputs/query_cache").is_dir()           # embedding cache untouched


def test_clear_previews_refuses_paths_outside_the_project(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    assert am.clear_previews(project, "../outside") is False and outside.is_dir()
    assert am.clear_previews(project, ".") is False and project.is_dir()


def test_profile_is_shipped_in_configs():
    root = __file__.rsplit("tests", 1)[0]
    settings = yaml.safe_load(open(root + "configs/query_pipeline.yaml"))
    assert settings["paths"]["embedding_profile"] == "configs/library_embedding_profile.json"
    profile = json.load(open(root + "configs/library_embedding_profile.json"))
    from album_similarity.query_audio import MertEncoder
    assert MertEncoder(profile).profile["dimension"] == 768


def test_shipped_ui_config_has_the_apple_settings():
    from album_similarity.utils import load_config
    config, _ = load_config(__file__.rsplit("tests", 1)[0] + "configs/ui.yaml", "ui")
    assert type(config["top_k"]) is int
    assert set(config["apple_music"]) == {"country", "query_pipeline_config", "genre_map", "preview_dir"}