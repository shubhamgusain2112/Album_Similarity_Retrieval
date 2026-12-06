"""Hosted version, track titles and FMA links. Offline; reuses the Apple tests' library."""
import csv
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from album_similarity import data as data_module
from album_similarity import hosting, ui
from album_similarity.utils import load_config, read_table, write_table

sys.path.insert(0, str(Path(__file__).parent))
from test_apple_music import KeyedContainers, TabStreamlit, boxes, tab_config, write_library  # noqa: E402
from test_data import config as data_config, fixture_fma  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]



@pytest.fixture(autouse=True)
def no_fma_requests(monkeypatch):
    """Tests never contact freemusicarchive.org; tests of the check itself patch urlopen."""
    monkeypatch.setattr(ui, "fma_page_status", lambda url, timeout=4.0: "unknown")

# --- data step: track_info.csv --------------------------------------------------------

def fma_with_titles(root, with_raw_tracks=True):
    metadata, _ = fixture_fma(root)
    with (metadata / "tracks.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "album", "album", "artist", "artist", "track", "track", "track", "set"])
        writer.writerow(["track_id", "id", "title", "id", "name", "genres", "number", "title", "subset"])
        writer.writerows([
            [2, 10, "Album One", 7, "Kurt Vile", "[2]", 1, "Freeway", "small"],
            [3, 10, "Album One", 7, "Kurt Vile", "[3]", 2, "Breathin", "medium"],
            [4, 10, "Album One", 7, "Kurt Vile", "[]", 3.0, "", "medium"],
            [5, 20, "Album Two", 8, "Someone", "[99, 3]", 1, "X", "medium"],
            [6, 20, "Album Two", 8, "Someone", "[3]", 2, "Y", "medium"],
        ])
    if with_raw_tracks:
        with (metadata / "raw_tracks.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["track_id", "album_id", "track_title", "track_url"])
            writer.writerows([[2, 10, "Freeway", "http://freemusicarchive.org/music/Kurt_Vile/Album_One/Freeway"],
                              [3, 10, "Breathin", "https://freemusicarchive.org/music/Kurt_Vile/Album_One/Breathin"],
                              [4, 10, "", ""]])


def test_data_step_writes_titles_artists_and_fma_links(tmp_path):
    fma_with_titles(tmp_path)
    manifest = data_module.run_pipeline(data_config(), tmp_path)
    rows = read_table(tmp_path / "data/prepared/track_info.csv", "track_info")
    assert rows == [
        {"track_id": "2", "title": "Freeway", "number": "1", "artist_name": "Kurt Vile",
         "url": "https://freemusicarchive.org/music/Kurt_Vile/Album_One/Freeway"},
        {"track_id": "3", "title": "Breathin", "number": "2", "artist_name": "Kurt Vile",
         "url": "https://freemusicarchive.org/music/Kurt_Vile/Album_One/Breathin"},
        {"track_id": "4", "title": "", "number": "3", "artist_name": "Kurt Vile", "url": ""},
    ]
    assert "track_info.csv" in manifest["files"]
    report = json.loads((tmp_path / "data/prepared/quality_report.json").read_text())
    assert report["track_info"] == {"with_title": 2, "with_fma_url": 2}


def test_data_step_without_raw_tracks_still_writes_titles(tmp_path):
    fma_with_titles(tmp_path, with_raw_tracks=False)
    data_module.run_pipeline(data_config(), tmp_path)
    rows = read_table(tmp_path / "data/prepared/track_info.csv", "track_info")
    assert [r["title"] for r in rows] == ["Freeway", "Breathin", ""] and not any(r["url"] for r in rows)


def test_original_fma_fixture_gets_empty_track_info(tmp_path):
    fixture_fma(tmp_path)
    data_module.run_pipeline(data_config(), tmp_path)
    rows = read_table(tmp_path / "data/prepared/track_info.csv", "track_info")
    assert [r["track_id"] for r in rows] == ["2", "3", "4"] and not any(r["title"] for r in rows)


# --- UI: labels, artist names, players ------------------------------------------------

def add_track_info(root):
    tracks = read_table(root / "data/prepared/tracks.csv", "tracks")
    rows = [{"track_id": t["track_id"], "title": f"Song {t['track_id']}", "number": str(i % 6 + 1),
             "artist_name": f"Band {t['artist_id']}", "url": f"https://freemusicarchive.org/music/x/{t['track_id']}"}
            for i, t in enumerate(tracks)]
    write_table(root / "data/prepared/track_info.csv", "track_info", rows)


@pytest.fixture
def library(tmp_path):
    write_library(tmp_path)
    add_track_info(tmp_path)
    return tmp_path


def test_track_label():
    assert ui.track_label(2) == "Track 3"
    assert ui.track_label(2, {"title": "Freeway", "number": "7"}) == "7. Freeway"
    assert ui.track_label(2, {"title": "Freeway", "number": ""}) == "3. Freeway"


def test_cards_show_titles_and_artist_names(library, monkeypatch):
    monkeypatch.setitem(sys.modules, "streamlit", TabStreamlit())
    data = ui.load_demo_data(tab_config(), library)
    meta = data["album_metadata"]["30"]
    assert meta["artist_names"] == ["Band 30"] and meta["artist_text"] == "Band 30"
    assert meta["tracks"][0]["label"] == "1. Song 3000"
    assert meta["tracks"][0]["url"].endswith("/3000")
    assert ui.album_label("30", meta).startswith("Album 30 · Band 30 · ")


def test_local_player_plays_the_file_and_links_fma(library, monkeypatch):
    st = KeyedContainers()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    st.session_state["query_album"] = "30"
    ui.build_app(tab_config(), library)
    assert not st.calls("error"), st.calls("error")
    first = next(iter(boxes(st, "result").values()))
    names = [name for name, _, _ in first]
    assert "audio" in names and "link_button" not in names
    card = next(args[0] for name, args, _ in first if name == "markdown")
    assert "Artist Band" in card
    links = [args[0] for name, args, _ in first if name == "markdown" and "FMA page" in str(args[0])]
    assert links and "freemusicarchive.org" in links[0]


def hosted_config():
    config, _ = load_config(ROOT / "configs/ui_hosted.yaml", "ui")
    config = dict(config, prepare_data=False)
    config["paths"] = dict(tab_config()["paths"])
    return config


def test_hosted_app_has_an_apple_info_tab_and_fma_links(library, monkeypatch):
    st = KeyedContainers()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    st.session_state["query_album"] = "30"
    ui.build_app(hosted_config(), library)
    assert not st.calls("error"), st.calls("error")
    tops = []
    for name, _, _ in st.log:
        top = name.split(".")[0]
        if top.startswith("tab:") and top not in tops:
            tops.append(top)
    assert set(tops) == {"tab:Search", "tab:Apple Music", "tab:Experiment Results", "tab:Data"}
    assert not [c for c in st.log if c[1] and c[1][0] == "Query album from"]          # no Apple switch
    first = next(iter(boxes(st, "result").values()))
    names = [name for name, _, _ in first]
    assert "link_button" in names and "audio" not in names
    button = next((args, kw) for name, args, kw in first if name == "link_button")
    assert button[0][0] == "Listen on FMA" and button[0][1].startswith("https://freemusicarchive.org/")
    apple = [c for c in st.log if c[0].startswith("tab:Apple Music.")]
    readme = [c for c in apple if c[0].endswith("link_button")]
    assert readme and readme[0][1][1].endswith("#run-locally-with-apple-music")
    text = " ".join(str(c[1][0]) for c in apple if c[1])
    assert "local version only" in text and "MERT" in text


def test_hosted_player_without_fma_page_says_so(monkeypatch):
    st = TabStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    st.session_state["as_hosted"] = True
    ui.render_player([{"track_id": "1", "label": "Track 1", "source": "/no/file.mp3", "url": None}], "k")
    assert not st.calls("audio") and not st.calls("link_button")
    assert "No preview or FMA page" in str(st.calls("markdown"))


# --- FMA pages removed since 2017 ---------------------------------------------------

class FakeResponse:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(answers, calls):
    import urllib.error

    def urlopen(request, timeout=None):
        calls.append(request.get_method())
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if answer >= 400:
            raise urllib.error.HTTPError(request.full_url, answer, "x", {}, None)
        return FakeResponse(answer)
    return urlopen


@pytest.mark.parametrize("answers, expected, methods", [
    ([200], "ok", ["HEAD"]),
    ([404], "gone", ["HEAD"]),
    ([410], "gone", ["HEAD"]),
    ([405, 200], "ok", ["HEAD", "GET"]),           # server refuses HEAD
    ([405, 404], "gone", ["HEAD", "GET"]),
    ([403], "unknown", ["HEAD"]),                  # blocked: keep the link
    ([OSError("timed out")], "unknown", ["HEAD"]),
])
def test_fma_page_status(monkeypatch, answers, expected, methods):
    import urllib.request
    monkeypatch.undo()                              # use the real check, not the autouse stub
    monkeypatch.setattr(ui, "_FMA_STATUS", {})
    calls = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(list(answers), calls))
    assert ui.fma_page_status("https://freemusicarchive.org/music/a/b/c") == expected
    assert calls == methods
    calls.clear()
    second = ui.fma_page_status("https://freemusicarchive.org/music/a/b/c") if expected != "unknown" else None
    assert calls == [] or expected == "unknown"     # definite answers are cached
    if second:
        assert second == expected


def test_removed_fma_page_gets_a_note_not_a_link(monkeypatch):
    st = TabStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setattr(ui, "fma_page_status", lambda url, timeout=4.0: "gone")
    option = [{"track_id": "1", "label": "1. Cry", "source": "/no/file.mp3",
               "url": "https://freemusicarchive.org/music/x/y/Cry"}]
    st.session_state["as_hosted"] = True
    ui.render_player(option, "k")
    assert not st.calls("link_button") and "removed from freemusicarchive.org" in str(st.calls("markdown"))


def test_local_player_drops_the_link_but_still_plays_a_removed_track(monkeypatch, tmp_path):
    st = TabStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setattr(ui, "fma_page_status", lambda url, timeout=4.0: "gone")
    audio = tmp_path / "000001.mp3"
    audio.write_bytes(b"ID3")
    ui.render_player([{"track_id": "1", "label": "1. Cry", "source": str(audio),
                       "url": "https://freemusicarchive.org/music/x/y/Cry"}], "k")
    assert st.calls("audio") and "FMA page" not in str(st.calls("markdown"))


def test_results_check_their_fma_pages_together(library, monkeypatch):
    checked = []
    monkeypatch.setattr(ui, "fma_page_status", lambda url, timeout=4.0: checked.append(url) or "ok")
    st = KeyedContainers()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    st.session_state["query_album"] = "30"
    ui.build_app(hosted_config(), library)
    assert len(set(checked)) >= 3                   # at least one page per result card
    assert any(name == "link_button" for calls in boxes(st, "result").values() for name, _, _ in calls)


def test_card_text_is_not_covered_by_the_player():
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert '[class*="st-key-as-box-"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }' in css


# --- hosted data: rebuilt on first start ---------------------------------------------

def make_raw_inputs(root):
    """Turn the test library into what the repository ships: raw matrix + outputs/tracks.csv."""
    from album_similarity.utils import load_indexed_vectors
    ids, vectors = load_indexed_vectors(root / "data/embeddings/default/track_embeddings.npy",
                                        root / "data/embeddings/default/track_index.csv", "track_id")
    tracks = {t["track_id"]: t for t in read_table(root / "data/prepared/tracks.csv", "tracks")}
    np.save(root / "data/embeddings/track_embeddings.npy", (vectors * 3.0).astype(np.float32))
    write_table(root / "outputs/tracks.csv", "tracks", [tracks[tid] for tid in ids])
    (root / "data/embeddings/manifest.json").write_text(json.dumps(
        {"model_name": "m-a-p/MERT-v1-95M", "sample_rate": 24000, "hidden_layer": "last_hidden_state",
         "pooling": "temporal_mean_pooling", "l2_normalization": False, "failed_track_details": []}))
    shutil.copy(ROOT / "configs/representation.yaml", root / "configs/representation.yaml")


def test_prepare_hosted_data_rebuilds_what_the_app_loads(library):
    from album_similarity.retrieval import load_retrieval_artifacts
    before = np.load(library / "data/representations/default/album_embeddings_mean.npy")
    make_raw_inputs(library)
    shutil.rmtree(library / "data/embeddings/default")
    shutil.rmtree(library / "data/representations/default")
    assert hosting.prepare_hosted_data(library) == ["embeddings", "representations"]
    artifacts = load_retrieval_artifacts(library / "data/representations/default", library / "data/prepared")
    assert np.allclose(artifacts["album_matrices"]["mean"], before, atol=1e-6)
    assert hosting.prepare_hosted_data(library) == []                       # second start: nothing to do


def test_hosted_entrypoint_uses_the_hosted_config(monkeypatch):
    seen = {}
    monkeypatch.setattr(ui, "build_app", lambda config, root: seen.update(config=config, root=root))
    runpy.run_path(str(ROOT / "hosted/streamlit_app.py"), run_name="__main__")
    assert seen["config"]["hosted"] is True and seen["config"]["prepare_data"] is True
    assert Path(seen["root"]) == ROOT
    assert seen["config"]["readme_url"].endswith("#run-locally-with-apple-music")


def test_hosted_requirements_have_no_audio_stack():
    lines = [l.split("#")[0].strip().lower() for l in (ROOT / "hosted/requirements.txt").read_text().splitlines()]
    names = {l.split(">")[0].split("=")[0].split("<")[0] for l in lines if l}
    assert {"numpy", "pyyaml", "matplotlib", "streamlit"} <= names
    assert not names & {"torch", "transformers", "librosa", "soundfile"}


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
@pytest.mark.parametrize("path, pushed", [
    ("data/prepared/albums.csv", True), ("data/prepared/track_info.csv", True),
    ("data/prepared/album_genres.npy", True), ("data/prepared/tracks.csv", True),
    ("data/prepared/album_metadata.json", False), ("data/raw/fma_medium/000/000002.mp3", False),
    ("data/embeddings/default/track_embeddings.npy", False),
    ("data/representations/default/manifest.json", False), ("outputs/query_cache/x.npy", False),
    ("configs/library_embedding_profile.json", True), ("hosted/requirements.txt", True),
])
def test_gitignore_pushes_only_what_the_hosted_app_needs(path, pushed):
    ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0
    assert ignored is not pushed


def test_title_is_large_and_has_no_subtitle(library, monkeypatch):
    st = TabStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    ui.build_app(tab_config(), library)
    hero = [c[1][0] for c in st.calls("markdown") if "as-hero" in str(c[1][0])]
    assert hero == ['<div class="as-hero"><h1>Album Similarity</h1></div>']
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert "font-size: clamp(1.6rem, 5vw, 3rem)" in css[css.index(".as-hero h1 {"):].split("}", 1)[0]