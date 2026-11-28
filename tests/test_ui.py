"""UI tests. Streamlit is replaced by a recorder so the page logic runs without a browser
(and without Streamlit installed); the helpers are tested directly."""
import sys
import types
from contextlib import contextmanager

import pytest

from album_similarity import evaluation as ev
from album_similarity import ui
from album_similarity.contracts import RetrievalRequest, RetrievalResponse, RetrievalResult

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "tests")
from test_evaluation import eval_config, fake_full_backend, write_project



class FakeStreamlit:
    """Records calls; widgets return their defaults (or session_state / scripted clicks)."""

    def __init__(self, log=None, session=None, clicks=None, prefix="", context=None):
        self.log = [] if log is None else log
        self.session_state = {} if session is None else session
        self.clicks = {} if clicks is None else clicks
        self.prefix = prefix
        self.context = [] if context is None else context   # open `with tab:` blocks, shared

    def _child(self, prefix):
        return FakeStreamlit(self.log, self.session_state, self.clicks, prefix, self.context)

    @property
    def sidebar(self):
        return self._child("sidebar.")

    def _record(self, name, *args, **kwargs):
        # Like Streamlit, plain st.* calls inside `with container:` land in that container.
        prefix = self.prefix or (self.context[-1] if self.context else "")
        self.log.append((prefix + name, args, kwargs))

    def _widget(self, name, label, value, key):
        if key is not None:
            value = self.session_state.setdefault(key, value)
        self._record(name, label, value=value)
        return value

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)                     # labels must render for every option
        return self._widget("selectbox", label, options[index] if options else None, key)

    def radio(self, label, options, index=0, key=None, format_func=str, **kw):
        options = list(options)
        return self._widget("radio", label, None if index is None else options[index], key)

    def slider(self, label, min_value, max_value, value, step=None, key=None, **kw):
        return self._widget("slider", label, value, key)

    def number_input(self, label, min_value=None, value=0, step=None, key=None, **kw):
        return self._widget("number_input", label, value, key)

    def checkbox(self, label, value=False, key=None, **kw):
        return self._widget("checkbox", label, value, key)

    def button(self, label, **kw):
        self._record("button", label, **kw)
        return self.clicks.get(label, False) and not kw.get("disabled", False)

    def columns(self, n):
        return [self._child(f"col{i}.") for i in range(n)]

    def tabs(self, labels):
        return [self._child(f"tab:{label}.") for label in labels]

    def expander(self, label):
        return self._child(f"expander:{label}.")

    def __enter__(self):
        self.context.append(self.prefix)
        return self

    def __exit__(self, *exc):
        self.context.pop()
        return False

    def cache_resource(self, func=None, **kw):
        return func if func is not None else (lambda f: f)

    def __getattr__(self, name):
        return lambda *args, **kwargs: self._record(name, *args, **kwargs)

    def calls(self, name):
        return [c for c in self.log if c[0].split(".")[-1] == name]


@pytest.fixture
def fake_st(monkeypatch):
    st = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    return st


@pytest.fixture
def project(tmp_path):
    write_project(tmp_path)
    ev.run_pipeline(eval_config(), tmp_path)
    return tmp_path


def ui_config(**overrides):
    cfg = {"paths": {"prepared_dir": "data/prepared", "embeddings_dir": "data/embeddings/default",
                     "representation_dir": "data/representations/default",
                     "experiment_dir": "outputs/experiments"},
           "framework": "streamlit", "retrieval_backend": "auto", "seed": 42, "top_k": 5}
    cfg.update(overrides)
    return cfg


# --- helpers ------------------------------------------------------------------------

def test_album_label_handles_missing_title():
    assert ui.album_label("7", {"title": "", "track_count": 4}) == "Untitled album - album 7 (4 tracks)"
    assert ui.album_label("7", {"title": "Blue", "track_count": 1}) == "Blue - album 7 (1 tracks)"


def test_format_artists_truncates():
    assert ui.format_artists(["1", "2"]) == "1, 2"
    assert ui.format_artists([str(i) for i in range(8)]) == "0, 1, 2 +5 more"


def test_diversity_percentile():
    assert ui.diversity_percentile(0.5, [0.1, 0.2, 0.5, 0.9]) == pytest.approx(50.0)
    assert ui.diversity_percentile(0.0, [0.1]) == 0.0


def test_results_table_joins_by_album_id_and_names_genres():
    meta = {"20": {"title": "Second", "artist_ids": ["3", "4"], "genre_ids": ["1", "2"],
                   "genre_names": ["Rock", "Jazz"]}}
    response = RetrievalResponse("10", ["1"], 1, 0.1, results=[
        RetrievalResult(rank=1, album_id="20", audio_similarity_raw=0.91234, audio_score=0.8,
                        genre_score=0.5, final_score=0.65, shared_genre_ids=["2"])])
    row = ui.results_table(response, meta)[0]
    assert row["Album"] == "Second" and row["Artist IDs"] == "3, 4"
    assert row["Audio similarity"] == 0.912 and row["Shared genres"] == "Jazz"


def test_summary_pivot():
    rows = [{"experiment": "stability", "metric": "top5_overlap", "group": "mean/one", "mean": "0.2"},
            {"experiment": "stability", "metric": "top5_overlap", "group": "medoid/one", "mean": "0.3"},
            {"experiment": "stability", "metric": "embedding_cosine", "group": "mean/one", "mean": "0.9"}]
    assert ui.summary_pivot(rows, "stability", "top5_overlap") == {"one": {"mean": 0.2, "medoid": 0.3}}


@pytest.mark.parametrize("audio,genre,phrase", [(0.9, 0.1, "sounds close"), (0.2, 0.8, "sounding"),
                                                (0.5, None, "no genre labels")])
def test_surprise_explanation(audio, genre, phrase):
    result = RetrievalResult(rank=1, album_id="1", audio_similarity_raw=audio, audio_score=audio,
                             genre_score=genre, final_score=0.0)
    assert phrase in ui.surprise_explanation(result)


# --- data loading -------------------------------------------------------------------

def test_load_demo_data(project):
    data = ui.load_demo_data(ui_config(), project)
    assert data["backend"].name == "baseline_audio_only"
    meta = data["album_metadata"]["10"]
    assert meta["title"] == "Album 10" and meta["track_count"] == 6 and meta["genre_ids"] == ["1"]
    results = data["experiment_results"]
    assert "stability_by_setting.png" in results["figures"] and results["summary"]


def test_experiment_results_missing_is_none(tmp_path):
    assert ui.load_experiment_results(tmp_path / "nothing") is None


# --- whole page ---------------------------------------------------------------------

def test_app_renders_query_results_and_experiments(fake_st, project):
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    tables = fake_st.calls("dataframe")
    top5 = next(c for c in tables if c[0].startswith("tab:Find similar albums"))
    assert len(top5[1][0]) == 5 and "Genre score" not in top5[1][0][0]   # sound-only columns
    images = fake_st.calls("image")
    assert len(images) == 5                                                # RQ1 + RQ2 figures
    infos = " ".join(str(c[1]) for c in fake_st.calls("info"))
    assert "Surprise Me will be available" in infos and "Not run yet" in infos
    slider = next(c for c in fake_st.calls("slider"))
    assert slider[2]["value"] == 0.0                                       # genre fixed at 0


def test_app_with_full_backend_enables_genre_and_surprise(fake_st, project, monkeypatch):
    real_open = ev.open_backend

    def open_with_fake(paths, root, choice="auto"):
        _, artifacts, cfg = real_open(paths, root, "baseline")
        return fake_full_backend(), artifacts, {"genre_weight": 0.5,
                                                "surprise": {"default_strategy": "surprise_b"}}
    monkeypatch.setattr(ev, "open_backend", open_with_fake)
    fake_st.clicks["Surprise me"] = True
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    assert next(c for c in fake_st.calls("slider"))[2]["value"] == 0.5
    assert fake_st.session_state["surprise_strategy"] == "surprise_b"
    assert any("Untitled album" in str(c[1]) or "Album" in str(c[1]) for c in fake_st.calls("markdown"))


def test_surprise_needs_an_explicit_strategy(fake_st):
    config = {"runtime": {"surprise_available": True, "default_strategy": None}}
    fake_st.clicks["Surprise me"] = True
    assert ui.render_surprise_controls(config) is None          # no strategy -> button disabled


def test_controls_build_a_valid_request(fake_st):
    meta = {"5": {"title": "", "track_count": 3}, "40": {"title": "x", "track_count": 4}}
    request = ui.render_query_controls(meta, {"seed": 7, "top_k": 5, "runtime": {}})
    assert isinstance(request, RetrievalRequest)
    assert request.query_album_id == "5" and request.seed == 7 and request.genre_weight == 0.0


def test_app_reports_missing_data(fake_st, tmp_path):
    ui.build_app(ui_config(), tmp_path)
    assert fake_st.calls("error") and "Missing data" in fake_st.calls("error")[0][1][0]


def test_launch_runs_streamlit_with_render_flag(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(ui.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, cwd=kw.get("cwd")))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    ui.launch(ui_config(), tmp_path)
    cmd = seen["cmd"]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("ui.py")
    assert cmd[-1] == "--render" and str(tmp_path / "configs" / "ui.yaml") in cmd


def test_launch_explains_missing_streamlit(monkeypatch, tmp_path):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(SystemExit, match=r"\[ui\]"):
        ui.launch(ui_config(), tmp_path)