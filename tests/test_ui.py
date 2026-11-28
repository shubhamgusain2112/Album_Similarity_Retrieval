import types
from contextlib import contextmanager

import pytest

from album_similarity import evaluation as ev
from album_similarity import ui
from album_similarity.contracts import RetrievalRequest, RetrievalResponse, RetrievalResult

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "tests")
from test_evaluation import eval_config, fake_full_backend, write_project  # noqa: E402


# --- fake streamlit -----------------------------------------------------------------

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
        value = self._widget("selectbox", label, options[index] if options and index is not None else None, key)
        assert value is None or value in options, f"{label}: value {value!r} not among options"
        self.log[-1][2]["index_passed"] = "index" in kw or index != 0
        return value

    def radio(self, label, options, index=0, key=None, format_func=str, **kw):
        options = list(options)
        return self._widget("radio", label, None if index is None else options[index], key)

    def slider(self, label, min_value, max_value, value, step=None, key=None, **kw):
        return self._widget("slider", label, value, key)

    def number_input(self, label, min_value=None, value=0, step=None, key=None, **kw):
        return self._widget("number_input", label, value, key)

    def checkbox(self, label, value=False, key=None, **kw):
        return self._widget("checkbox", label, value, key)

    def toggle(self, label, value=False, key=None, **kw):
        return self._widget("toggle", label, value, key)

    def multiselect(self, label, options, default=None, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)
        return self._widget("multiselect", label, list(default or []), key)

    def segmented_control(self, label, options, default=None, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)
        value = self._widget("segmented_control", label, default, key)
        self.log[-1][2]["options"] = options
        return value

    def container(self, **kw):
        return self._child(self.prefix or (self.context[-1] if self.context else ""))

    def button(self, label, **kw):
        self._record("button", label, **kw)
        return self.clicks.get(label, False) and not kw.get("disabled", False)

    def columns(self, spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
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
        found = [c for c in self.log if c[0].split(".")[-1] == name]
        if name == "markdown":   # the page stylesheet mentions every class name; skip it
            found = [c for c in found if not str(c[1][0]).lstrip().startswith("<style>")]
        return found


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

def test_album_label_includes_genres_so_genre_text_matches():
    assert ui.album_label("7", {"title": "", "genre_names": []}) == "Untitled album · no genre · album 7"
    assert ui.album_label("7", {"title": "Blue", "genre_names": ["Jazz", "Soul"]}) == "Blue · Jazz, Soul · album 7"


def test_format_artists_truncates():
    assert ui.format_artists(["1", "2"]) == "1, 2"
    assert ui.format_artists([str(i) for i in range(8)]) == "0, 1, 2 +5 more"


def test_diversity_percentile():
    assert ui.diversity_percentile(0.5, [0.1, 0.2, 0.5, 0.9]) == pytest.approx(50.0)
    assert ui.diversity_percentile(0.0, [0.1]) == 0.0


GENRES = [{"genre_id": "12", "name": "Rock", "parent_id": ""},
          {"genre_id": "25", "name": "Punk", "parent_id": "12"},
          {"genre_id": "85", "name": "Hardcore", "parent_id": "25"},
          {"genre_id": "15", "name": "Electronic", "parent_id": ""}]
META = {
    "1": {"genre_ids": ["85"], "genre_names": ["Hardcore"]},
    "2": {"genre_ids": ["12"], "genre_names": ["Rock"]},
    "10": {"genre_ids": ["15"], "genre_names": ["Electronic"]},
    "3": {"genre_ids": [], "genre_names": []},
}


def test_genre_tree_includes_all_descendants():
    tree = ui.genre_tree(GENRES)
    assert tree["12"] == {"12", "25", "85"} and tree["85"] == {"85"}


def test_genre_tree_survives_cycles():
    rows = [{"genre_id": "1", "name": "a", "parent_id": "2"}, {"genre_id": "2", "name": "b", "parent_id": "1"}]
    assert ui.genre_tree(rows)["1"] == {"1", "2"}


def test_genre_options_count_albums_through_subgenres():
    options = ui.genre_options(META, GENRES)
    assert options[0] == ("12", "Rock", 2)          # Rock: album 2 directly + album 1 via Hardcore
    assert ("25", "Punk", 1) in options and ("15", "Electronic", 1) in options


def test_filter_albums_by_parent_genre_and_any_tag():
    tree = ui.genre_tree(GENRES)
    assert ui.filter_albums(META, [], tree) == ["1", "2", "3", "10"]         # numeric order
    assert ui.filter_albums(META, ["12"], tree) == ["1", "2"]                # includes subgenres
    assert ui.filter_albums(META, ["25", "15"], tree) == ["1", "10"]         # any selected tag


@pytest.mark.parametrize("count,expected", [(3, ["one", "three", "half", "full"]),
                                            (4, ["one", "three", "half", "full"]),
                                            (5, ["one", "three", "five", "half", "full"])])
def test_available_settings_hide_five_for_short_albums(count, expected):
    assert ui.available_settings(count) == expected


def test_setting_caption():
    assert ui.setting_caption("half", 7) == "uses 4 of 7 tracks"
    assert ui.setting_caption("five", 9) == "uses 5 of 9 tracks"


def test_result_cards_join_by_album_id_and_name_shared_genres():
    meta = {"20": {"title": "Second", "artist_ids": ["3", "4"], "genre_ids": ["1", "2"],
                   "genre_names": ["Rock", "Jazz"]}}
    response = RetrievalResponse("10", ["1"], 1, 0.1, results=[
        RetrievalResult(rank=1, album_id="20", audio_similarity_raw=0.91234, audio_score=0.8,
                        genre_score=0.5, final_score=0.65, shared_genre_ids=["2"])])
    card = ui.result_cards(response, meta)[0]
    assert card["title"] == "Second" and card["artists"] == "3, 4"
    assert card["shared_genres"] == ["Jazz"] and card["genres"] == ["Rock", "Jazz"]
    assert card["audio_similarity"] == pytest.approx(0.91234)


def test_markdown_table_has_no_index_and_escapes_pipes():
    table = ui.markdown_table([{"a": "x|y", "b": 1}])
    assert table.splitlines() == ["| a | b |", "|---|---|", "| x/y | 1 |"]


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

def test_first_load_shows_only_the_search(fake_st, project):
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    search = next(c for c in fake_st.calls("selectbox") if c[1][0] == "Search")
    assert search[2]["value"] is None and search[2]["index_passed"]
    assert not fake_st.calls("segmented_control")                 # settings appear after a pick
    hero = [c for c in fake_st.calls("markdown") if "as-hero" in str(c[1])]
    assert hero and "12 albums" in hero[0][1][0]


def test_app_renders_query_results_and_experiments(fake_st, project):
    fake_st.session_state["query_album"] = "20"
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    search = next(c for c in fake_st.calls("selectbox") if c[1][0] == "Search")
    assert not search[2]["index_passed"]                          # no default once state exists
    cards = [c for c in fake_st.calls("markdown") if 'class="as-rank"' in str(c[1])]
    assert len(cards) == 5
    tracks = fake_st.calls("segmented_control")[0]
    assert tracks[2]["options"] == ["one", "three", "five", "half", "full"] and tracks[2]["value"] == "full"
    assert len(fake_st.calls("image")) == 5                       # RQ1 + RQ2 figures
    tables = [c for c in fake_st.calls("markdown") if str(c[1][0]).startswith("| tracks used")]
    assert tables                                                 # markdown tables, no index
    texts = " ".join(str(c[1]) for c in fake_st.calls("caption") + fake_st.calls("info"))
    assert "Surprise Me will be available" in texts and "Not run yet" in texts
    assert next(c for c in fake_st.calls("slider"))[2]["value"] == 0.0   # genre fixed at 0


def test_partial_setting_reaches_retrieve(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "track_setting": "five", "seed": 3})
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    metric = next(c for c in fake_st.calls("metric") if c[1][0] == "tracks used")
    assert metric[1][1] == "5 of 6"


def test_genre_tags_narrow_search_but_keep_current_album(fake_st, project, monkeypatch):
    genres = [{"genre_id": "1", "name": "Rock", "parent_id": ""},
              {"genre_id": "9", "name": "Folk", "parent_id": ""}]
    real_load = ui.load_demo_data

    def load(cfg, root):
        data = dict(real_load(cfg, root), genres=genres)
        data["album_metadata"]["10"].update(genre_ids=["9"], genre_names=["Folk"])
        return data
    monkeypatch.setattr(ui, "load_demo_data", load)
    fake_st.session_state.update({"query_album": "20", "genre_tags": ["9"]})
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    note = next(c for c in fake_st.calls("markdown") if "tagged" in str(c[1]))
    assert "1 albums tagged Folk" in note[1][0]
    search = next(c for c in fake_st.calls("selectbox") if c[1][0] == "Search")
    assert search[2]["value"] == "20"                               # kept although not Folk


def test_stale_genre_tags_are_dropped(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "genre_tags": ["999"]})
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error") and fake_st.session_state["genre_tags"] == []


def test_track_setting_resets_when_album_is_too_short(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "track_setting": "seven"})
    ui.build_app(ui_config(), project)
    assert fake_st.session_state["track_setting"] == "full"


def test_app_with_full_backend_enables_genre_and_surprise(fake_st, project, monkeypatch):
    real_open = ev.open_backend

    def open_with_fake(paths, root, choice="auto"):
        _, artifacts, cfg = real_open(paths, root, "baseline")
        return fake_full_backend(), artifacts, {"genre_weight": 0.5,
                                                "surprise": {"default_strategy": "surprise_b"}}
    monkeypatch.setattr(ev, "open_backend", open_with_fake)
    fake_st.session_state["query_album"] = "20"
    fake_st.clicks["surprise me"] = True
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    assert next(c for c in fake_st.calls("slider"))[2]["value"] == 0.5
    assert fake_st.session_state["surprise_strategy"] == "surprise_b"
    scores = [c for c in fake_st.calls("markdown") if "as-score-label" in str(c[1])]
    assert scores and "genre" in scores[0][1][0]                   # fused-score layout
    assert any("Album" in str(c[1]) for c in fake_st.calls("markdown") if "as-title" in str(c[1]))


def test_surprise_needs_an_explicit_strategy(fake_st):
    config = {"runtime": {"surprise_available": True, "default_strategy": None}}
    fake_st.clicks["surprise me"] = True
    assert ui.render_surprise_controls(config) is None          # no strategy -> button disabled


def test_controls_build_a_valid_request(fake_st):
    meta = {"5": {"title": "", "track_count": 3, "genre_ids": [], "genre_names": []},
            "40": {"title": "x", "track_count": 4, "genre_ids": [], "genre_names": []}}
    assert ui.render_query_controls(meta, {"seed": 7, "top_k": 5, "runtime": {}}) is None
    fake_st.session_state["query_album"] = "5"
    request = ui.render_query_controls(meta, {"seed": 7, "top_k": 5, "runtime": {}})
    assert isinstance(request, RetrievalRequest)
    assert request.query_album_id == "5" and request.seed == 7 and request.genre_weight == 0.0
    assert "five" not in fake_st.calls("segmented_control")[-1][2]["options"]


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