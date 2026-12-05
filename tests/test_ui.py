import sys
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

    def _widget(self, name, label, value, key, **kw):
        if key is not None:
            value = self.session_state.setdefault(key, value)
        self._record(name, label, value=value, key=key, **kw)
        return value

    def dialog(self, title, **kw):
        def decorate(body):
            def run(*args, **kwargs):
                self._record("dialog", title, **kw)
                self.context.append(f"dialog:{title}.")
                try:
                    return body(*args, **kwargs)
                finally:
                    self.context.pop()
            return run
        return decorate

    def widget(self, label, name=None):
        """Last recorded widget (or button) with this label."""
        return next(c for c in reversed(self.log) if c[1] and c[1][0] == label
                    and (name is None or c[0].split(".")[-1] == name))

    def change(self, label, value):
        """What a user edit does: store the new value, then run the widget's on_change."""
        _, _, kw = self.widget(label)
        self.session_state[kw["key"]] = value
        if kw.get("on_change"):
            kw["on_change"]()

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)                     # labels must render for every option
        value = self._widget("selectbox", label, options[index] if options and index is not None else None, key,
                             on_change=kw.get("on_change"), options=options)
        assert value is None or value in options, f"{label}: value {value!r} not among options"
        self.log[-1][2]["index_passed"] = "index" in kw or index != 0
        return value

    def radio(self, label, options, index=0, key=None, format_func=str, **kw):
        options = list(options)
        return self._widget("radio", label, None if index is None else options[index], key, **kw)

    def slider(self, label, min_value, max_value, value, step=None, key=None, **kw):
        return self._widget("slider", label, value, key, **kw)

    def number_input(self, label, min_value=None, value=0, step=None, key=None, **kw):
        return self._widget("number_input", label, value, key, **kw)

    def checkbox(self, label, value=False, key=None, **kw):
        return self._widget("checkbox", label, value, key)

    def toggle(self, label, value=False, key=None, **kw):
        return self._widget("toggle", label, value, key, **kw)

    def multiselect(self, label, options, default=None, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)
        return self._widget("multiselect", label, list(default or []), key, on_change=kw.get("on_change"),
                            options=options)

    def segmented_control(self, label, options, default=None, key=None, format_func=str, **kw):
        options = list(options)
        for option in options:
            format_func(option)
        value = self._widget("segmented_control", label, default, key, options=options)
        return value

    def container(self, **kw):
        return self._child(self.prefix or (self.context[-1] if self.context else ""))

    def button(self, label, **kw):
        self._record("button", label, **kw)
        clicked = self.clicks.get(label, False) and not kw.get("disabled", False)
        if clicked and kw.get("on_click"):
            kw["on_click"]()
        return clicked

    def columns(self, spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        parent = self.prefix or (self.context[-1] if self.context else "")   # nest like Streamlit
        return [self._child(f"{parent}col{i}.") for i in range(n)]

    def tabs(self, labels):
        return [self._child(f"tab:{label}.") for label in labels]

    def expander(self, label):
        return self._child(f"expander:{label}.")

    def popover(self, label, **kw):
        self._record("popover", label, **kw)
        parent = self.prefix or (self.context[-1] if self.context else "")
        return self._child(f"{parent}popover:{label}.")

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


# --- cards -------------------------------------------------------------------------

from html.parser import HTMLParser


class Tree(HTMLParser):
    """Checks that the HTML is balanced and records each element's ancestors."""

    def __init__(self):
        super().__init__()
        self.stack, self.found = [], []

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class", "")
        self.found.append((classes, [c for _, c in self.stack]))
        self.stack.append((tag, classes))

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1][0] == tag, f"unbalanced </{tag}>"
        self.stack.pop()


def parse(markup):
    tree = Tree()
    tree.feed(markup)
    tree.close()
    assert not tree.stack, "unclosed tags"
    return tree.found


CARD = {"rank": 2, "album_id": "20", "title": "A <b>$5</b> deal: live", "artists": "3",
        "genres": ["Rock", "Jazz"], "shared_genres": ["Jazz"], "audio_similarity": 0.91,
        "genre_score": 0.5, "final_score": 0.7}


def test_result_card_keeps_tags_inside_and_rank_first():
    found = parse(ui.result_card_html(CARD, genre_mode=True))
    assert found[0][0] == "as-card"
    assert found[1] == ("as-rank", ["as-card"])                              # rank is the first column
    tags = [ancestors for classes, ancestors in found if classes == "as-tag"]
    assert len(tags) == 2 and all("as-card" in a and "as-card-body" in a for a in tags)


def test_result_card_escapes_titles_for_html_and_markdown():
    markup = ui.result_card_html(CARD, genre_mode=False)
    assert "<b>" not in markup and "$" not in markup and "deal:" not in markup
    assert "&lt;b&gt;" in markup and "audio similarity" in markup


def test_query_card_has_big_title_tags_and_three_stats():
    request = RetrievalRequest(query_album_id="20", track_setting="three", seed=7)
    response = RetrievalResponse("20", ["1", "2", "3"], 3, 0.1)
    meta = {"title": "Blue", "artist_ids": ["4"], "genre_names": ["Jazz"], "track_count": 8, "diversity": 0.06}
    markup = ui.query_card_html(request, response, meta, 63.0)
    found = parse(markup)
    assert ("as-query-title", ["as-query"]) in found
    assert sum(1 for classes, _ in found if classes == "as-stat") == 3
    assert "3 of 8" in markup and ">7<" in markup and "63%" in markup


def test_title_font_is_imported_and_used_only_by_the_title():
    import re
    css = ui.PAGE_CSS
    family = re.search(r'@import url\("https://fonts\.googleapis\.com/css2\?family=([^&:"]+)', css).group(1)
    family = family.replace("+", " ")
    rule = css[css.index(".as-hero h1 {"):].split("}", 1)[0]
    assert f"'{family}'" in rule and ui.GREEN in rule
    assert css.count(f"'{family}'") == 1                           # only the title uses it


def test_experiment_tabs_get_separators_and_a_green_selected_tab():
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    nested = '[data-testid="stTabs"] [data-testid="stTabs"] [data-testid="stTab"]'
    sep = css[css.index(nested + " + "):].split("}", 1)[0]
    assert 'content: "|"' in sep
    assert f'{nested}[aria-selected="true"]' in css and ui.LIGHT_GREEN in css
    for line in css.splitlines():                                  # never restyles the top-level tabs
        if 'data-testid="stTab"' in line and not line.lstrip().startswith("/*"):
            assert line.count('[data-testid="stTabs"]') >= 2 or not line.strip().startswith("[")


def test_spacing_below_pool_note_and_centred_album_title_only():
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    rule = lambda selector: css[css.index(selector + " {"):].split("}", 1)[0]
    assert "margin-bottom: 1.75rem" in rule(".as-pool-note")
    assert "text-align: center" in rule(".as-query-title")
    assert "text-align" not in rule(".as-eyebrow")                 # "Selected album" stays left
    assert "text-align" not in rule(".as-query")


DATASET = {
    "quality_report": {"metadata_track_count": 25000, "audio_valid_track_count": 22528,
                       "prepared_album_count": 3397, "genre_vocabulary_count": 163},
    "extraction": {"model_name": "m-a-p/MERT-v1-95M", "num_tracks": 22528, "successful_tracks": 22514,
                   "failed_tracks": 14, "sample_rate": 24000, "embedding_shape": [22528, 768],
                   "extraction_time_seconds": 4565.77},
    "adapted": {"retained_track_count": 22514, "embedding_shape": [22514, 768]},
    "representation": {"counts": {"eligible_albums": 3393, "excluded_albums": 4},
                       "diversity_summary": {"min": 0.004, "median": 0.06, "mean": 0.063, "max": 0.27}},
}


def test_pipeline_steps_follow_the_reports_in_order():
    steps = ui.pipeline_steps(DATASET)
    assert [count for count, _, _ in steps] == [25000, 22528, 3397, 22514, 3393]
    assert "14 failed" in steps[3][2] and "4 dropped" in steps[4][2]


def test_pipeline_steps_skip_missing_reports():
    steps = ui.pipeline_steps({"extraction": DATASET["extraction"]})
    assert [count for count, _, _ in steps] == [22528, 22514]   # audio count falls back to extraction


def test_track_count_buckets_and_top_genres():
    meta = {str(i): {"track_count": n, "genre_names": g} for i, (n, g) in enumerate(
        [(3, ["Rock"]), (4, ["Rock", "Pop"]), (7, ["Jazz"]), (25, ["Rock"]), (12, ["Pop", "Pop"])])}
    assert dict(ui.track_count_buckets(meta)) == {"3": 1, "4": 1, "5": 0, "6-8": 1, "9-12": 1, "13-20": 0, "21+": 1}
    assert ui.top_genres(meta, n=2) == [("Rock", 3), ("Pop", 2)]   # an album counts once per genre


def test_dataset_figures_are_three_pngs():
    meta = {str(i): {"track_count": 3 + i % 30, "genre_names": ["Rock"] if i % 2 else ["Jazz", "Pop"],
                     "diversity": 0.01 * (1 + i % 20)} for i in range(60)}
    figures = ui.dataset_figures(meta)
    assert sorted(figures) == ["diversity", "top_genres", "tracks_per_album"]
    assert all(png.startswith(b"\x89PNG") and len(png) > 5000 for png in figures.values())


def test_dataset_figures_handle_an_empty_catalogue():
    assert ui.dataset_figures({}) == {}


def test_data_tab_renders_from_reports(fake_st, project):
    fake_st.session_state["query_album"] = "20"
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    data_calls = [c for c in fake_st.log if c[0].startswith("tab:Data.")]
    text = " ".join(str(c[1]) for c in data_calls if c[0].split(".")[-1] != "image")
    assert "Free Music Archive" in text and "From download to search index" in text
    images = [c for c in data_calls if c[0].endswith("image")]
    assert len(images) == 3 and all(c[1][0].startswith(b"\x89PNG") for c in images)
    titles = [c[1][0] for c in data_calls if 'class="as-section' in str(c[1])]
    assert len(titles) >= 5
    assert "12 albums" not in text and ">12<" in text                       # tile: 12 albums
    assert "ISMIR 2017" in text


def test_tabs_are_search_data_results(fake_st, project):
    ui.build_app(ui_config(), project)
    first_seen = []
    for name, _, _ in fake_st.log:
        top = name.split(".")[0]
        if top.startswith("tab:") and top not in first_seen:
            first_seen.append(top)
    assert first_seen[:3] == ["tab:Search", "tab:Data", "tab:Experiment Results"]


def test_selected_album_details_centred_and_stats_balanced():
    request = RetrievalRequest(query_album_id="20", track_setting="three", seed=7)
    response = RetrievalResponse("20", ["1", "2", "3"], 3, 0.1)
    meta = {"title": "Blue", "artist_ids": ["4"], "genre_names": ["Jazz"], "track_count": 8, "diversity": 0.06}
    found = parse(ui.query_card_html(request, response, meta, 63.0))
    assert ("as-meta as-query-meta", ["as-query"]) in found
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert ".as-query-meta { text-align: center; }" in css and ".as-query .as-stat { text-align: center; }" in css


def test_top_tabs_spaced_wider_than_experiment_tabs():
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert '[data-testid="stTabs"] [role="tablist"] { gap: 2.5rem; }' in css
    assert '[data-testid="stTabs"] [data-testid="stTabs"] [role="tablist"] { gap: 1.5rem; }' in css


def test_data_tab_text_is_muted_and_tiles_centred(fake_st, project):
    fake_st.session_state["query_album"] = "20"
    ui.build_app(ui_config(), project)
    data_html = " ".join(str(c[1][0]) for c in fake_st.log if c[0].startswith("tab:Data.") and c[1])
    assert data_html.count("as-data-text") >= 4                           # intro, steps, bars, diversity
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert ".as-data-tiles .as-stat { text-align: center; }" in css


def test_sections_and_figures_are_spaced_out(fake_st, project):
    ui.build_app(ui_config(), project)
    css = ui.PAGE_CSS.replace("{{", "{").replace("}}", "}")
    assert "margin: 2.6rem 0 0.7rem 0" in css[css.index(".as-section {"):].split("}", 1)[0]
    results = [c for c in fake_st.log if c[0].startswith(("tab:Partial albums", "tab:Diversity",
                                                          "tab:Genre weight", "tab:Surprise-Me!"))]
    assert any(c[0].endswith("image") for c in results)
    for i, call in enumerate(results):                               # a gap before every figure
        if call[0].endswith("image"):
            assert 'class="as-gap"' in str(results[i - 1][1])


def test_esc_neutralises_markdown_specials():
    assert ui.esc("$uicide: <x>") == "&#36;uicide&#58; &lt;x&gt;"


# --- whole page ---------------------------------------------------------------------

def page_html(st):
    return " ".join(str(c[1][0]) for c in st.calls("markdown"))


def test_first_load_shows_search_then_genre_row(fake_st, project):
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    names = [c[0].split(".")[-1] for c in fake_st.log]
    assert names.index("selectbox") < names.index("multiselect")             # name search first
    search = fake_st.widget("Search", "selectbox")
    assert search[2]["value"] is None and search[2]["index_passed"]
    tags = fake_st.widget("Genre tags")
    random_button = fake_st.widget("Random", "button")
    assert tags[0].endswith("col0.multiselect") and random_button[0].endswith("col1.button")  # same row
    assert random_button[2]["width"] == "stretch"                            # fills its column
    assert not fake_st.calls("segmented_control")


def test_selecting_an_album_fills_the_genre_filter(fake_st, project):
    ui.build_app(ui_config(), project)
    fake_st.change("Search", "20")
    assert fake_st.session_state["genre_tags"] == ["1"] and fake_st.session_state["genre_tags_from_album"]
    fake_st.log.clear()
    ui.build_app(ui_config(), project)
    assert fake_st.widget("Genre tags")[2]["value"] == ["1"]
    note = next(c for c in fake_st.calls("markdown") if "Random picks from" in str(c[1]))
    assert "this album&#x27;s genres" in note[1][0] or "this album's genres" in note[1][0]


def test_album_genres_do_not_narrow_the_search_but_your_tags_do(fake_st, project, monkeypatch):
    real_load = ui.load_demo_data

    def load(cfg, root):
        data = dict(real_load(cfg, root), genres=[{"genre_id": "1", "name": "Rock", "parent_id": ""},
                                                   {"genre_id": "9", "name": "Folk", "parent_id": ""}])
        data["album_metadata"]["10"].update(genre_ids=["9"], genre_names=["Folk"])
        return data
    monkeypatch.setattr(ui, "load_demo_data", load)
    ui.build_app(ui_config(), project)
    fake_st.change("Search", "20")                                             # filter becomes Rock
    ui.build_app(ui_config(), project)
    # all 12 albums stay searchable, although album 10 is not Rock
    assert len(fake_st.widget("Search", "selectbox")[2]["options"]) == 12
    assert fake_st.session_state["genre_tags_from_album"] is True
    fake_st.change("Genre tags", ["9"])                                        # user picks Folk
    assert fake_st.session_state["genre_tags_from_album"] is False
    fake_st.log.clear()
    ui.build_app(ui_config(), project)
    note = next(c for c in fake_st.calls("markdown") if "Random picks from" in str(c[1]))
    assert "1 albums tagged Folk (your tags)" in note[1][0]
    assert fake_st.widget("Search", "selectbox")[2]["value"] == "20"         # kept although not Folk


def test_random_picks_within_shown_tags_and_shows_its_genres(fake_st, project, monkeypatch):
    ui.build_app(ui_config(), project)
    fake_st.change("Genre tags", ["1"])
    monkeypatch.setattr(ui.random, "choice", lambda pool: pool[-1])
    fake_st.widget("Random", "button")[2]["on_click"]()
    assert fake_st.session_state["query_album"] == "120"
    assert fake_st.session_state["genre_tags"] == ["1"] and fake_st.session_state["genre_tags_from_album"]


def test_app_renders_cards_and_experiments(fake_st, project):
    fake_st.session_state["query_album"] = "20"
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    assert not fake_st.widget("Search", "selectbox")[2]["index_passed"]
    html_ = page_html(fake_st)
    assert html_.count('class="as-card"') == 5 and 'class="as-query"' in html_
    parse(next(str(c[1][0]) for c in fake_st.calls("markdown") if 'class="as-card"' in str(c[1])))
    tracks = fake_st.calls("segmented_control")[0]
    assert tracks[2]["options"] == ["one", "three", "five", "half", "full"] and tracks[2]["value"] == "full"
    assert fake_st.widget("More options", "button")
    assert not fake_st.calls("dialog") and not fake_st.calls("expander:more options")
    assert len([c for c in fake_st.calls("image") if not c[0].startswith("tab:Data.")]) == 5   # RQ1 + RQ2
    assert any(str(c[1][0]).startswith("| tracks used") for c in fake_st.calls("markdown"))


def test_partial_setting_and_saved_seed_reach_retrieve(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "track_setting": "five", "opt_seed": 3})
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    assert "5 of 6" in page_html(fake_st) and ">3<" in page_html(fake_st)
    caption = next(c for c in fake_st.calls("caption") if "uses 5 of 6 tracks" in str(c[1]))
    assert "seed 3" in caption[1][0]


def test_more_options_opens_a_dialog_and_keeps_values(fake_st, project):
    fake_st.session_state["query_album"] = "20"
    fake_st.clicks["More options"] = True
    ui.build_app(ui_config(), project)
    assert fake_st.calls("dialog")
    inside = [c for c in fake_st.log if c[0].startswith("dialog:")]
    labels = {c[1][0] for c in inside if c[1]}
    assert {"Sampling seed", "Album vector", "Genre weight", "Hide albums by the same artist"} <= labels
    assert any("Surprise me" in str(c[1]) for c in inside)                  # surprise lives here
    assert fake_st.widget("Genre weight")[2]["disabled"] is True            # baseline: sound only
    # a change made in the dialog is saved under a key that survives the dialog closing
    fake_st.session_state["dlg_aggregation"] = "medoid"
    fake_st.session_state.pop("opt_aggregation")
    fake_st.session_state["opt_aggregation"] = "mean"
    ui.build_app(ui_config(), project)
    assert fake_st.session_state["opt_aggregation"] == "medoid"


def test_surprise_from_the_dialog_shows_on_the_page(fake_st, project, monkeypatch):
    real_open = ev.open_backend

    def open_with_fake(paths, root, choice="auto"):
        _, artifacts, cfg = real_open(paths, root, "baseline")
        return fake_full_backend(), artifacts, {"genre_weight": 0.5,
                                                "surprise": {"default_strategy": "surprise_b"}}
    monkeypatch.setattr(ev, "open_backend", open_with_fake)
    fake_st.session_state["query_album"] = "20"
    fake_st.clicks.update({"More options": True, "Surprise me": True})
    ui.build_app(ui_config(), project)
    assert fake_st.session_state["surprise_run"] == {"album_id": "20", "strategy": "surprise_b"}
    assert fake_st.widget("Genre weight")[2]["value"] == 0.5
    fake_st.clicks.clear()
    fake_st.log.clear()
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error")
    assert 'as-card-surprise' in page_html(fake_st)
    assert any("Surprise pick (strategy B)" in str(c[1]) for c in fake_st.calls("markdown"))
    fake_st.session_state["query_album"] = "30"                              # new album clears it
    ui.build_app(ui_config(), project)
    assert fake_st.session_state["surprise_run"] is None


def test_stale_genre_tags_are_dropped(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "genre_tags": ["999"]})
    ui.build_app(ui_config(), project)
    assert not fake_st.calls("error") and fake_st.session_state["genre_tags"] == []


def test_track_setting_resets_when_album_is_too_short(fake_st, project):
    fake_st.session_state.update({"query_album": "20", "track_setting": "seven"})
    ui.build_app(ui_config(), project)
    assert fake_st.session_state["track_setting"] == "full"


def test_surprise_buttons_return_the_clicked_strategy(fake_st):
    config = {"runtime": {"surprise_available": True, "default_strategy": None}}
    assert ui.render_surprise_controls(config) is None                    # nothing clicked
    fake_st.clicks[ui.SURPRISE_BUTTONS["surprise_b"]] = True
    assert ui.render_surprise_controls(config) == "surprise_b"
    assert all(fake_st.widget(label, "button")[2]["help"] for label in ui.SURPRISE_BUTTONS.values())
    assert fake_st.widget(ui.SURPRISE_BUTTONS["surprise_a"], "button")[0].startswith("popover:Surprise me.")
    fake_st.log.clear()
    assert ui.render_surprise_controls({"runtime": {"surprise_available": False}}) is None
    assert not fake_st.calls("button") and fake_st.calls("caption")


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