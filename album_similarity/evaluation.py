import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable
 
import numpy as np
 
from album_similarity.contracts import SCHEMA_VERSION, TABLE_COLUMNS, RetrievalRequest
from album_similarity.representation import _sort_id, build_sampling_plan
from album_similarity.utils import load_config, run_module, write_table
 
TOP_K = 5
SETTING_ORDER = ("one", "three", "five", "half", "full")
SURPRISE_STRATEGIES = ("surprise_a", "surprise_b")
EXPERIMENTS = ("stability", "diversity", "weight_sensitivity", "surprise_comparison")
 
 
@dataclass(frozen=True)
class Backend:
    """A retrieval implementation: retrieve(request, artifacts, config) -> RetrievalResponse
    and query_vector(request, artifacts) -> (vector [D], selected_track_ids)."""
    name: str
    retrieve: Callable
    query_vector: Callable
    supports_genre_and_surprise: bool
 
 
def baseline_backend():
    from album_similarity import baseline
    return Backend(baseline.NAME, baseline.retrieve, baseline.build_query_representation, False)
 
 
def shared_backend():
    from album_similarity import retrieval
    return Backend("shared_retrieval", retrieval.retrieve, retrieval.build_query_representation, True)
 
 
# --- metrics ------------------------------------------------------------------------
 
def compute_stability(partial_response, full_response, partial_vector, full_vector):
    """Return top5_overlap and embedding_cosine; raise ValueError for fewer than five
    candidates so the experiment can record a skipped case.
 
    Args:
        partial_response: RetrievalResponse produced using a partial query album.
        full_response: Full-query RetrievalResponse using the same candidates and exclusion
            rules.
        partial_vector: [D] embedding constructed from the sampled query tracks.
        full_vector: [D] embedding constructed from every usable query track.
 
    Returns:
        {"top5_overlap": |top5 partial ∩ top5 full| / 5 in {0, .2, ..., 1},
         "embedding_cosine": cosine between the two query vectors}
    """
    for label, response in (("partial", partial_response), ("full", full_response)):
        if len(response.results) < TOP_K:
            raise ValueError(f"{label} response has {len(response.results)} results, need {TOP_K}")
    partial_ids = {r.album_id for r in partial_response.results[:TOP_K]}
    full_ids = {r.album_id for r in full_response.results[:TOP_K]}
    a = np.asarray(partial_vector, dtype=np.float64)
    b = np.asarray(full_vector, dtype=np.float64)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(norms) or norms == 0:
        raise ValueError("query vectors must be finite and nonzero")
    return {
        "top5_overlap": len(partial_ids & full_ids) / TOP_K,
        "embedding_cosine": float(np.clip(a @ b / norms, -1.0, 1.0)),
    }
 
 
def compute_ranking_consistency(partial_ids, full_ids):
    """Take two ranked album ID lists; return rank correlation on shared candidates, or None
    when fewer than two are shared.
 
    Args:
        partial_ids: Ranked candidate album IDs returned for the partial query.
        full_ids: Ranked candidate album IDs returned for the full query.
 
    Returns:
        Spearman's rho in [-1, 1] over the albums both lists contain, comparing their
        order in each list; None when fewer than two albums are shared.
    """
    partial_ids, full_ids = list(partial_ids), list(full_ids)
    if len(set(partial_ids)) != len(partial_ids) or len(set(full_ids)) != len(full_ids):
        raise ValueError("ranked lists must not contain duplicates")
    full_set = set(full_ids)
    shared = [album for album in partial_ids if album in full_set]
    n = len(shared)
    if n < 2:
        return None
    shared_set = set(shared)
    full_order = {album: rank for rank, album in enumerate(a for a in full_ids if a in shared_set)}
    d_squared = sum((rank - full_order[album]) ** 2 for rank, album in enumerate(shared))
    return 1.0 - 6.0 * d_squared / (n * (n * n - 1))
 
 
# --- experiments --------------------------------------------------------------------
 
def select_query_albums(album_ids, config):
    """All albums, or a deterministic hash-ranked subset of max_query_albums."""
    limit = config.get("max_query_albums")
    if limit is None:
        return list(album_ids)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_query_albums must be null or a positive integer")
    ranked = sorted(album_ids, key=lambda a: hashlib.sha256(f"{config['seed']}|{a}".encode()).hexdigest())
    return sorted(ranked[:limit], key=_sort_id)
 
 
def _ids(response, k=TOP_K):
    return [result.album_id for result in response.results[:k]]
 
 
def _base_request(config, album_id, aggregation):
    return RetrievalRequest(
        query_album_id=album_id, aggregation=aggregation, track_setting="full",
        seed=config["seed"], genre_weight=float(config.get("primary_stability_genre_weight", 0.0)),
        top_k=TOP_K, exclude_same_artist=bool(config.get("exclude_same_artist", False)))
 
 
def run_stability_experiment(config, artifacts, backend=None, retrieval_config=None, progress=None):
    """Compare repeated partial-query retrieval with a full reference using identical
    candidates; return stability records and skip reasons.
 
    Args:
        config: Configuration dictionary for this workflow or operation.
        artifacts: Reusable retrieval artifacts dictionary; treat it as read-only.
        backend: Retrieval Backend; defaults to the audio-only baseline.
        retrieval_config: Config passed through to retrieve().
        progress: Optional callable(str) for progress messages.
 
    Returns:
        (rows, skipped). rows follow the stability table plus a ranking_consistency field
        (kept in memory for the summary; not a contract column). Partial and full queries
        share exclusion rules, so their candidate sets are identical by construction.
 
    Raises:
        RuntimeError: The backend sampled different tracks than the sampling plan, i.e.
            retrieve() does not follow the shared seed convention.
    """
    backend = backend or baseline_backend()
    albums = select_query_albums(artifacts["album_ids"], config)
    plan, unavailable = build_sampling_plan(
        [{"album_id": a, "valid_track_ids": artifacts["valid_track_ids"][a]} for a in albums],
        config["track_settings"], config["repeats"], config["seed"])
    plan_by_album = {}
    for row in plan:
        plan_by_album.setdefault(row["album_id"], []).append(row)
    skipped = [{"experiment": "stability", "album_id": u["album_id"], "track_setting": u["setting"],
                "reason": u["reason"]} for u in unavailable]
 
    rows = []
    for aggregation in config["aggregations"]:
        for done, album_id in enumerate(albums, start=1):
            full_request = _base_request(config, album_id, aggregation)
            full_response = backend.retrieve(full_request, artifacts, retrieval_config)
            full_vector, _ = backend.query_vector(full_request, artifacts)
            for plan_row in plan_by_album.get(album_id, []):
                if plan_row["setting"] == "full":
                    request, response, vector = full_request, full_response, full_vector
                else:
                    request = replace(full_request, track_setting=plan_row["setting"], seed=plan_row["seed"])
                    response = backend.retrieve(request, artifacts, retrieval_config)
                    vector, _ = backend.query_vector(request, artifacts)
                if sorted(response.selected_track_ids, key=_sort_id) != plan_row["selected_track_ids"]:
                    raise RuntimeError(
                        f"{backend.name} sampled {response.selected_track_ids} for album {album_id} "
                        f"{plan_row['setting']} seed {plan_row['seed']}, but the sampling plan has "
                        f"{plan_row['selected_track_ids']}. retrieve() must call "
                        "sample_tracks(valid_track_ids, request.track_setting, request.seed).")
                try:
                    metrics = compute_stability(response, full_response, vector, full_vector)
                except ValueError as exc:
                    skipped.append({"experiment": "stability", "album_id": album_id,
                                    "aggregation": aggregation, "track_setting": plan_row["setting"],
                                    "repeat_id": plan_row["repeat_id"], "reason": str(exc)})
                    continue
                rows.append({
                    "album_id": album_id, "aggregation": aggregation,
                    "track_setting": plan_row["setting"],
                    "actual_track_count": plan_row["actual_track_count"],
                    "repeat_id": plan_row["repeat_id"], "seed": plan_row["seed"],
                    "top5_overlap": metrics["top5_overlap"],
                    "embedding_cosine": metrics["embedding_cosine"],
                    "diversity": artifacts["diversity"][album_id],
                    "valid_track_count": len(artifacts["valid_track_ids"][album_id]),
                    "ranking_consistency": compute_ranking_consistency(_ids(response), _ids(full_response)),
                })
            if progress and (done % 500 == 0 or done == len(albums)):
                progress(f"stability [{aggregation}] {done}/{len(albums)} albums")
    return rows, skipped
 
 
def _spearman(x, y):
    """(rho, p) via scipy when available; p is None without scipy or for constant input."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None
    try:
        from scipy.stats import spearmanr
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)
    except ModuleNotFoundError:
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1]), None
 
 
def _album_means(stability_rows, metric):
    """{(aggregation, setting): {album_id: mean of metric over repeats}} skipping None."""
    sums = {}
    for row in stability_rows:
        value = row.get(metric)
        if value is None or value == "":
            continue
        key = (row["aggregation"], row["track_setting"])
        sums.setdefault(key, {}).setdefault(row["album_id"], []).append(float(value))
    return {key: {a: float(np.mean(v)) for a, v in albums.items()} for key, albums in sums.items()}
 
 
def _std(values):
    return float(np.std(values, ddof=1)) if len(values) >= 2 else None
 
 
def analyze_diversity_stability(stability_rows, config):
    """Aggregate repeats per album before analyzing diversity; return correlations, groups,
    methods, and sample sizes.
 
    Args:
        stability_rows: Stability table records containing per-album repeated observations.
        config: Configuration dictionary for this workflow or operation.
 
    Returns:
        JSON-serializable dict: methods, tertile_cutpoints, correlations (per aggregation
        and partial setting), groups (low/mid/high diversity), confounds, sample_sizes.
    """
    threshold = float(config.get("stability_threshold", 0.8))
    overlap = _album_means(stability_rows, "top5_overlap")
    cosine = _album_means(stability_rows, "embedding_cosine")
    diversity = {row["album_id"]: float(row["diversity"]) for row in stability_rows}
    track_count = {row["album_id"]: int(row["valid_track_count"]) for row in stability_rows
                   if "valid_track_count" in row}
    if not diversity:
        return {"methods": [], "correlations": [], "groups": [], "sample_sizes": {}, "confounds": {}}
 
    album_list = sorted(diversity, key=_sort_id)
    cut_low, cut_high = (float(q) for q in np.quantile([diversity[a] for a in album_list], [1 / 3, 2 / 3]))
 
    def tertile(album):
        value = diversity[album]
        return "low" if value <= cut_low else ("mid" if value <= cut_high else "high")
 
    correlations, groups = [], []
    for (aggregation, setting) in sorted(overlap, key=lambda k: (k[0], SETTING_ORDER.index(k[1]))):
        if setting == "full":
            continue
        albums = sorted(overlap[(aggregation, setting)], key=_sort_id)
        div = [diversity[a] for a in albums]
        for metric, table in (("top5_overlap", overlap), ("embedding_cosine", cosine)):
            values = [table[(aggregation, setting)][a] for a in albums]
            rho, p = _spearman(div, values)
            correlations.append({"aggregation": aggregation, "track_setting": setting, "metric": metric,
                                 "spearman_rho": rho, "p_value": p, "n_albums": len(albums)})
        for group in ("low", "mid", "high"):
            members = [a for a in albums if tertile(a) == group]
            ov = [overlap[(aggregation, setting)][a] for a in members]
            co = [cosine[(aggregation, setting)][a] for a in members]
            groups.append({
                "aggregation": aggregation, "track_setting": setting, "diversity_group": group,
                "n_albums": len(members),
                "mean_top5_overlap": float(np.mean(ov)) if ov else None, "std_top5_overlap": _std(ov),
                "mean_embedding_cosine": float(np.mean(co)) if co else None, "std_embedding_cosine": _std(co),
                f"share_overlap_at_least_{threshold}": float(np.mean([v >= threshold for v in ov])) if ov else None,
            })
 
    confound_rho, confound_p = _spearman([diversity[a] for a in album_list if a in track_count],
                                         [track_count[a] for a in album_list if a in track_count])
    return {
        "methods": [
            "Repeats are averaged within each album; every statistic treats one album as one observation.",
            "Correlation: Spearman rank correlation between album diversity and album-mean stability.",
            "Groups: diversity tertiles over the evaluated albums (cut points below).",
            f"Stable share: fraction of albums whose mean top-5 overlap is at least {threshold}.",
            "The full setting is excluded: it is the reference, so its stability is 1 by definition.",
            "Use top-5 overlap as the RQ2 outcome. Embedding cosine is partly circular here: with "
            "mean aggregation, one random track's cosine to the album mean averages exactly "
            "1 - diversity, so the one/mean correlation is near -1 by construction.",
            "See coverage: when a setting selects every track of an album (three on a 3-track "
            "album), stability is trivially 1; overlap_excluding_whole_album removes those albums.",
        ],
        "coverage": _coverage(stability_rows, overlap),
        "tertile_cutpoints": {"low_max": cut_low, "mid_max": cut_high},
        "correlations": correlations,
        "groups": groups,
        "confounds": {
            "diversity_vs_valid_track_count": {"spearman_rho": confound_rho, "p_value": confound_p,
                                               "n_albums": len(track_count)},
            "note": "If diversity tracks album size, 'three' observes a smaller fraction of larger "
                    "albums; compare with the 'half' setting, whose fraction is fixed.",
        },
        "sample_sizes": {"albums": len(album_list), "stability_rows": len(stability_rows)},
    }
 
 
def _coverage(stability_rows, overlap):
    """Per partial setting: albums where the setting selects every track, and mean album
    overlap with and without them."""
    whole = {}
    for row in stability_rows:
        if row["track_setting"] != "full" and "valid_track_count" in row \
                and int(row["actual_track_count"]) == int(row["valid_track_count"]):
            whole.setdefault((row["aggregation"], row["track_setting"]), set()).add(row["album_id"])
    out = []
    for (aggregation, setting) in sorted(overlap, key=lambda k: (k[0], SETTING_ORDER.index(k[1]))):
        if setting == "full":
            continue
        values = overlap[(aggregation, setting)]
        covered = whole.get((aggregation, setting), set())
        rest = [v for a, v in values.items() if a not in covered]
        out.append({"aggregation": aggregation, "track_setting": setting,
                    "albums_where_setting_is_whole_album": len(covered),
                    "mean_top5_overlap": float(np.mean(list(values.values()))),
                    "mean_top5_overlap_excluding_whole_album": float(np.mean(rest)) if rest else None,
                    "n_albums_excluding_whole_album": len(rest)})
    return out
 
 
def compare_aggregations(stability_rows):
    """RQ1: paired album-level comparison of medoid vs mean per partial setting."""
    try:
        from scipy.stats import wilcoxon
    except ModuleNotFoundError:
        wilcoxon = None
    out = []
    for metric in ("top5_overlap", "embedding_cosine"):
        means = _album_means(stability_rows, metric)
        for setting in SETTING_ORDER[:-1]:
            a, b = means.get(("mean", setting), {}), means.get(("medoid", setting), {})
            shared = sorted(set(a) & set(b), key=_sort_id)
            if not shared:
                continue
            diffs = np.array([b[x] - a[x] for x in shared])
            p = None
            if wilcoxon is not None and len(shared) >= 10 and np.any(diffs != 0):
                p = float(wilcoxon(diffs).pvalue)
            out.append({"metric": metric, "track_setting": setting, "n_albums": len(shared),
                        "mean_of_mean": float(np.mean([a[x] for x in shared])),
                        "mean_of_medoid": float(np.mean([b[x] for x in shared])),
                        "mean_difference_medoid_minus_mean": float(diffs.mean()),
                        "wilcoxon_p_value": p})
    return {"method": "Wilcoxon signed-rank test on album-level means, medoid minus mean.",
            "comparisons": out}
 
 
def run_weight_experiment(config, artifacts, backend=None, retrieval_config=None):
    """Sweep genre weights with other conditions fixed; return weight_sensitivity records and
    skip reasons.
 
    Each album/aggregation is queried with the full album at every weight in ascending
    order; top5_overlap_previous compares each weight's top-5 with the previous weight's.
    """
    backend = backend or baseline_backend()
    if not backend.supports_genre_and_surprise:
        return [], [{"experiment": "weight_sensitivity",
                     "reason": f"{backend.name} has no genre fusion; run with Person D's retrieve()"}]
    weights = sorted(float(w) for w in config["genre_weights"])
    if any(not 0.0 <= w <= 1.0 for w in weights) or len(set(weights)) != len(weights):
        raise ValueError("genre_weights must be distinct values in [0, 1]")
    retrieval_config = {**(retrieval_config or {}), "missing_genre_policy": "exclude"}
    availability = artifacts["has_genres"]
    labeled = {a for i, a in enumerate(artifacts["album_ids"])
               if (availability[a] if isinstance(availability, dict) else availability[i])}
    rows, skipped = [], []
    for aggregation in config["aggregations"]:
        for album_id in select_query_albums(artifacts["album_ids"], config):
            if album_id not in labeled:
                skipped.append({"experiment": "weight_sensitivity", "album_id": album_id,
                                "aggregation": aggregation, "reason": "query has no genre labels"})
                continue
            previous = None
            for weight in weights:
                request = replace(_base_request(config, album_id, aggregation), genre_weight=weight)
                response = backend.retrieve(request, artifacts, retrieval_config)
                if len(response.results) < TOP_K:
                    skipped.append({"experiment": "weight_sensitivity", "album_id": album_id,
                                    "aggregation": aggregation, "genre_weight": weight,
                                    "reason": f"{len(response.results)} results"})
                    previous = None
                    continue
                ids = _ids(response)
                genres = [r.genre_score for r in response.results[:TOP_K] if r.genre_score is not None]
                rows.append({
                    "album_id": album_id, "aggregation": aggregation, "genre_weight": weight,
                    "previous_genre_weight": previous[0] if previous else None,
                    "mean_audio_similarity_raw": float(np.mean([r.audio_similarity_raw for r in response.results[:TOP_K]])),
                    "mean_genre_score": float(np.mean(genres)) if genres else None,
                    "top5_overlap_previous": len(set(ids) & set(previous[1])) / TOP_K if previous else None,
                    "retrieved_album_ids": ids,
                })
                previous = (weight, ids)
    return rows, skipped
 
 
def run_surprise_experiment(config, artifacts, backend=None, retrieval_config=None):
    """Compare surprise_a/b, retaining empty cases and qualitative evaluation fields; return
    surprise_comparison records and skip reasons.
 
    Uses the first configured aggregation and the full album. top_k is the number of
    albums, so candidate_count is how many candidates pass the strategy's filter;
    the recommendation is the top-ranked one. evaluation_note is "no_candidates" for
    empty results and blank otherwise, for listening notes to be filled in by hand.
    """
    backend = backend or baseline_backend()
    if not backend.supports_genre_and_surprise:
        return [], [{"experiment": "surprise_comparison",
                     "reason": f"{backend.name} has no Surprise strategies; run with Person D's retrieve()"}]
    aggregation = config["aggregations"][0]
    genre_weight = float((retrieval_config or {}).get("genre_weight", 0.5))
    rows = []
    for album_id in select_query_albums(artifacts["album_ids"], config):
        for strategy in SURPRISE_STRATEGIES:
            request = replace(_base_request(config, album_id, aggregation), mode=strategy,
                              genre_weight=genre_weight, top_k=len(artifacts["album_ids"]))
            response = backend.retrieve(request, artifacts, retrieval_config)
            top = response.results[0] if response.results else None
            rows.append({
                "album_id": album_id, "strategy": strategy, "candidate_count": len(response.results),
                "recommended_album_id": top.album_id if top else "",
                "audio_similarity_raw": top.audio_similarity_raw if top else None,
                "genre_score": top.genre_score if top else None,
                "surprise_score": top.surprise_score if top else None,
                "evaluation_note": "" if top else "no_candidates",
            })
    return rows, []
 
 
# --- summary ------------------------------------------------------------------------
 
def _summarize(rows, experiment, group_of, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(group_of(row), {}).setdefault(row["album_id"], []).append(row)
    out = []
    for group, albums in groups.items():
        for metric in metrics:
            per_album = []
            for album_rows in albums.values():
                values = [float(r[metric]) for r in album_rows if r.get(metric) not in (None, "")]
                if values:
                    per_album.append(float(np.mean(values)))
            if per_album:
                out.append({"experiment": experiment, "metric": metric, "group": group,
                            "count": len(per_album), "mean": float(np.mean(per_album)),
                            "std": _std(per_album)})
    return out
 
 
def summarize_results(experiment_results):
    """Aggregate within albums before producing cross-album summary records; use ddof=1 for std
    and leave it empty for fewer than two observations.
 
    Groups: stability "<aggregation>/<setting>"; weight "<aggregation>/w=<weight>";
    surprise "<strategy>". count is the number of albums.
    """
    stability = sorted(experiment_results.get("stability", []),
                       key=lambda r: (r["aggregation"], SETTING_ORDER.index(r["track_setting"])))
    weights = sorted(experiment_results.get("weight_sensitivity", []),
                     key=lambda r: (r["aggregation"], r["genre_weight"]))
    surprise = sorted(experiment_results.get("surprise_comparison", []), key=lambda r: r["strategy"])
    surprise = [dict(r, has_recommendation=1.0 if r["recommended_album_id"] else 0.0) for r in surprise]
    return (
        _summarize(stability, "stability", lambda r: f"{r['aggregation']}/{r['track_setting']}",
                   ("top5_overlap", "embedding_cosine", "ranking_consistency"))
        + _summarize(weights, "weight_sensitivity", lambda r: f"{r['aggregation']}/w={r['genre_weight']}",
                     ("mean_audio_similarity_raw", "mean_genre_score", "top5_overlap_previous"))
        + _summarize(surprise, "surprise_comparison", lambda r: r["strategy"],
                     ("has_recommendation", "candidate_count", "audio_similarity_raw",
                      "genre_score", "surprise_score"))
    )
 
 
# --- plots --------------------------------------------------------------------------
# Reference palette (dataviz skill): categorical slots 1-3 validate for all pairs, so
# they are safe in scatter plots too; diversity tertiles use the sequential blue ramp.
 
SERIES = {"mean": "#257de0", "medoid": "#f47230", "surprise_a": "#257de0", "surprise_b": "#f47230"}
TERTILE = {"low": "#9dc8f7", "mid": "#338ced", "high": "#0f4a96"}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
 
 
def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 10, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "font.size": 10, "svg.hashsalt": "album-similarity",
        "font.family": _plot_font(),
    })
    return plt
 
 
PLOT_FONTS = ("Google Sans Code", "JetBrains Mono", "DejaVu Sans Mono")
 
 
def _plot_font():
    """First of PLOT_FONTS installed on this computer. matplotlib only sees installed fonts
    (not the app's web fonts) and warns for every text element when one is missing;
    DejaVu Sans Mono ships with matplotlib, so there is always a monospaced match."""
    from matplotlib import font_manager
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in PLOT_FONTS if family in installed), "monospace")
 
 
def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path
 
 
def _ci95(values):
    return 1.96 * np.std(values, ddof=1) / math.sqrt(len(values)) if len(values) >= 2 else 0.0
 
 
def plot_stability(stability_rows, output_dir):
    """Plot retrieval stability against observed track count or fraction; return generated
    image paths.
 
    stability_by_setting.png: album-level mean (95% CI) per setting, one panel per metric.
    stability_by_fraction.png: top-5 overlap against the fraction of the album observed.
    """
    if not stability_rows:
        return []
    plt = _pyplot()
    output_dir = Path(output_dir)
    paths = []
    settings = [s for s in SETTING_ORDER if any(r["track_setting"] == s for r in stability_rows)]
    aggregations = [a for a in ("mean", "medoid") if any(r["aggregation"] == a for r in stability_rows)]
 
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric, label in zip(axes, ("top5_overlap", "embedding_cosine"),
                                 ("Top-5 overlap with full album", "Cosine to full-album vector")):
        means = _album_means(stability_rows, metric)
        for offset, aggregation in zip((-0.06, 0.06), aggregations):
            ys = [np.mean(list(means[(aggregation, s)].values())) for s in settings]
            es = [_ci95(list(means[(aggregation, s)].values())) for s in settings]
            xs = np.arange(len(settings)) + offset
            ax.errorbar(xs, ys, yerr=es, color=SERIES[aggregation], lw=2, marker="o", ms=6,
                        capsize=3, label=aggregation)
        ax.set_xticks(range(len(settings)), settings)
        ax.set_xlabel("Tracks heard from the query album")
        ax.set_title(label)
    axes[0].set_ylim(0, 1.05)
    axes[1].legend(loc="lower right")
    fig.suptitle("How stable is retrieval when only part of the album is heard?",
                 color=INK, fontsize=12, x=0.01, ha="left")
    paths.append(_save(fig, output_dir / "stability_by_setting.png"))
 
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    bins = np.linspace(0, 1, 11)
    for aggregation in aggregations:
        per_album_bin = {}
        for r in stability_rows:
            if r["aggregation"] != aggregation or r["track_setting"] == "full":
                continue
            fraction = int(r["actual_track_count"]) / int(r["valid_track_count"])
            b = min(int(np.digitize(fraction, bins)) - 1, len(bins) - 2)
            per_album_bin.setdefault(b, {}).setdefault(r["album_id"], []).append(float(r["top5_overlap"]))
        xs, ys = [], []
        for b in sorted(per_album_bin):
            album_means = [np.mean(v) for v in per_album_bin[b].values()]
            if len(album_means) >= 10:
                xs.append((bins[b] + bins[b + 1]) / 2)
                ys.append(np.mean(album_means))
        ax.plot(xs, ys, color=SERIES[aggregation], lw=2, marker="o", ms=6, label=aggregation)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Fraction of the album's tracks heard")
    ax.set_ylabel("Mean top-5 overlap")
    ax.set_title("Stability against fraction observed (bins with at least 10 albums)", loc="left")
    ax.legend(loc="lower right")
    paths.append(_save(fig, output_dir / "stability_by_fraction.png"))
    return paths
 
 
def plot_diversity(stability_rows, analysis, output_dir):
    """Plot album diversity scatter plots and grouped stability curves; return generated image
    paths.
 
    diversity_scatter_<agg>.png: one panel per partial setting, album diversity against
        album-mean top-5 overlap, with Spearman rho in the title.
    diversity_groups.png: mean top-5 overlap per setting for each diversity tertile.
    """
    if not stability_rows or not analysis.get("groups"):
        return []
    plt = _pyplot()
    output_dir = Path(output_dir)
    paths = []
    overlap = _album_means(stability_rows, "top5_overlap")
    diversity = {r["album_id"]: float(r["diversity"]) for r in stability_rows}
    rho_of = {(c["aggregation"], c["track_setting"]): c["spearman_rho"]
              for c in analysis["correlations"] if c["metric"] == "top5_overlap"}
    partial = [s for s in SETTING_ORDER[:-1] if any(k[1] == s for k in overlap)]
    aggregations = sorted({k[0] for k in overlap})
 
    for aggregation in aggregations:
        fig, axes = plt.subplots(1, len(partial), figsize=(4 * len(partial), 3.6), sharey=True, squeeze=False, layout="constrained")
        for ax, setting in zip(axes[0], partial):
            values = overlap.get((aggregation, setting), {})
            albums = sorted(values, key=_sort_id)
            ax.scatter([diversity[a] for a in albums], [values[a] for a in albums],
                       s=9, color=SERIES[aggregation], alpha=0.35, linewidths=0)
            rho = rho_of.get((aggregation, setting))
            ax.set_title(f"{setting}  (Spearman rho = {rho:.2f})" if rho is not None else setting, loc="left")
            ax.set_xlabel("Album diversity (mean cosine distance)")
        axes[0][0].set_ylabel("Album-mean top-5 overlap")
        axes[0][0].set_ylim(-0.03, 1.03)
        fig.suptitle(f"Diversity vs stability ({aggregation} aggregation)",
                     color=INK, fontsize=12, x=0.01, ha="left")
        paths.append(_save(fig, output_dir / f"diversity_scatter_{aggregation}.png"))
 
    fig, axes = plt.subplots(1, len(aggregations), figsize=(5 * len(aggregations), 3.8),
                             sharey=True, squeeze=False, layout="constrained")
    cuts = analysis["tertile_cutpoints"]
    labels = {"low": f"low (<= {cuts['low_max']:.3f})", "mid": f"mid (<= {cuts['mid_max']:.3f})",
              "high": f"high (> {cuts['mid_max']:.3f})"}
    for ax, aggregation in zip(axes[0], aggregations):
        for group in ("low", "mid", "high"):
            points = [g for g in analysis["groups"]
                      if g["aggregation"] == aggregation and g["diversity_group"] == group
                      and g["mean_top5_overlap"] is not None]
            points.sort(key=lambda g: SETTING_ORDER.index(g["track_setting"]))
            xs = [partial.index(g["track_setting"]) for g in points]   # tick positions, not global order
            ax.plot(xs, [g["mean_top5_overlap"] for g in points], color=TERTILE[group], lw=2,
                    marker="o", ms=6, label=labels[group])
        ax.set_xticks(range(len(partial)), partial)
        ax.set_title(f"{aggregation} aggregation", loc="left")
        ax.set_xlabel("Tracks heard from the query album")
    axes[0][0].set_ylabel("Mean top-5 overlap")
    axes[0][0].set_ylim(0, 1.05)
    axes[0][-1].legend(title="Diversity tertile", loc="lower right")
    fig.suptitle("Stability by album diversity", color=INK, fontsize=12, x=0.01, ha="left")
    paths.append(_save(fig, output_dir / "diversity_groups.png"))
    return paths
 
 
def plot_weight_sensitivity(weight_rows, output_dir):
    """Plot audio/genre consistency and ranking changes across weights; return generated image
    paths."""
    if not weight_rows:
        return []
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    panels = (("mean_audio_similarity_raw", "Mean audio cosine of top-5"),
              ("mean_genre_score", "Mean genre score of top-5"),
              ("top5_overlap_previous", "Top-5 overlap with previous weight"))
    for ax, (metric, title) in zip(axes, panels):
        for aggregation in sorted({r["aggregation"] for r in weight_rows}):
            per = {}
            for r in weight_rows:
                if r["aggregation"] == aggregation and r[metric] not in (None, ""):
                    per.setdefault(float(r["genre_weight"]), {}).setdefault(r["album_id"], []).append(float(r[metric]))
            ws = sorted(per)
            ys = [np.mean([np.mean(v) for v in per[w].values()]) for w in ws]
            ax.plot(ws, ys, color=SERIES.get(aggregation, INK), lw=2, marker="o", ms=6, label=aggregation)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Genre weight")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Sensitivity to the genre weight", color=INK, fontsize=12, x=0.01, ha="left")
    return [_save(fig, Path(output_dir) / "weight_sensitivity.png")]
 
 
def plot_surprise_comparison(surprise_rows, output_dir):
    """Compare cross-modal score distributions and candidate availability for strategies A and
    B; return generated image paths."""
    if not surprise_rows:
        return []
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    strategies = [s for s in SURPRISE_STRATEGIES if any(r["strategy"] == s for r in surprise_rows)]
    scores = [[float(r["surprise_score"]) for r in surprise_rows
               if r["strategy"] == s and r["surprise_score"] not in (None, "")] for s in strategies]
    parts = axes[0].boxplot([v if v else [np.nan] for v in scores], widths=0.5, patch_artist=True)
    for patch, s in zip(parts["boxes"], strategies):
        patch.set(facecolor=SERIES[s], alpha=0.6, edgecolor=SERIES[s])
    axes[0].set_xticks(range(1, len(strategies) + 1), strategies)
    axes[0].set_title("Surprise score of the recommendation", loc="left")
    rates = [np.mean([bool(r["recommended_album_id"]) for r in surprise_rows if r["strategy"] == s])
             for s in strategies]
    axes[1].bar(strategies, rates, color=[SERIES[s] for s in strategies], width=0.5)
    for i, rate in enumerate(rates):
        axes[1].annotate(f"{rate:.0%}", (i, rate), xytext=(0, 4), textcoords="offset points",
                         ha="center", color=INK)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Queries with at least one candidate", loc="left")
    fig.suptitle("Surprise Me - strategy A vs B", color=INK, fontsize=12, x=0.01, ha="left")
    return [_save(fig, Path(output_dir) / "surprise_comparison.png")]
 
 
def plot_results(experiment_results, output_dir):
    """Coordinate plot functions and return all generated image paths without recomputing
    retrieval."""
    return (plot_stability(experiment_results.get("stability", []), output_dir)
            + plot_diversity(experiment_results.get("stability", []),
                             experiment_results.get("analysis", {}).get("diversity", {}), output_dir)
            + plot_weight_sensitivity(experiment_results.get("weight_sensitivity", []), output_dir)
            + plot_surprise_comparison(experiment_results.get("surprise_comparison", []), output_dir))
 
 
# --- orchestration ------------------------------------------------------------------
 
def _validate_config(config):
    unknown = [e for e in config.get("experiments", []) if e not in EXPERIMENTS]
    if unknown or not config.get("experiments"):
        raise ValueError(f"experiments must be a nonempty subset of {EXPERIMENTS}")
    if "diversity" in config["experiments"] and "stability" not in config["experiments"]:
        raise ValueError("the diversity analysis needs the stability experiment")
    if config.get("retrieval_backend", "auto") not in ("auto", "shared", "baseline"):
        raise ValueError("retrieval_backend must be auto, shared, or baseline")
    if not 0.0 <= float(config.get("primary_stability_genre_weight", 0.0)) <= 1.0:
        raise ValueError("primary_stability_genre_weight must be in [0, 1]")
    select_query_albums([], config)
 
 
def run_experiments(config, artifacts, backend=None, retrieval_config=None, progress=None):
    """Coordinate stability, diversity, weight, and surprise experiments; return contracted
    tables, analysis, and skipped cases."""
    _validate_config(config)
    backend = backend or baseline_backend()
    selected = config["experiments"]
    results = {"stability": [], "weight_sensitivity": [], "surprise_comparison": [],
               "analysis": {}, "skipped": [], "backend": backend.name}
    if "stability" in selected:
        rows, skipped = run_stability_experiment(config, artifacts, backend, retrieval_config, progress)
        results["stability"] = rows
        results["skipped"] += skipped
        results["analysis"]["rq1_aggregation"] = compare_aggregations(rows)
    if "diversity" in selected:
        results["analysis"]["diversity"] = analyze_diversity_stability(results["stability"], config)
    if "weight_sensitivity" in selected:
        rows, skipped = run_weight_experiment(config, artifacts, backend, retrieval_config)
        results["weight_sensitivity"], results["skipped"] = rows, results["skipped"] + skipped
    if "surprise_comparison" in selected:
        rows, skipped = run_surprise_experiment(config, artifacts, backend, retrieval_config)
        results["surprise_comparison"], results["skipped"] = rows, results["skipped"] + skipped
    results["summary"] = summarize_results(results)
    return results
 
 
def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
 
 
def _project(rows, table):
    return [{column: row[column] for column in TABLE_COLUMNS[table]} for row in rows]
 
 
def save_experiment_results(results, config, output_dir):
    """Write the config snapshot, metric CSV files, analysis.json, and manifest; return the
    manifest dictionary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
 
    def dump(name, payload):
        (output_dir / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        files.append(name)
 
    dump("config.json", config)
    for table in ("stability", "weight_sensitivity", "surprise_comparison"):
        write_table(output_dir / f"{table}.csv", table, _project(results.get(table, []), table))
        files.append(f"{table}.csv")
    write_table(output_dir / "summary.csv", "summary", results.get("summary", []))
    files.append("summary.csv")
    dump("analysis.json", results.get("analysis", {}))
    dump("skipped.json", results.get("skipped", []))
    for figure in results.get("figures", []):
        files.append(Path(figure).relative_to(output_dir).as_posix())
 
    skipped_by = {}
    for item in results.get("skipped", []):
        skipped_by[item["experiment"]] = skipped_by.get(item["experiment"], 0) + 1
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "module": "evaluation",
        "retrieval_backend": results.get("backend"),
        "counts": {table: len(results.get(table, [])) for table in
                   ("stability", "weight_sensitivity", "surprise_comparison", "summary")},
        "skipped_by_experiment": dict(sorted(skipped_by.items())),
        "representation_manifest_sha256": results.get("representation_manifest_sha256"),
        "files": {name: _sha256(output_dir / name) for name in files},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
 
 
def load_backend(config, project_root):
    """Return (backend, artifacts, retrieval_config) following config['retrieval_backend']."""
    return open_backend(config["paths"], project_root, config.get("retrieval_backend", "auto"))
 
 
def open_backend(paths, project_root, choice="auto"):
    """Shared by evaluation and the UI. paths needs representation_dir, prepared_dir,
    embeddings_dir, and optionally retrieval_config. choice: auto | shared | baseline."""
    if choice not in ("auto", "shared", "baseline"):
        raise ValueError("retrieval_backend must be auto, shared, or baseline")
    root = Path(project_root)
    retrieval_config = {}
    if paths.get("retrieval_config"):
        retrieval_config, _ = load_config(root / paths["retrieval_config"], "retrieval")
    if choice in ("auto", "shared"):
        from album_similarity import retrieval
        try:
            artifacts = retrieval.load_retrieval_artifacts(
                root / paths["representation_dir"], root / paths["prepared_dir"])
            # Probe once, so a half-finished retrieval module falls back here, not mid-run.
            probe = RetrievalRequest(query_album_id=artifacts["album_ids"][0], genre_weight=0.0)
            retrieval.retrieve(probe, artifacts, retrieval_config)
            return shared_backend(), artifacts, retrieval_config
        except NotImplementedError:
            if choice == "shared":
                raise
    from album_similarity.baseline import load_baseline_artifacts
    artifacts = load_baseline_artifacts(root / paths["representation_dir"], root / paths["prepared_dir"],
                                        root / paths["embeddings_dir"])
    return baseline_backend(), artifacts, retrieval_config
 
 
def _check_matches_representation(config, manifest):
    """The experiment regenerates the sampling plan; it must be the one that was saved."""
    rep = manifest.get("config", {})
    for key in ("seed", "repeats"):
        if rep.get(key) != config[key]:
            raise ValueError(f"evaluation {key}={config[key]} but representations were built with "
                             f"{key}={rep.get(key)}; align configs/evaluation.yaml with representation.yaml")
    missing = set(config["track_settings"]) - set(rep.get("track_settings", []))
    if missing:
        raise ValueError(f"track_settings {sorted(missing)} were not in the representation run")
    missing = set(config["aggregations"]) - set(rep.get("aggregations", []))
    if missing:
        raise ValueError(f"aggregations {sorted(missing)} were not built by the representation run")
 
 
def run_pipeline(config, project_root):
    """Run experiments from the CLI: explicitly load artifacts, call shared retrieval and
    experiment functions, save results and plots, and return the manifest."""
    _validate_config(config)
    root = Path(project_root)
    manifest_path = root / config["paths"]["representation_dir"] / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} missing; run python -m album_similarity.representation first")
    _check_matches_representation(config, json.loads(manifest_path.read_text(encoding="utf-8")))
    backend, artifacts, retrieval_config = load_backend(config, root)
    print(f"retrieval backend: {backend.name}")
    results = run_experiments(config, artifacts, backend, retrieval_config, progress=print)
    output_dir = root / config["paths"]["output_dir"]
    results["figures"] = [str(p) for p in plot_results(results, output_dir / "figures")]
    results["representation_manifest_sha256"] = _sha256(manifest_path)
    manifest = save_experiment_results(results, config, output_dir)
    print(f"rows: {manifest['counts']}")
    print(f"skipped: {manifest['skipped_by_experiment']}")
    print(f"written to: {config['paths']['output_dir']}")
    return manifest
 
 
def main(argv=None):
    """The sole CLI entry point; supports --config, --help, and --check-config.
 
    Args:
        argv: Command-line argument list, or None to use the process arguments.
    """
    return run_module("evaluation", run_pipeline, argv)
 
 
if __name__ == "__main__":
    main()
