import hashlib
import json
import math
from pathlib import Path

import numpy as np

from album_similarity.contracts import SCHEMA_VERSION
from album_similarity.utils import load_indexed_vectors, read_table, run_module, write_table

AGGREGATIONS = ("mean", "medoid")
MATRIX_FILE = "album_embeddings_{method}.npy"

TRACK_SETTINGS = ("one", "three", "five", "half", "full")

# Tolerance for treating two medoid candidates' total distances as tied. Totals are
# computed in float64 from float32 inputs, so differences below this are rounding noise.
_MEDOID_TIE_TOLERANCE = 1e-6
_UNIT_NORM_TOLERANCE = 1e-3


def _sort_id(value):
    """Order IDs numerically when numeric, otherwise lexically; same rule as data._sort_id."""
    return (0, int(value)) if value.isdigit() else (1, value)


def _check_embeddings(track_embeddings):
    """Validate the shared precondition: nonempty, 2-D, float32, finite, unit-norm rows."""
    if not isinstance(track_embeddings, np.ndarray):
        raise TypeError("track_embeddings must be a NumPy array")
    if track_embeddings.ndim != 2 or track_embeddings.shape[0] == 0 or track_embeddings.shape[1] == 0:
        raise ValueError(f"track_embeddings must be a nonempty [N,D] matrix, got {track_embeddings.shape}")
    if track_embeddings.dtype != np.float32:
        raise ValueError(f"track_embeddings must be float32, got {track_embeddings.dtype}")
    if not np.isfinite(track_embeddings).all():
        raise ValueError("track_embeddings contains non-finite values")
    norms = np.linalg.norm(track_embeddings.astype(np.float64), axis=1)
    if not np.all(np.abs(norms - 1.0) <= _UNIT_NORM_TOLERANCE):
        raise ValueError(
            "track_embeddings rows must be L2-normalized "
            f"(norms range {norms.min():.4f}..{norms.max():.4f}); run python -m album_similarity.adapt_embeddings"
        )


def _check_track_ids(track_ids, expected_length=None):
    """Validate a list of unique, nonempty string IDs, optionally of a given length."""
    if isinstance(track_ids, str):
        raise TypeError("track_ids must be a sequence of strings, not a single string")
    track_ids = list(track_ids)
    if not all(isinstance(tid, str) and tid for tid in track_ids):
        raise ValueError("track_ids must be nonempty strings")
    if len(track_ids) != len(set(track_ids)):
        raise ValueError("track_ids must be unique")
    if expected_length is not None and len(track_ids) != expected_length:
        raise ValueError(f"expected {expected_length} track_ids, got {len(track_ids)}")
    return track_ids


def load_representation_inputs(albums_path, embeddings_dir, genre_index_path):
    """Explicitly load albums, successful track embeddings and index, and genre availability;
    return inputs joinable by ID.

    Args:
        albums_path: Path to the prepared albums CSV file.
        embeddings_dir: Directory containing track embeddings, their index, and manifest.
        genre_index_path: Path to the album genre index CSV file.

    Returns:
        Dictionary with keys:
            albums            list of album records (albums table, list columns decoded)
            track_ids         list[str], row order of track_embeddings
            track_embeddings  float32 [N,D], unit-norm rows
            track_row         dict track_id -> row in track_embeddings
            genre_index       list of album_genre_index records
            source_files      dict name -> resolved path, for the manifest

    Raises:
        FileNotFoundError: A required input is missing.
        ValueError: An input violates its contract, or a track marked failed in
            extraction_status.csv still has an embedding row.
    """
    embeddings_dir = Path(embeddings_dir)
    matrix_path = embeddings_dir / "track_embeddings.npy"
    index_path = embeddings_dir / "track_index.csv"
    status_path = embeddings_dir / "extraction_status.csv"
    for path in (Path(albums_path), matrix_path, index_path, Path(genre_index_path)):
        if not path.is_file():
            hint = " (run python -m album_similarity.adapt_embeddings)" if path.parent == embeddings_dir else ""
            raise FileNotFoundError(f"missing input: {path}{hint}")

    albums = read_table(albums_path, "albums")
    if not albums:
        raise ValueError(f"{albums_path} has no rows; rerun the data module and check quality_report.json")
    track_ids, track_embeddings = load_indexed_vectors(matrix_path, index_path, "track_id")
    _check_embeddings(track_embeddings)
    genre_index = read_table(genre_index_path, "album_genre_index")

    if status_path.is_file():
        failed = {row["track_id"] for row in read_table(status_path, "extraction_status")
                  if row["status"] != "ok"}
        leaked = failed.intersection(track_ids)
        if leaked:
            raise ValueError(f"tracks marked failed still have embeddings: {sorted(leaked)[:5]}")

    return {
        "albums": albums,
        "track_ids": track_ids,
        "track_embeddings": track_embeddings,
        "track_row": {track_id: row for row, track_id in enumerate(track_ids)},
        "genre_index": genre_index,
        "source_files": {
            "albums": str(albums_path),
            "track_embeddings": str(matrix_path),
            "track_index": str(index_path),
            "extraction_status": str(status_path) if status_path.is_file() else None,
            "album_genre_index": str(genre_index_path),
        },
    }


def filter_eligible_albums(albums, track_ids, genre_index, min_tracks):
    """Filter albums using the intersection with successful track IDs; return (eligible album
    records, exclusion records).

    Args:
        albums: Album records containing track IDs, artist IDs, and genre metadata.
        track_ids: String track IDs aligned with the relevant records or embedding rows.
        genre_index: Album genre index records with row_index, album_id, and has_genres.
        min_tracks: Agreed minimum number of usable tracks required per album.

    Returns:
        (eligible, exclusions).
        eligible: eligible_albums records sorted by album_id (numeric order), with
            valid_track_ids in numeric order and has_genres as a bool. Albums without
            genres stay eligible; retrieval reports their genre score as None.
        exclusions: one {"album_id", "reason", "valid_track_count"} per dropped album.
            Reasons: too_few_valid_tracks, missing_from_genre_index.
    """
    if type(min_tracks) is not int or min_tracks < 1:
        raise ValueError(f"min_tracks must be a positive integer, got {min_tracks!r}")
    available = set(track_ids)
    has_genres = {}
    for row in genre_index:
        flag = row["has_genres"]
        if isinstance(flag, str):
            if flag not in ("true", "false"):
                raise ValueError(f"has_genres must be true/false, got {flag!r}")
            flag = flag == "true"
        has_genres[row["album_id"]] = flag

    eligible, exclusions = [], []
    seen = set()
    for album in albums:
        album_id = album["album_id"]
        if album_id in seen:
            raise ValueError(f"duplicate album_id in albums: {album_id}")
        seen.add(album_id)
        valid = sorted((tid for tid in album["track_ids"] if tid in available), key=_sort_id)
        if len(valid) < min_tracks:
            exclusions.append({"album_id": album_id, "reason": "too_few_valid_tracks",
                               "valid_track_count": len(valid)})
        elif album_id not in has_genres:
            exclusions.append({"album_id": album_id, "reason": "missing_from_genre_index",
                               "valid_track_count": len(valid)})
        else:
            eligible.append({"album_id": album_id, "valid_track_ids": valid,
                             "valid_track_count": len(valid), "has_genres": has_genres[album_id]})
    eligible.sort(key=lambda row: _sort_id(row["album_id"]))
    exclusions.sort(key=lambda row: _sort_id(row["album_id"]))
    return eligible, exclusions


def aggregate_mean(track_embeddings):
    """Take a nonempty float32 [N,D] matrix of normalized tracks; return an L2-normalized [D]
    mean embedding.

    Args:
        track_embeddings: Nonempty float32 [N,D] matrix of finite, L2-normalized track
            embeddings.

    Returns:
        float32 [D] unit vector.

    Raises:
        ValueError: The input violates the precondition, or the tracks cancel out to a
            zero mean (which has no direction to normalize).
    """
    _check_embeddings(track_embeddings)
    mean = track_embeddings.astype(np.float64).mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm <= 1e-12:
        raise ValueError("mean embedding has zero norm; tracks cancel out")
    return (mean / norm).astype(np.float32)


def aggregate_medoid(track_embeddings, track_ids):
    """Select the track minimizing total cosine distance, breaking ties by track_id; return its
    original [D] embedding.

    Args:
        track_embeddings: Nonempty float32 [N,D] matrix of finite, L2-normalized track
            embeddings.
        track_ids: String track IDs aligned with the relevant records or embedding rows.

    Returns:
        float32 [D] copy of the medoid track's own embedding (already unit-norm).

    Notes:
        With unit-norm rows, cosine distance is 1 - dot product, so the medoid is the row
        whose dot products with all rows sum highest. Totals within _MEDOID_TIE_TOLERANCE
        count as tied; ties go to the smallest track_id under _sort_id. Two-track albums
        always tie (the distance is symmetric), so their medoid is the smaller ID.
    """
    _check_embeddings(track_embeddings)
    track_ids = _check_track_ids(track_ids, expected_length=len(track_embeddings))
    vectors = track_embeddings.astype(np.float64)
    total_distance = (1.0 - vectors @ vectors.T).sum(axis=1)
    best = total_distance.min()
    tied = np.flatnonzero(total_distance <= best + _MEDOID_TIE_TOLERANCE)
    chosen = min(tied, key=lambda row: _sort_id(track_ids[row]))
    return track_embeddings[chosen].copy()


def aggregate(track_embeddings, method="mean", track_ids=None):
    """Return a [D] embedding using the selected aggregation method. Medoid requires aligned
    track_ids to avoid relying on incidental row order.

    Args:
        track_embeddings: Nonempty float32 [N,D] matrix of finite, L2-normalized track
            embeddings.
        method: Aggregation method: mean or medoid.
        track_ids: String track IDs aligned with the relevant records or embedding rows.

    Raises:
        ValueError: Unknown method, or medoid requested without track_ids.
    """
    if method == "mean":
        if track_ids is not None:
            _check_track_ids(track_ids, expected_length=len(track_embeddings))
        return aggregate_mean(track_embeddings)
    if method == "medoid":
        if track_ids is None:
            raise ValueError("medoid aggregation requires aligned track_ids")
        return aggregate_medoid(track_embeddings, track_ids)
    raise ValueError(f"unknown aggregation method: {method!r}")


def resolve_track_count(track_count, setting):
    """Map one/three/half/full to an integer count; round half upward and raise ValueError when
    three tracks are unavailable.

    Args:
        track_count: Number of usable tracks available in the album.
        setting: Requested track setting: one, three, half, or full.

    Returns:
        one -> 1, three -> 3, five -> 5, half -> ceil(track_count / 2), full -> track_count.

    Raises:
        ValueError: Unknown setting, a nonpositive count, or too few tracks for the three
            (3) or five (5) setting.
    """
    if type(track_count) is not int or track_count < 1:
        raise ValueError(f"track_count must be a positive integer, got {track_count!r}")
    if setting == "one":
        return 1
    if setting == "three":
        if track_count < 3:
            raise ValueError(f"setting 'three' needs at least 3 tracks, album has {track_count}")
        return 3
    if setting == "five":
        if track_count < 5:
            raise ValueError(f"setting 'five' needs at least 5 tracks, album has {track_count}")
        return 5
    if setting == "half":
        return math.ceil(track_count / 2)
    if setting == "full":
        return track_count
    raise ValueError(f"unknown track setting: {setting!r}")


def derive_sampling_seed(global_seed, album_id, setting, repeat_id):
    """Derive a nonnegative integer seed using a stable digest, independent of built-in hash
    and process random state.

    Args:
        global_seed: Nonnegative base seed shared by the experiment.
        album_id: String album ID used to derive a reproducible sampling seed.
        setting: Requested track setting: one, three, half, or full.
        repeat_id: Index of the repeated sampling observation.

    Returns:
        Integer in [0, 2**63): the first 8 bytes of a SHA-256 digest, top bit cleared.

    Notes:
        Python's built-in hash() is salted per process for strings, so it would give
        different seeds on every run. SHA-256 gives the same seed on every machine.
    """
    if type(global_seed) is not int or global_seed < 0:
        raise ValueError("global_seed must be a nonnegative integer")
    if not isinstance(album_id, str) or not album_id:
        raise ValueError("album_id must be a nonempty string")
    if setting not in TRACK_SETTINGS:
        raise ValueError(f"unknown track setting: {setting!r}")
    if type(repeat_id) is not int or repeat_id < 0:
        raise ValueError("repeat_id must be a nonnegative integer")
    key = f"{global_seed}|{album_id}|{setting}|{repeat_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def sample_tracks(track_ids, setting, seed):
    """Sort by track_id before sampling without replacement; return selected_track_ids without
    modifying the input.

    Args:
        track_ids: String track IDs aligned with the relevant records or embedding rows.
        setting: Requested track setting: one, three, half, or full.
        seed: Nonnegative integer seed for deterministic sampling.

    Returns:
        New list of selected IDs in canonical (_sort_id) order. The full setting returns
        every track without drawing random numbers.

    Raises:
        ValueError: Invalid IDs, setting, or seed, or too few tracks for the setting.
    """
    canonical = sorted(_check_track_ids(track_ids), key=_sort_id)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    count = resolve_track_count(len(canonical), setting)
    if count == len(canonical):
        return canonical
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(canonical), size=count, replace=False))
    return [canonical[i] for i in chosen]


def build_sampling_plan(albums, settings, repeats, seed):
    """Return (sampling_plan records, unavailable_settings records) for all albums; include
    only one full row per album.

    Args:
        albums: Album records containing track IDs, artist IDs, and genre metadata.
        settings: Track settings to include in the sampling plan.
        repeats: Number of random repetitions for partial-track settings.
        seed: Nonnegative integer seed for deterministic sampling.

    Returns:
        (plan, unavailable).
        plan: sampling_plan records. full gets one row (repeat_id 0); every other
            setting gets `repeats` rows. Each row stores its derived seed, so any row can
            be regenerated on its own with sample_tracks.
        unavailable: one {"album_id", "setting", "reason", "valid_track_count"} per
            album/setting pair that cannot be sampled (e.g. three on a 2-track album).

    Notes:
        Albums are eligible_albums records (valid_track_ids is used). When a setting
        already selects every track (three on a 3-track album), its repeats are
        identical; they are kept so every album has the same number of rows per setting.
    """
    settings = list(settings)
    unknown = [s for s in settings if s not in TRACK_SETTINGS]
    if unknown:
        raise ValueError(f"unknown track settings: {unknown}")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    plan, unavailable = [], []
    for album in albums:
        album_id = album["album_id"]
        valid = album["valid_track_ids"]
        for setting in settings:
            repeat_ids = [0] if setting == "full" else range(repeats)
            try:
                resolve_track_count(len(valid), setting)
            except ValueError as exc:
                unavailable.append({"album_id": album_id, "setting": setting,
                                    "reason": str(exc), "valid_track_count": len(valid)})
                continue
            for repeat_id in repeat_ids:
                derived = derive_sampling_seed(seed, album_id, setting, repeat_id)
                selected = sample_tracks(valid, setting, derived)
                plan.append({"album_id": album_id, "setting": setting, "repeat_id": repeat_id,
                             "seed": derived, "selected_track_ids": selected,
                             "actual_track_count": len(selected)})
    return plan, unavailable


def compute_diversity(track_embeddings):
    """Return the mean cosine distance from tracks to the full-album mean center, independent
    of the retrieval aggregation method.

    Args:
        track_embeddings: Nonempty float32 [N,D] matrix of finite, L2-normalized track
            embeddings. Pass ALL of the album's usable tracks, not a sample.

    Returns:
        Python float in [0, 2]; 0.0 for a single-track album. Raw cosine distance, not
        rescaled, so it matches the album_stats column diversity_mean_cosine_distance.
    """
    center = aggregate_mean(track_embeddings).astype(np.float64)
    distances = 1.0 - track_embeddings.astype(np.float64) @ center
    return float(np.clip(distances, 0.0, 2.0).mean())


def build_album_representations(inputs, config):
    """Build mean/medoid matrices, diversity, and sampling plans for a common eligible album
    set; return artifacts and exclusion reasons.

    Args:
        inputs: Representation input dictionary loaded and joinable by explicit IDs.
        config: Configuration dictionary for this workflow or operation.

    Returns:
        Dictionary with keys:
            album_ids             list[str]; row i of every matrix is album_ids[i]
            matrices              dict method -> float32 [A,D]
            eligible              eligible_albums records, same order as album_ids
            album_stats           album_stats records, same order as album_ids
            sampling_plan         sampling_plan records
            excluded_albums       albums dropped before building, with reasons
            unavailable_settings  album/setting pairs the plan could not sample
    """
    _validate_config(config)
    eligible, excluded = filter_eligible_albums(
        inputs["albums"], inputs["track_ids"], inputs["genre_index"], config["min_tracks"])
    if not eligible:
        raise ValueError("no eligible albums; check min_tracks and that albums.csv matches the embeddings")

    vectors, track_row = inputs["track_embeddings"], inputs["track_row"]
    methods = list(config["aggregations"])
    album_ids, stats = [], []
    rows = {method: [] for method in methods}
    for album in eligible:
        valid = album["valid_track_ids"]
        album_vectors = vectors[[track_row[tid] for tid in valid]]
        for method in methods:
            rows[method].append(aggregate(album_vectors, method, valid))
        album_ids.append(album["album_id"])
        stats.append({"album_id": album["album_id"], "valid_track_count": len(valid),
                      "diversity_mean_cosine_distance": compute_diversity(album_vectors)})

    plan, unavailable = build_sampling_plan(
        eligible, config["track_settings"], config["repeats"], config["seed"])
    return {
        "album_ids": album_ids,
        "matrices": {method: np.stack(rows[method]).astype(np.float32) for method in methods},
        "eligible": eligible,
        "album_stats": stats,
        "sampling_plan": plan,
        "excluded_albums": excluded,
        "unavailable_settings": unavailable,
        "source_files": inputs.get("source_files", {}),
    }


def save_representations(representations, config, output_dir):
    """Write album matrices, shared index, eligible albums, statistics, sampling plan, and
    manifest; return the manifest dictionary.

    Args:
        representations: Representation outputs: shared album index, matrices, statistics,
            and sampling plan.
        config: Configuration dictionary for this workflow or operation.
        output_dir: Destination directory for the artifacts produced by this operation.

    Notes:
        Output is byte-identical across runs with the same inputs and config: no
        timestamps or absolute paths go into any file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    album_ids = representations["album_ids"]
    files = {}

    write_table(output_dir / "album_index.csv", "album_index",
                [{"row_index": i, "album_id": a} for i, a in enumerate(album_ids)])
    files["album_index"] = "album_index.csv"
    for method, matrix in representations["matrices"].items():
        if matrix.shape[0] != len(album_ids):
            raise ValueError(f"{method} matrix rows do not match album_index")
        name = MATRIX_FILE.format(method=method)
        np.save(output_dir / name, matrix, allow_pickle=False)
        files[f"album_embeddings_{method}"] = name
    write_table(output_dir / "eligible_albums.csv", "eligible_albums", representations["eligible"])
    files["eligible_albums"] = "eligible_albums.csv"
    write_table(output_dir / "album_stats.csv", "album_stats", representations["album_stats"])
    files["album_stats"] = "album_stats.csv"
    write_table(output_dir / "sampling_plan.csv", "sampling_plan", representations["sampling_plan"])
    files["sampling_plan"] = "sampling_plan.csv"
    (output_dir / "exclusions.json").write_text(json.dumps({
        "excluded_albums": representations["excluded_albums"],
        "unavailable_settings": representations["unavailable_settings"],
    }, indent=2) + "\n", encoding="utf-8")
    files["exclusions"] = "exclusions.json"

    diversity = np.array([row["diversity_mean_cosine_distance"] for row in representations["album_stats"]])
    reasons = {}
    for row in representations["excluded_albums"]:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "module": "representation",
        "config": config,
        "source_files": representations.get("source_files", {}),
        "counts": {
            "eligible_albums": len(album_ids),
            "excluded_albums": len(representations["excluded_albums"]),
            "excluded_by_reason": dict(sorted(reasons.items())),
            "albums_without_genres": sum(not row["has_genres"] for row in representations["eligible"]),
            "sampling_plan_rows": len(representations["sampling_plan"]),
            "unavailable_settings": len(representations["unavailable_settings"]),
        },
        "diversity_summary": {
            "min": float(diversity.min()), "median": float(np.median(diversity)),
            "mean": float(diversity.mean()), "max": float(diversity.max()),
        },
        "query_convention": "retrieve() samples query tracks with "
                            "sample_tracks(valid_track_ids, request.track_setting, request.seed); "
                            "passing a sampling_plan row's seed reproduces that row",
        "id_order": "numeric where IDs are digits (same as data._sort_id)",
        "files": {key: {"path": name, "sha256": _sha256(output_dir / name)}
                  for key, name in files.items()},
        "shapes": {method: list(matrix.shape) for method, matrix in representations["matrices"].items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_pipeline(config, project_root):
    """Run the album workflow: read upstream artifacts, write representation artifacts, and
    return the manifest dictionary.

    Args:
        config: Configuration dictionary for this workflow or operation.
        project_root: Resolved project root Path used to interpret configured artifact
            paths.

    Notes:
        paths.genre_index is optional; it defaults to album_genre_index.csv next to
        paths.albums.
    """
    _validate_config(config)
    root = Path(project_root)
    paths = config["paths"]
    albums_path = root / paths["albums"]
    genre_index_path = root / paths.get(
        "genre_index", str(Path(paths["albums"]).parent / "album_genre_index.csv"))
    inputs = load_representation_inputs(albums_path, root / paths["embeddings_dir"], genre_index_path)
    inputs["source_files"] = {
        key: (Path(value).resolve().relative_to(root.resolve()).as_posix() if value else None)
        for key, value in inputs["source_files"].items()
    }
    representations = build_album_representations(inputs, config)
    manifest = save_representations(representations, config, root / paths["output_dir"])

    counts = manifest["counts"]
    print(f"eligible albums : {counts['eligible_albums']}")
    print(f"excluded albums : {counts['excluded_albums']} {counts['excluded_by_reason']}")
    print(f"without genres  : {counts['albums_without_genres']}")
    print(f"sampling rows   : {counts['sampling_plan_rows']} "
          f"({counts['unavailable_settings']} unavailable album/setting pairs)")
    print(f"matrices        : {manifest['shapes']}")
    print(f"written to      : {paths['output_dir']}")
    return manifest


def _validate_config(config):
    """Check the representation settings that the code depends on."""
    min_tracks = config.get("min_tracks")
    if type(min_tracks) is not int or min_tracks < 1:
        raise ValueError("set min_tracks in configs/representation.yaml to a positive integer (agreed: 3)")
    aggregations = config.get("aggregations")
    if not aggregations or any(m not in AGGREGATIONS for m in aggregations):
        raise ValueError(f"aggregations must be a nonempty subset of {AGGREGATIONS}")
    settings = config.get("track_settings")
    if not settings or any(s not in TRACK_SETTINGS for s in settings):
        raise ValueError(f"track_settings must be a nonempty subset of {TRACK_SETTINGS}")
    if type(config.get("repeats")) is not int or config["repeats"] < 1:
        raise ValueError("repeats must be a positive integer")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if config.get("diversity_center", "full_mean") != "full_mean":
        raise ValueError("only diversity_center: full_mean is implemented")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    """The sole CLI entry point; supports --config, --help, and --check-config.

    Args:
        argv: Command-line argument list, or None to use the process arguments.

    Notes:
        The CLI is wired; normal execution still calls an unimplemented workflow.
        --check-config validates configuration without running that workflow.
    """
    return run_module("representation", run_pipeline, argv)


if __name__ == "__main__":
    main()