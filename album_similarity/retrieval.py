"""Album retrieval, audio/genre fusion and two Surprise strategies."""
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path

import numpy as np

from album_similarity.contracts import (
    SCHEMA_VERSION, QueryRepresentation, RetrievalRequest, RetrievalResponse, RetrievalResult,
)
from album_similarity.representation import _sort_id, aggregate, sample_tracks
from album_similarity.utils import load_indexed_vectors, read_table, run_module


def _matrices(artifacts):
    """Get album matrices from the current or legacy artifact layout.

    Args:
        artifacts: Loaded retrieval data dictionary.

    Returns:
        Mapping of aggregation methods to album embedding matrices, or None.
    """
    return artifacts.get("album_matrices", artifacts.get("album_embeddings"))


def _valid_tracks(artifacts, album_id):
    """Get the usable tracks belonging to one album.

    Args:
        artifacts: Loaded retrieval data dictionary.
        album_id: String ID of the album.

    Returns:
        List of usable track IDs for the album.
    """
    if "valid_track_ids" in artifacts:
        return artifacts["valid_track_ids"][album_id]
    return artifacts["eligible_albums"][album_id]["valid_track_ids"]


def _diversity(artifacts, album_id):
    """Get the full-album diversity from the current or legacy layout.

    Args:
        artifacts: Loaded retrieval data dictionary.
        album_id: String ID of the album.

    Returns:
        Python float containing the full-album diversity score.
    """
    if "diversity" in artifacts:
        return float(artifacts["diversity"][album_id])
    return float(artifacts["album_stats"][album_id]["diversity_mean_cosine_distance"])


def _has_genres(artifacts, album_id):
    """Look up whether an album has genre labels.

    Args:
        artifacts: Loaded data with a genre-availability mapping or aligned list.
        album_id: String ID of the album.

    Returns:
        Boolean indicating whether the album has genre labels.
    """
    flags = artifacts["has_genres"]
    return flags[album_id] if isinstance(flags, dict) else flags[artifacts["album_ids"].index(album_id)]


def _check_ids(ids, name):
    """Check that IDs are unique, nonempty strings.

    Args:
        ids: Sequence of IDs to validate.
        name: Field name used in error messages.

    Returns:
        None. Raises ValueError when the IDs are invalid.
    """
    if isinstance(ids, str) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError(f"{name} must contain nonempty string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate IDs")


def _check_vectors(matrix, name, rows=None):
    """Check the shape, dtype and unit norms of audio vectors.

    Args:
        matrix: Expected float32 [N, D] NumPy matrix.
        name: Matrix name used in error messages.
        rows: Expected number of rows, or None to skip that check.

    Returns:
        None. Raises ValueError for invalid or non-normalized vectors.
    """
    if (not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.shape[1] == 0
            or matrix.dtype != np.float32 or not np.isfinite(matrix).all()):
        raise ValueError(f"{name} must be a finite float32 [N,D] matrix")
    if rows is not None and len(matrix) != rows:
        raise ValueError(f"{name} row count does not match its IDs")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError(f"{name} must have nonzero L2-normalized rows")


def validate_retrieval_artifacts(artifacts: dict) -> None:
    """Validate audio, metadata, genres and their ID mappings.

    Args:
        artifacts: Loaded data with aligned matrices, indexes and album records.

    Returns:
        None. The input dictionary is not modified.

    Raises:
        ValueError: Required fields, vectors, mappings or metadata are inconsistent.
    """
    required = {"album_ids", "track_ids", "track_embeddings", "albums", "has_genres", "album_genres", "genre_ids"}
    if required - artifacts.keys():
        raise ValueError(f"missing artifacts: {sorted(required - artifacts.keys())}")
    album_ids, track_ids = artifacts["album_ids"], artifacts["track_ids"]
    _check_ids(album_ids, "album_ids")
    _check_ids(track_ids, "track_ids")
    if not album_ids or not track_ids:
        raise ValueError("album and track indexes must not be empty")
    tracks = artifacts["track_embeddings"]
    _check_vectors(tracks, "track_embeddings", len(track_ids))
    matrices = _matrices(artifacts)
    if not matrices or set(matrices) - {"mean", "medoid"}:
        raise ValueError("album matrices must include mean and/or medoid")
    for method, matrix in matrices.items():
        _check_vectors(matrix, method, len(album_ids))
        if matrix.shape[1] != tracks.shape[1]:
            raise ValueError(f"{method} and track embedding dimensions differ")
    for name, ids in (("album_row", album_ids), ("track_row", track_ids)):
        if name in artifacts and artifacts[name] != {value: row for row, value in enumerate(ids)}:
            raise ValueError(f"{name} disagrees with matrix row order")
    genre_ids, genres = artifacts["genre_ids"], artifacts["album_genres"]
    _check_ids(genre_ids, "genre_ids")
    if (not isinstance(genres, np.ndarray) or genres.ndim != 2 or genres.dtype != np.float32
            or genres.shape[1] != len(genre_ids) or not np.isfinite(genres).all()
            or not np.isin(genres, [0, 1]).all()):
        raise ValueError("album_genres must be a float32 multi-hot matrix matching genre_ids")
    genre_row = artifacts.get("genre_row", {aid: i for i, aid in enumerate(album_ids)})
    if len(set(genre_row.values())) != len(genre_row) or set(genre_row.values()) != set(range(len(genres))):
        raise ValueError("genre_row does not cover the genre matrix exactly")
    flags = artifacts["has_genres"]
    if not isinstance(flags, dict) and len(flags) != len(album_ids):
        raise ValueError("has_genres length does not match album_ids")
    available = set(track_ids)
    for aid in album_ids:
        if aid not in artifacts["albums"] or aid not in genre_row:
            raise ValueError(f"missing metadata or genre index for album {aid}")
        try:
            valid = _valid_tracks(artifacts, aid)
            diversity = _diversity(artifacts, aid)
            flag = _has_genres(artifacts, aid)
        except KeyError as exc:
            raise ValueError(f"missing album data for {aid}: {exc}") from exc
        _check_ids(valid, f"{aid} tracks")
        if not valid or not set(valid) <= available:
            raise ValueError(f"{aid} contains unavailable tracks")
        album = artifacts["albums"][aid]
        if not set(valid) <= set(album["track_ids"]):
            raise ValueError(f"{aid} valid tracks disagree with album metadata")
        if not np.isfinite(diversity) or not 0 <= diversity <= 2:
            raise ValueError(f"invalid diversity for {aid}")
        if type(flag) is not bool or flag != bool(genres[genre_row[aid]].any()):
            raise ValueError(f"has_genres disagrees with the genre vector for {aid}")
        labels = {g for g, value in zip(genre_ids, genres[genre_row[aid]]) if value}
        if labels != set(album["genre_ids"]):
            raise ValueError(f"genre matrix disagrees with metadata for {aid}")
        _check_ids(album["artist_ids"], f"{aid} artist_ids")


def _table_by_id(path, table, column="album_id"):
    """Read a CSV table and index its records by a unique ID.

    Args:
        path: Path to the CSV file.
        table: Table name defined in the shared storage contract.
        column: Column containing each record's unique ID.

    Returns:
        Dictionary mapping IDs to records, with scalar cells kept as strings.
    """
    rows = read_table(path, table)
    _check_ids([row[column] for row in rows], str(path))
    return {row[column]: row for row in rows}


def _boolean(value):
    """Parse a Boolean stored in a CSV cell.

    Args:
        value: The string "true" or "false".

    Returns:
        Python bool. Other values raise ValueError.
    """
    if value not in ("true", "false"):
        raise ValueError(f"expected true/false, got {value!r}")
    return value == "true"


def _project_root(representation_dir, prepared_dir, manifest):
    """Resolve the project root using manifest paths or repository metadata.

    Args:
        representation_dir: Absolute Path to C's output directory.
        prepared_dir: Absolute Path to A's prepared directory.
        manifest: C's manifest with project-root or source-path information.

    Returns:
        Project-root Path, independent of the shell working directory.

    Raises:
        ValueError: No supported path convention identifies the project root.
    """
    if "project_root" in manifest:
        return (representation_dir / manifest["project_root"]).resolve()
    hints = [(representation_dir, manifest.get("config", {}).get("paths", {}).get("output_dir")),
             (prepared_dir / "albums.csv", manifest.get("source_files", {}).get("albums"))]
    for actual, relative in hints:
        if relative and not Path(relative).is_absolute():
            parts = Path(relative).parts
            if parts and actual.parts[-len(parts):] == parts:
                return actual.parents[len(parts) - 1]
    for parent in representation_dir.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise ValueError("cannot resolve project root from the representation manifest")


def _check_files(directory, manifest):
    """Verify artifact files that have declared SHA256 checksums.

    Args:
        directory: Path containing the artifact files.
        manifest: Manifest with optional per-file paths and checksums.

    Returns:
        None. Missing checksums are skipped; mismatches raise ValueError.
    """
    for name, info in manifest.get("files", {}).items():
        if isinstance(info, dict) and info.get("sha256"):
            path = directory / info.get("path", name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"artifact checksum mismatch: {path}")


def load_retrieval_artifacts(representation_dir, prepared_dir, embeddings_dir=None):
    """Load A/B/C artifacts and align their records by ID.

    Args:
        representation_dir: Directory with C's album matrices, index and manifest.
        prepared_dir: Directory with A's album metadata and genre representation.
        embeddings_dir: Optional B directory; must agree with C's declared source.

    Returns:
        Validated dictionary containing album/track matrices, ID mappings,
        metadata, genre vectors, availability, diversity and C's manifest.
        Current C keys and legacy mock aliases are both included.

    Raises:
        ValueError: Artifacts violate their contracts or fail integrity checks.
        FileNotFoundError: A required artifact file is absent.
    """
    rep, prepared = Path(representation_dir).resolve(), Path(prepared_dir).resolve()
    manifest = json.loads((rep / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0":
        raise ValueError("unsupported representation schema_version")
    _check_files(rep, manifest)
    root = _project_root(rep, prepared, manifest)
    sources = manifest.get("source_files", {})
    upstream = manifest.get("upstream", {}).get("embeddings", {})
    source_dir = upstream.get("path") or manifest.get("config", {}).get("paths", {}).get("embeddings_dir")
    if sources.get("track_embeddings"):
        if not sources.get("track_index"):
            raise ValueError("C's source_files must locate track_index alongside track_embeddings")
        matrix_path = root / sources["track_embeddings"]
        index_path = root / sources["track_index"]
    elif source_dir:
        matrix_path = root / source_dir / "track_embeddings.npy"
        index_path = root / source_dir / "track_index.csv"
    elif embeddings_dir is not None:
        matrix_path = Path(embeddings_dir) / "track_embeddings.npy"
        index_path = Path(embeddings_dir) / "track_index.csv"
    else:
        raise ValueError("manifest must locate track embeddings, or pass embeddings_dir")
    if embeddings_dir is not None and Path(embeddings_dir).resolve() != matrix_path.parent.resolve():
        raise ValueError("configured embeddings_dir disagrees with C's upstream embeddings")
    if upstream.get("fingerprint"):
        upstream_manifest = matrix_path.parent / "manifest.json"
        if hashlib.sha256(upstream_manifest.read_bytes()).hexdigest() != upstream["fingerprint"]:
            raise ValueError("upstream embedding manifest fingerprint mismatch")
    upstream_manifest = matrix_path.parent / "manifest.json"
    if upstream_manifest.is_file():
        _check_files(matrix_path.parent, json.loads(upstream_manifest.read_text(encoding="utf-8")))
    track_ids, tracks = load_indexed_vectors(matrix_path, index_path, "track_id")
    status_path = matrix_path.parent / "extraction_status.csv"
    if status_path.is_file():
        failed = {row["track_id"] for row in read_table(status_path, "extraction_status")
                  if row["status"] not in ("success", "ok")}
        if failed.intersection(track_ids):
            raise ValueError("failed tracks must not have embedding rows")
    matrices = {}
    methods = manifest.get("config", {}).get("aggregations", ("mean", "medoid"))
    if not methods or any(method not in ("mean", "medoid") for method in methods):
        raise ValueError("representation manifest has no supported aggregations")
    for method in methods:
        ids, matrix = load_indexed_vectors(rep / f"album_embeddings_{method}.npy", rep / "album_index.csv", "album_id")
        matrices[method] = matrix
    album_ids = ids
    albums = _table_by_id(prepared / "albums.csv", "albums")
    eligible = _table_by_id(rep / "eligible_albums.csv", "eligible_albums")
    stats = _table_by_id(rep / "album_stats.csv", "album_stats")
    for row in albums.values():
        row["usable_track_count"] = int(row["usable_track_count"])
    for row in eligible.values():
        row["valid_track_count"] = int(row["valid_track_count"])
        row["has_genres"] = _boolean(row["has_genres"])
        if row["valid_track_count"] != len(row["valid_track_ids"]):
            raise ValueError("eligible album track count disagrees with valid_track_ids")
    for row in stats.values():
        row["valid_track_count"] = int(row["valid_track_count"])
        row["diversity_mean_cosine_distance"] = float(row["diversity_mean_cosine_distance"])
    genre_index = read_table(prepared / "album_genre_index.csv", "album_genre_index")
    _check_ids([row["album_id"] for row in genre_index], "genre album index")
    if [int(row["row_index"]) for row in genre_index] != list(range(len(genre_index))):
        raise ValueError("genre row_index must be contiguous and in matrix order")
    genres = np.load(prepared / "album_genres.npy", allow_pickle=False)
    if genres.ndim != 2 or len(genres) != len(genre_index):
        raise ValueError("genre matrix/index row counts differ")
    genre_row = {row["album_id"]: i for i, row in enumerate(genre_index)}
    labels = sorted(read_table(prepared / "genres.csv", "genres"), key=lambda row: int(row["column_index"]))
    if [int(row["column_index"]) for row in labels] != list(range(len(labels))):
        raise ValueError("genre column_index must be contiguous")
    needed = set(album_ids)
    if any(needed - set(table) for table in (albums, eligible, stats, genre_row)):
        raise ValueError("album index references missing metadata, statistics or genres")
    if any(stats[aid]["valid_track_count"] != eligible[aid]["valid_track_count"] for aid in album_ids):
        raise ValueError("album statistics and eligible track counts differ")
    flags = {row["album_id"]: _boolean(row["has_genres"]) for row in genre_index}
    if any(eligible[aid]["has_genres"] != flags[aid] for aid in album_ids):
        raise ValueError("C and A disagree on genre availability")
    aligned_genres = genres[[genre_row[aid] for aid in album_ids]]
    artifacts = dict(
        album_ids=album_ids, album_row={aid: i for i, aid in enumerate(album_ids)},
        album_matrices=matrices, album_embeddings=matrices,
        track_ids=track_ids, track_row={tid: i for i, tid in enumerate(track_ids)}, track_embeddings=tracks,
        albums={aid: albums[aid] for aid in album_ids}, eligible_albums=eligible, album_stats=stats,
        valid_track_ids={aid: eligible[aid]["valid_track_ids"] for aid in album_ids},
        diversity={aid: stats[aid]["diversity_mean_cosine_distance"] for aid in album_ids},
        has_genres={aid: flags[aid] for aid in album_ids}, album_genres=aligned_genres,
        genre_row={aid: i for i, aid in enumerate(album_ids)}, genre_ids=[row["genre_id"] for row in labels],
        representation_manifest=manifest,
    )
    if upstream_manifest.is_file():
        artifacts["embedding_profile"] = json.loads(
            upstream_manifest.read_text(encoding="utf-8")).get("embedding_profile")
    validate_retrieval_artifacts(artifacts)
    artifacts["track_norms"] = np.linalg.norm(tracks, axis=1)
    artifacts["album_track_rows"] = {
        aid: np.array([artifacts["track_row"][tid] for tid in _valid_tracks(artifacts, aid)])
        for aid in album_ids}
    return artifacts


def build_query_representation(request, artifacts):
    """Build the query vector using C's sampling and aggregation rules.

    Args:
        request: RetrievalRequest with query ID, method, track setting and seed.
        artifacts: Loaded retrieval data; candidate album vectors stay complete.

    Returns:
        Tuple of the float32 [D] query vector and selected track ID list.

    Raises:
        ValueError: The album, aggregation or requested track count is unavailable.
    """
    album_id = request.query_album_id
    album_row = artifacts.get("album_row") or {aid: i for i, aid in enumerate(artifacts["album_ids"])}
    if album_id not in album_row:
        raise ValueError(f"query album {album_id!r} is not eligible")
    matrices = _matrices(artifacts)
    if request.aggregation not in matrices:
        raise ValueError(f"aggregation {request.aggregation!r} has no precomputed matrix")
    valid = _valid_tracks(artifacts, album_id)
    selected = sample_tracks(valid, request.track_setting, request.seed)
    if request.track_setting == "full":
        return matrices[request.aggregation][album_row[album_id]].copy(), selected
    track_row = artifacts.get("track_row") or {tid: i for i, tid in enumerate(artifacts["track_ids"])}
    vectors = artifacts["track_embeddings"][[track_row[tid] for tid in selected]]
    return aggregate(vectors, request.aggregation, selected), selected


def filter_candidates(query_album_id, albums, exclude_same_artist=False, query_artist_ids=None):
    """Exclude the query and optionally albums sharing any artist.

    Args:
        query_album_id: String ID of the query album.
        albums: Eligible album records indexed by album ID, including artist_ids.
        exclude_same_artist: Whether to exclude any shared artist ID.
        query_artist_ids: Optional locally mapped artist IDs for an external query.

    Returns:
        Candidate album IDs in their original dictionary order.
    """
    if query_album_id not in albums and query_artist_ids is None:
        raise ValueError(f"query album {query_album_id!r} is not eligible")
    artists = set(albums[query_album_id]["artist_ids"] if query_artist_ids is None else query_artist_ids)
    return [aid for aid in albums if aid != query_album_id and not (
        exclude_same_artist and artists.intersection(albums[aid]["artist_ids"]))]


def compute_similarities(query_vector, candidate_vectors):
    """Compute raw audio cosine similarity for every candidate.

    Args:
        query_vector: Nonzero finite audio vector with shape [D].
        candidate_vectors: Finite matrix [C, D] with nonzero rows.

    Returns:
        Float64 NumPy array [C] of cosine scores clipped to [-1, 1].

    Raises:
        ValueError: Inputs contain zero/nonfinite vectors or incompatible shapes.
    """
    query = np.asarray(query_vector, dtype=np.float64)
    candidates = np.asarray(candidate_vectors, dtype=np.float64)
    if (query.ndim != 1 or candidates.ndim != 2 or query.size == 0
            or candidates.shape[1] != len(query) or not np.isfinite(query).all()
            or not np.isfinite(candidates).all()):
        raise ValueError("audio vectors must be finite with matching dimensions")
    query_norm = np.linalg.norm(query)
    norms = np.linalg.norm(candidates, axis=1)
    if query_norm == 0 or np.any(norms == 0):
        raise ValueError("audio vectors must have nonzero norms")
    return np.clip((candidates @ query) / (norms * query_norm), -1, 1)


def compute_track_matching(query_tracks, candidate_ids, artifacts):
    """Measure how well each candidate covers the query's selected tracks.

    Args:
        query_tracks: Unit float32 [Q,D] embeddings for the selected query tracks.
        candidate_ids: Candidate album IDs, in the desired score-array order.
        artifacts: Local track embeddings and each album's complete valid track IDs.

    Returns:
        Float64 [C] scores: mean over query tracks of their best candidate-track cosine.
        Matching is directional and permits reusing a candidate track.
    """
    _check_vectors(query_tracks, "query track embeddings")
    if len(query_tracks) == 0:
        raise ValueError("track matching requires at least one query track")
    tracks = artifacts["track_embeddings"]
    if query_tracks.shape[1] != tracks.shape[1]:
        raise ValueError("query and candidate track dimensions differ")
    if not candidate_ids:
        return np.empty(0, dtype=np.float64)
    track_row = artifacts.get("track_row") or {tid: i for i, tid in enumerate(artifacts["track_ids"])}
    cached_rows = artifacts.get("album_track_rows", {})
    groups = [cached_rows[aid] if aid in cached_rows else
              np.array([track_row[tid] for tid in _valid_tracks(artifacts, aid)]) for aid in candidate_ids]
    if any(len(group) == 0 for group in groups):
        raise ValueError("candidate albums must contain valid tracks")
    norms = artifacts.get("track_norms")
    if norms is None:
        norms = np.linalg.norm(tracks, axis=1)
    query_norms = np.linalg.norm(query_tracks.astype(np.float64), axis=1)
    similarities = np.clip((query_tracks @ tracks.T) / query_norms[:, None] / norms[None, :], -1, 1)
    starts = np.r_[0, np.cumsum([len(group) for group in groups])[:-1]]
    best_matches = np.maximum.reduceat(similarities[:, np.concatenate(groups)], starts, axis=1)
    return best_matches.mean(axis=0)


def compute_genre_similarities(query_genres, candidate_genres, available_mask):
    """Compute genre cosine scores while preserving missing labels.

    Args:
        query_genres: Nonnegative finite genre vector [G]; all zeros means missing.
        candidate_genres: Nonnegative finite genre matrix [C, G].
        available_mask: Boolean sequence [C] indicating candidate label availability.

    Returns:
        List of C floats in [0, 1] or None. A missing query makes every
        comparison None; a missing candidate makes only that comparison None.
    """
    query = np.asarray(query_genres, dtype=np.float64)
    candidates = np.asarray(candidate_genres, dtype=np.float64)
    mask = np.asarray(available_mask)
    if (query.ndim != 1 or candidates.ndim != 2 or candidates.shape[1] != len(query)
            or mask.shape != (len(candidates),) or mask.dtype != np.bool_
            or not np.isfinite(query).all() or not np.isfinite(candidates).all()
            or np.any(query < 0) or np.any(candidates < 0)):
        raise ValueError("genres must be finite nonnegative vectors with an aligned boolean mask")
    norms = np.linalg.norm(candidates, axis=1)
    query_norm = np.linalg.norm(query)
    if not query_norm:
        return [None] * len(candidates)
    available = mask & (norms > 0)
    scores = np.divide(candidates @ query, norms * query_norm,
                       out=np.zeros(len(candidates)), where=available)
    return [float(score) if valid else None for score, valid in zip(np.clip(scores, 0, 1), available)]


def _scores(values, name, lower=0):
    """Validate a one-dimensional array of bounded scores.

    Args:
        values: Sequence of numeric scores.
        name: Score name used in error messages.
        lower: Inclusive lower bound; the upper bound is always 1.

    Returns:
        Float64 NumPy array. Invalid scores raise ValueError.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all() or np.any(array < lower) or np.any(array > 1):
        raise ValueError(f"{name} must be finite scores in [{lower},1]")
    return array


def normalize_audio_scores(audio_similarities, method="cosine_range"):
    """Map raw audio cosine scores from [-1, 1] to [0, 1].

    Args:
        audio_similarities: Finite one-dimensional raw cosine scores.
        method: Normalization name; only "cosine_range" is supported.

    Returns:
        Float64 score array computed as (cosine + 1) / 2, without changing input.
    """
    if method != "cosine_range":
        raise ValueError(f"unknown normalization: {method}")
    return (_scores(audio_similarities, "audio similarities", -1) + 1) / 2


def _genre_scores(genre_scores, size):
    """Separate numeric genre scores from their availability mask.

    Args:
        genre_scores: Sequence of floats in [0, 1] or None.
        size: Expected number of candidate scores.

    Returns:
        Tuple of float64 scores with zero placeholders and a Boolean mask.
        The mask distinguishes missing labels from genuine zero similarity.
    """
    if len(genre_scores) != size:
        raise ValueError("audio and genre scores must be aligned")
    available = np.array([value is not None for value in genre_scores], dtype=bool)
    values = _scores([0 if value is None else value for value in genre_scores], "genre scores")
    return values, available


def fuse_scores(audio_scores, genre_scores, genre_weight):
    """Combine audio and genre scores with a configurable genre weight.

    Args:
        audio_scores: Candidate-aligned normalized audio scores [C].
        genre_scores: Candidate-aligned genre scores [C], allowing None.
        genre_weight: Genre weight in [0, 1]; audio weight is 1 minus this value.

    Returns:
        Float64 array [C] containing weighted scores. Missing genre comparisons
        keep their audio score, including when genre_weight is 1.
    """
    audio = _scores(audio_scores, "audio scores")
    genres, available = _genre_scores(genre_scores, len(audio))
    if not np.isfinite(genre_weight) or not 0 <= genre_weight <= 1:
        raise ValueError("genre_weight must be in [0,1]")
    return np.where(available, (1 - genre_weight) * audio + genre_weight * genres, audio)


def rank_top_k(candidate_ids, scores, top_k):
    """Rank candidates by score, resolving ties by numeric-aware album ID.

    Args:
        candidate_ids: Unique string album IDs in score-array order.
        scores: Aligned finite ranking scores [C].
        top_k: Positive maximum number of results.

    Returns:
        At most top_k positions into the original candidate arrays, ordered
        by descending score and ascending album ID. Results are never padded.
    """
    _check_ids(candidate_ids, "candidate_ids")
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(candidate_ids),) or not np.isfinite(values).all():
        raise ValueError("candidate IDs and finite scores must be aligned")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return sorted(range(len(candidate_ids)), key=lambda i: (-values[i], _sort_id(candidate_ids[i]), candidate_ids[i]))[:top_k]


def rank_surprise(candidate_ids, audio_scores, genre_scores, strategy, config):
    """Filter and rank candidates using cross-modal disagreement.

    Args:
        candidate_ids: Unique string album IDs in score-array order.
        audio_scores: Normalized audio scores [C] in [0, 1].
        genre_scores: Aligned genre scores [C], allowing None.
        strategy: "surprise_a" for genre minus audio, or "surprise_b" for the reverse.
        config: Settings with surprise.low_percentile and high_percentile in [0, 100].

    Returns:
        Tuple of ranked original candidate positions and equally long Surprise
        scores. Missing labels and nonpositive contrasts are excluded; no
        qualifying candidates produces two empty lists. The caller applies top_k.
    """
    _check_ids(candidate_ids, "candidate_ids")
    audio = _scores(audio_scores, "audio scores")
    genres, available = _genre_scores(genre_scores, len(audio))
    if len(candidate_ids) != len(audio):
        raise ValueError("candidate IDs and scores must be aligned")
    if strategy not in ("surprise_a", "surprise_b"):
        raise ValueError(f"unknown Surprise strategy: {strategy}")
    settings = (config or {}).get("surprise", {})
    low, high = settings.get("low_percentile"), settings.get("high_percentile")
    if low is None or high is None or not 0 <= low < high <= 100:
        raise ValueError("set Surprise percentiles with 0 <= low < high <= 100")
    if not available.any():
        return [], []
    audio_low, audio_high = np.percentile(audio[available], [low, high])
    genre_low, genre_high = np.percentile(genres[available], [low, high])
    if strategy == "surprise_a":
        scores = genres - audio
        keep = available & (genres >= genre_high) & (audio <= audio_low)
    else:
        scores = audio - genres
        keep = available & (audio >= audio_high) & (genres <= genre_low)
    # require a positive contrast so flat or equally scored modalities are not surprising
    positions = np.flatnonzero(keep & (scores > 0)).tolist()
    ranked = rank_top_k([candidate_ids[i] for i in positions], scores[positions], max(1, len(positions)))
    positions = [positions[i] for i in ranked]
    return positions, [float(scores[i]) for i in positions]


def build_retrieval_response(
    request, artifacts, selected_track_ids, candidate_ids, ranked_positions,
    audio_similarities, audio_scores, genre_scores, final_scores,
    surprise_scores=None, warnings=None, query_representation=None,
) -> RetrievalResponse:
    """Assemble ranked scores and query details into the shared response.

    Args:
        request: RetrievalRequest identifying the query and retrieval settings.
        artifacts: Loaded album metadata and full-album diversity.
        selected_track_ids: Track IDs actually used for the query.
        candidate_ids: Album IDs in the original candidate-array order.
        ranked_positions: Candidate positions already ordered and limited to top_k.
        audio_similarities: Raw audio cosine scores [C].
        audio_scores: Normalized audio scores [C].
        genre_scores: Genre scores [C], allowing None.
        final_scores: Fused scores [C], including in Surprise modes.
        surprise_scores: Optional scores aligned with ranked_positions, not all candidates.
        warnings: Optional warning strings to copy into the response.
        query_representation: Optional prepared external query; local requests omit it.

    Returns:
        RetrievalResponse with one-based ranks, Python scalar scores, shared
        genres, selected tracks, actual track count, diversity and warnings.
    """
    if surprise_scores is not None and len(surprise_scores) != len(ranked_positions):
        raise ValueError("Surprise scores must align with ranked positions")
    query_genres = set(query_representation.genre_ids if query_representation is not None
                       else artifacts["albums"][request.query_album_id]["genre_ids"])
    results = []
    for rank, position in enumerate(ranked_positions, start=1):
        album_id = candidate_ids[position]
        shared = query_genres.intersection(artifacts["albums"][album_id]["genre_ids"])
        results.append(RetrievalResult(
            rank=rank, album_id=album_id, audio_similarity_raw=float(audio_similarities[position]),
            audio_score=float(audio_scores[position]),
            genre_score=None if genre_scores[position] is None else float(genre_scores[position]),
            final_score=float(final_scores[position]), shared_genre_ids=sorted(shared, key=_sort_id),
            surprise_score=None if surprise_scores is None else float(surprise_scores[rank - 1]),
        ))
    return RetrievalResponse(
        query_album_id=request.query_album_id, selected_track_ids=list(selected_track_ids),
        actual_track_count=len(selected_track_ids),
        diversity=(float(query_representation.diversity) if query_representation is not None
                   else _diversity(artifacts, request.query_album_id)),
        results=results, warnings=list(warnings or []),
    )


def validate_external_query(query, request, artifacts):
    """Validate an external vector and its compatibility with the local library.

    Args:
        query: QueryRepresentation produced by the query pipeline.
        request: RetrievalRequest with the same source-prefixed query ID.
        artifacts: Local library with an explicit, trusted embedding_profile.

    Returns:
        None. Raises ValueError for mismatched IDs, profiles, vectors or metadata.
    """
    if not isinstance(query, QueryRepresentation) or query.query_album_id != request.query_album_id:
        raise ValueError("external query must match the request ID")
    if query.query_album_id in artifacts["album_ids"]:
        raise ValueError("external query IDs must not collide with local album IDs")
    if (query.aggregation, query.track_setting, query.seed) != (request.aggregation, request.track_setting, request.seed):
        raise ValueError("external query representation must be rebuilt for changed sampling/aggregation settings")
    profile = artifacts.get("embedding_profile")
    if not isinstance(profile, dict) or not profile or query.embedding_profile != profile:
        raise ValueError("external and local embedding profiles must be explicitly identical")
    if request.aggregation not in _matrices(artifacts):
        raise ValueError(f"aggregation {request.aggregation!r} has no candidate matrix")
    vector = query.embedding
    if not isinstance(vector, np.ndarray) or vector.ndim != 1:
        raise ValueError("external embedding must be a float32 [D] vector")
    _check_vectors(vector[None, :], "external query", 1)
    dimension = _matrices(artifacts)[request.aggregation].shape[1]
    if len(vector) != dimension or profile.get("dimension") != dimension:
        raise ValueError("external query dimension differs from the local embedding profile")
    _check_ids(query.selected_track_ids, "selected query tracks")
    if not query.selected_track_ids:
        raise ValueError("external query must contain at least one usable track")
    if query.track_embeddings is not None:
        _check_vectors(query.track_embeddings, "external query tracks", len(query.selected_track_ids))
        if query.track_embeddings.shape[1] != dimension:
            raise ValueError("external query track dimensions differ from the library")
    for name in ("genre_ids", "artist_ids", "exclude_album_ids"):
        _check_ids(getattr(query, name), name)
    if set(query.exclude_album_ids) - set(artifacts["album_ids"]):
        raise ValueError("exclude_album_ids must use existing local album IDs")
    if set(query.genre_ids) - set(artifacts["genre_ids"]):
        raise ValueError("external genres must be mapped into the local vocabulary")
    if not np.isfinite(query.diversity) or not 0 <= query.diversity <= 2:
        raise ValueError("external query diversity must be in [0,2]")


def retrieve(request: RetrievalRequest, artifacts: dict, config: dict | None = None,
             query_representation: QueryRepresentation | None = None) -> RetrievalResponse:
    """Retrieve similar or surprising albums through the shared UI/experiment API.

    Args:
        request: Validated RetrievalRequest with the query and ranking settings.
        artifacts: Loaded retrieval dictionary, treated as read-only.
        config: Optional alpha, normalization, missing-genre and Surprise settings.
            Audio similarity is alpha * album cosine + (1-alpha) * track matching;
            alpha defaults to 0.5, before the existing audio/genre fusion.
        query_representation: Optional external album representation. It is scored
            against the existing library without changing or expanding that library.

    Returns:
        RetrievalResponse with ranked albums, similarity scores, query details
        and warnings. Insufficient candidates yield fewer results; unmet Surprise
        constraints yield an empty result list.

    Raises:
        ValueError: Query settings, genre policy or Surprise thresholds are invalid.
    """
    config = config or {}
    alpha = config.get("alpha", 0.5)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a finite number in [0,1]")
    external = query_representation
    if external is not None:
        validate_external_query(external, request, artifacts)
        query, selected = external.embedding, external.selected_track_ids
    else:
        query, selected = build_query_representation(request, artifacts)
    ids = artifacts["album_ids"]
    album_row = artifacts.get("album_row") or {aid: i for i, aid in enumerate(ids)}
    albums = {aid: artifacts["albums"][aid] for aid in ids}
    candidates = filter_candidates(request.query_album_id, albums, request.exclude_same_artist,
                                   None if external is None else external.artist_ids)
    warnings = [] if external is None else list(external.warnings)
    if external is not None:
        candidates = [aid for aid in candidates if aid not in set(external.exclude_album_ids)]
        if request.exclude_same_artist and not external.artist_ids:
            warnings.append("external artist IDs are not mapped; same-artist exclusion cannot be applied")
    policy = config.get("missing_genre_policy", "audio_fallback")
    if policy not in ("audio_fallback", "exclude"):
        raise ValueError("missing_genre_policy must be audio_fallback or exclude")
    if policy == "exclude":
        query_has_genres = bool(external.genre_ids) if external is not None else _has_genres(artifacts, request.query_album_id)
        if not query_has_genres:
            raise ValueError("query has no genres for the labeled-only cohort")
        candidates = [aid for aid in candidates if _has_genres(artifacts, aid)]
    rows = [album_row[aid] for aid in candidates]
    raw = compute_similarities(query, _matrices(artifacts)[request.aggregation][rows])
    if alpha < 1:
        if external is not None:
            if external.track_embeddings is None:
                raise ValueError("external track_embeddings are required when alpha < 1")
            query_tracks = external.track_embeddings
        else:
            track_row = artifacts.get("track_row") or {tid: i for i, tid in enumerate(artifacts["track_ids"])}
            query_tracks = artifacts["track_embeddings"][[track_row[tid] for tid in selected]]
        matching = compute_track_matching(query_tracks, candidates, artifacts)
        raw = alpha * raw + (1 - alpha) * matching
    audio = normalize_audio_scores(raw, config.get("score_normalization", "cosine_range"))
    genre_row = artifacts.get("genre_row", album_row)
    query_genres = (np.array([gid in external.genre_ids for gid in artifacts["genre_ids"]], dtype=np.float32)
                    if external is not None else artifacts["album_genres"][genre_row[request.query_album_id]])
    genres = compute_genre_similarities(
        query_genres,
        artifacts["album_genres"][[genre_row[aid] for aid in candidates]],
        np.array([_has_genres(artifacts, aid) for aid in candidates], dtype=bool),
    )
    final = fuse_scores(audio, genres, request.genre_weight)
    missing = sum(value is None for value in genres)
    if missing and request.mode == "standard" and request.genre_weight > 0:
        warnings.append(f"missing genre labels for {missing} comparisons; using audio scores for these candidates")
    if request.mode == "standard":
        positions = rank_top_k(candidates, final, request.top_k)
        surprise = None
        if len(positions) < request.top_k:
            warnings.append(f"only {len(positions)} candidates available")
    else:
        positions, surprise = rank_surprise(candidates, audio, genres, request.mode, config)
        positions, surprise = positions[:request.top_k], surprise[:request.top_k]
        if not positions:
            warnings.append("no candidates satisfy the Surprise constraints with positive cross-modal contrast")
        if missing:
            warnings.append(f"excluded {missing} comparisons with missing genre labels from Surprise ranking")
    return build_retrieval_response(request, artifacts, selected, candidates, positions,
                                    raw, audio, genres, final, surprise, warnings, external)


def save_retrieval_response(response, output_path):
    """Save a response as standard JSON, converting NumPy scalars.

    Args:
        response: RetrievalResponse to serialize.
        output_path: Destination JSON path; parent directories are created.

    Returns:
        Path to the saved UTF-8 JSON file. NaN and Inf are rejected.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"cannot serialize {type(value).__name__}")
    content = json.dumps(asdict(response), ensure_ascii=False, indent=2, allow_nan=False, default=scalar)
    path.write_text(content + "\n", encoding="utf-8")
    return path


def run_pipeline(config, project_root):
    """Execute one configured retrieval request and save results with provenance.

    Args:
        config: Retrieval configuration with paths, query and scoring settings.
        project_root: Root Path used to resolve configured artifact paths.

    Returns:
        RetrievalResponse. Also writes response and manifest JSON files to the
        configured output directory and prints the result path.
    """
    root, paths = Path(project_root), config["paths"]
    if not config.get("query_album_id"):
        raise ValueError("set query_album_id in the retrieval config")
    values = {field.name: config[field.name] for field in fields(RetrievalRequest) if field.name in config}
    request = RetrievalRequest(**values)
    embeddings_dir = root / paths["embeddings_dir"] if paths.get("embeddings_dir") else None
    artifacts = load_retrieval_artifacts(root / paths["representation_dir"], root / paths["prepared_dir"], embeddings_dir)
    response = retrieve(request, artifacts, config)
    provenance = dict(request=asdict(request), config=config,
                      representation=artifacts["representation_manifest"])
    request_id = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    path = save_retrieval_response(response, root / paths["output_dir"] / f"{request_id}.json")
    manifest = dict(schema_version=SCHEMA_VERSION, artifact_id=request_id, module="retrieval",
                    config=config, request=asdict(request), upstream=artifacts["representation_manifest"],
                    files={path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}},
                    result_count=len(response.results), warnings=response.warnings)
    path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"retrieved {len(response.results)} albums; saved to {path}")
    return response


def main(argv=None):
    """Launch the module's single command-line entry point.

    Args:
        argv: Optional CLI argument list; None reads the process arguments.

    Returns:
        RetrievalResponse for a normal run, or None for --check-config.
        --help prints usage and exits without loading artifacts.
    """
    return run_module("retrieval", run_pipeline, argv)


if __name__ == "__main__":
    main()
