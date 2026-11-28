import json
from pathlib import Path

import numpy as np

from album_similarity.contracts import RetrievalResponse, RetrievalResult
from album_similarity.representation import (
    MATRIX_FILE, _sort_id, aggregate, sample_tracks,
)
from album_similarity.utils import load_indexed_vectors, read_table

NAME = "baseline_audio_only"


def load_baseline_artifacts(representation_dir, prepared_dir, embeddings_dir):
    """Load representation outputs plus A's metadata into the proposed artifacts dict."""
    representation_dir, prepared_dir = Path(representation_dir), Path(prepared_dir)
    embeddings_dir = Path(embeddings_dir)
    manifest_path = representation_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} missing; run python -m album_similarity.representation first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    album_ids, matrices = None, {}
    for method in manifest["config"]["aggregations"]:
        ids, matrix = load_indexed_vectors(
            representation_dir / MATRIX_FILE.format(method=method),
            representation_dir / "album_index.csv", "album_id")
        if album_ids is not None and ids != album_ids:
            raise ValueError("album matrices disagree on album_index")
        album_ids, matrices[method] = ids, matrix

    track_ids, track_embeddings = load_indexed_vectors(
        embeddings_dir / "track_embeddings.npy", embeddings_dir / "track_index.csv", "track_id")
    eligible = {row["album_id"]: row for row in
                read_table(representation_dir / "eligible_albums.csv", "eligible_albums")}
    stats = {row["album_id"]: float(row["diversity_mean_cosine_distance"]) for row in
             read_table(representation_dir / "album_stats.csv", "album_stats")}
    albums = {row["album_id"]: row for row in read_table(prepared_dir / "albums.csv", "albums")}
    if set(album_ids) - set(eligible) or set(album_ids) - set(albums):
        raise ValueError("album_index contains albums missing from eligible_albums.csv or albums.csv")

    album_genres, genre_row = _load_genre_matrix(prepared_dir)

    return {
        "album_ids": album_ids,
        "album_row": {album_id: row for row, album_id in enumerate(album_ids)},
        "album_matrices": matrices,
        "track_ids": track_ids,
        "track_row": {track_id: row for row, track_id in enumerate(track_ids)},
        "track_embeddings": track_embeddings,
        "valid_track_ids": {a: eligible[a]["valid_track_ids"] for a in album_ids},
        "diversity": {a: stats[a] for a in album_ids},
        "albums": {a: albums[a] for a in album_ids},
        "has_genres": {a: eligible[a]["has_genres"] == "true" for a in album_ids},
        "album_genres": album_genres,
        "genre_row": genre_row,
        "representation_manifest": manifest,
    }


def _load_genre_matrix(prepared_dir):
    """Load album_genres.npy with its album_genre_index.csv, or (None, {}) if absent.

    utils.load_indexed_vectors cannot be used: it expects the two-column album_index
    table, while album_genre_index has row_index, album_id, has_genres. Same checks.
    """
    matrix_path = prepared_dir / "album_genres.npy"
    index_path = prepared_dir / "album_genre_index.csv"
    if not matrix_path.is_file():
        return None, {}
    rows = read_table(index_path, "album_genre_index")
    matrix = np.load(matrix_path, allow_pickle=False)
    if matrix.ndim != 2 or not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
        raise ValueError(f"{matrix_path.name} must be a finite numeric 2-D matrix")
    if len(rows) != len(matrix):
        raise ValueError(f"{matrix_path.name} has {len(matrix)} rows but {index_path.name} has {len(rows)}")
    if [int(row["row_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError(f"{index_path.name}: row_index must be contiguous and in matrix order")
    ids = [row["album_id"] for row in rows]
    if any(not album_id for album_id in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{index_path.name}: album IDs must be nonempty and unique")
    return matrix.astype(np.float32, copy=False), {album_id: row for row, album_id in enumerate(ids)}


def build_query_representation(request, artifacts):
    """Return (query_vector [D], selected_track_ids) under the shared seed convention."""
    album_id = request.query_album_id
    if album_id not in artifacts["album_row"]:
        raise ValueError(f"query album {album_id!r} is not an eligible album")
    valid = artifacts["valid_track_ids"][album_id]
    if request.track_setting == "full":
        return artifacts["album_matrices"][request.aggregation][artifacts["album_row"][album_id]], list(valid)
    selected = sample_tracks(valid, request.track_setting, request.seed)
    rows = [artifacts["track_row"][tid] for tid in selected]
    vector = aggregate(artifacts["track_embeddings"][rows], request.aggregation, selected)
    return vector, selected


def retrieve(request, artifacts, config=None):
    """Audio-only top-k: cosine to every other eligible album, ties by ascending album_id."""
    if request.mode != "standard" or request.genre_weight != 0.0:
        raise NotImplementedError(
            "baseline retrieval only covers standard mode at genre_weight 0.0; "
            "genre fusion and Surprise need retrieval.retrieve")
    query_vector, selected = build_query_representation(request, artifacts)
    album_ids = artifacts["album_ids"]
    matrix = artifacts["album_matrices"][request.aggregation]
    scores = (matrix @ np.asarray(query_vector, dtype=np.float32)).astype(np.float64)

    keep = np.ones(len(album_ids), dtype=bool)
    keep[artifacts["album_row"][request.query_album_id]] = False
    if request.exclude_same_artist:
        query_artists = set(artifacts["albums"][request.query_album_id]["artist_ids"])
        for row, album_id in enumerate(album_ids):
            if query_artists.intersection(artifacts["albums"][album_id]["artist_ids"]):
                keep[row] = False
    candidates = np.flatnonzero(keep)
    k = min(request.top_k, len(candidates))
    warnings = [] if k == request.top_k else [f"only {k} candidates available"]

    results = []
    if k:
        candidate_scores = scores[candidates]
        threshold = np.partition(candidate_scores, len(candidate_scores) - k)[len(candidate_scores) - k]
        shortlist = candidates[candidate_scores >= threshold]
        ordered = sorted(shortlist, key=lambda row: (-scores[row], _sort_id(album_ids[row])))[:k]
        for rank, row in enumerate(ordered, start=1):
            raw = float(scores[row])
            results.append(RetrievalResult(
                rank=rank, album_id=album_ids[row], audio_similarity_raw=raw,
                audio_score=raw, genre_score=None, final_score=raw))
    return RetrievalResponse(
        query_album_id=request.query_album_id, selected_track_ids=list(selected),
        actual_track_count=len(selected),
        diversity=artifacts["diversity"][request.query_album_id],
        results=results, warnings=warnings)