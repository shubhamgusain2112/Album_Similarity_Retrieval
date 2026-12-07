"""Single query-input pipeline: source adapter -> tracks -> album -> local retrieval."""
from dataclasses import asdict, fields
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re

import numpy as np

from album_similarity.contracts import QueryRepresentation, RetrievalRequest, SCHEMA_VERSION
from album_similarity.query_audio import MertEncoder
from album_similarity.representation import aggregate, compute_diversity, sample_tracks
from album_similarity.retrieval import load_retrieval_artifacts, retrieve, save_retrieval_response
from album_similarity.utils import load_indexed_vectors, read_table, run_module, write_table


def _fingerprint(value):
    """Hash JSON-compatible settings using a stable key order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    """Hash a file in bounded chunks for cache and provenance checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dump(path, value):
    """Write standard JSON, creating the parent directory if necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _strings(values, name):
    """Validate a unique list of nonempty strings."""
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must be a list of nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate values")
    return list(values)


def load_album_input(input_config, project_root, providers=None):
    """Resolve a manifest or call a future platform adapter.

    Args:
        input_config: Source settings; manifest uses path, other sources use a provider.
        project_root: Root used to resolve the manifest and adapter base directories.
        providers: Optional source -> callable registry for application integration.
            Each callable accepts (input_config, project_root) and returns album metadata.

    Returns:
        Tuple of normalized album metadata and a base Path for its local assets.
        Platform adapters must acquire audio separately and provide local file paths.
    """
    root = Path(project_root).resolve()
    source = input_config.get("source")
    if source == "manifest":
        path = (root / input_config["path"]).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent
    else:
        provider = (providers or {}).get(source)
        if provider is None and input_config.get("adapter"):
            module_name, function_name = input_config["adapter"].split(":", 1)
            provider = getattr(import_module(module_name), function_name)
        if provider is None:
            raise ValueError(f"no adapter for {source!r}; use a manifest or register a source provider")
        payload = provider(dict(input_config), root)
        if not isinstance(payload, dict):
            raise ValueError("source adapter must return an album dictionary")
        base = (root / payload.get("base_dir", ".")).resolve()
    if not isinstance(payload, dict):
        raise ValueError("source adapter must return an album dictionary")
    source_name, album_id = payload.get("source"), payload.get("album_id")
    if not isinstance(source_name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", source_name) or source_name == "local":
        raise ValueError("external source must be a lowercase namespace other than local")
    if not isinstance(album_id, str) or not album_id:
        raise ValueError("source album_id must be a nonempty string")
    if source != "manifest" and source_name != source:
        raise ValueError("adapter output source must match the configured provider")
    tracks = payload.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValueError("external album needs a nonempty tracks list")
    if any(not isinstance(track, dict) for track in tracks):
        raise ValueError("each track must be a dictionary")
    _strings([track.get("track_id") for track in tracks], "source track IDs")
    album = {key: payload.get(key, "") for key in
             ("title", "source_url", "artwork_url", "release_date", "storefront", "upc")}
    album.update(source=source_name, album_id=album_id,
                 query_album_id=f"{source_name}:{album_id}", tracks=[
                     {key: track[key] for key in ("track_id", "audio_path") if key in track}
                     for track in tracks])
    for key in ("artist_names", "source_artist_ids", "local_artist_ids", "genre_names", "local_genre_ids", "exclude_album_ids"):
        album[key] = _strings(payload.get(key, []), key)
    for key in ("embeddings_dir", "embedding_profile"):
        if key in payload:
            album[key] = payload[key]
    return album, base


def resolve_embedding_profile(artifacts, config, project_root):
    """Require a declared library profile instead of guessing compatibility by dimension.

    Args:
        artifacts: Local library with an optional embedding_profile from B's manifest.
        config: Pipeline configuration with an optional paths.embedding_profile sidecar.
        project_root: Root used to resolve the trusted local sidecar file.

    Returns:
        Profile dictionary with an encoder identity, revision and matching dimension.
        The sidecar is a library-owner assertion, not inferred proof of compatibility.
    """
    profile = artifacts.get("embedding_profile")
    path = config.get("paths", {}).get("embedding_profile")
    if path:
        declared = json.loads((Path(project_root) / path).read_text(encoding="utf-8"))
        if profile and profile != declared:
            raise ValueError("library manifest and embedding-profile sidecar disagree")
        profile = declared
    if not isinstance(profile, dict) or not profile.get("model_name") or not profile.get("revision"):
        raise ValueError("external queries require the library's explicit model/revision embedding profile")
    matrices = artifacts["album_matrices"]
    dimension = next(iter(matrices.values())).shape[1]
    if type(profile.get("dimension")) is not int or profile["dimension"] != dimension:
        raise ValueError("library embedding profile has an incompatible dimension")
    if profile.get("l2_normalize") is not True:
        raise ValueError("query and library embeddings must use L2 normalization")
    return dict(profile)


def _unit_vector(value, dimension):
    """Convert one finite nonzero vector into a unit float32 [D] embedding."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (dimension,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ValueError("track embedding has invalid shape, values or norm")
    if isinstance(value, np.ndarray) and value.dtype == np.float32 and abs(np.linalg.norm(vector) - 1) < 1e-6:
        return value.copy()
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def prepare_track_embeddings(album, base_dir, profile, cache_dir, encoder=None, fail_on_track_error=False):
    """Load precomputed query tracks or encode local audio with content-addressed caching.

    Args:
        album: Normalized source album with tracks and optionally embeddings_dir.
        base_dir: Base Path for manifest-relative audio and embedding paths.
        profile: Verified library embedding profile.
        cache_dir: Directory for reusable per-track embeddings keyed by audio and profile.
        encoder: Optional callable with a matching .profile; defaults to lazy MertEncoder.
        fail_on_track_error: Whether any unreadable track should stop the query.

    Returns:
        Tuple of source track IDs, unit float32 [T,D] matrix, status records,
        input fingerprints and warnings. At least one successful track is required.
    """
    dimension = profile["dimension"]
    declared = album.get("embedding_profile")
    if declared is not None and declared != profile:
        raise ValueError("source embedding profile differs from the library")
    precomputed = album.get("embeddings_dir")
    matrix, track_row, fingerprints = None, {}, {}
    if precomputed:
        if declared is None:
            raise ValueError("precomputed query tracks must declare their embedding_profile")
        directory = Path(base_dir) / precomputed
        ids, matrix = load_indexed_vectors(directory / "track_embeddings.npy", directory / "track_index.csv", "track_id")
        track_row = {tid: row for row, tid in enumerate(ids)}
        fingerprints = {name: _file_hash(directory / name) for name in ("track_embeddings.npy", "track_index.csv")}
    vectors, valid_ids, statuses, warnings = [], [], [], []
    for track in album["tracks"]:
        tid = track["track_id"]
        try:
            if precomputed:
                if tid not in track_row:
                    raise ValueError("track has no precomputed embedding")
                vector = _unit_vector(matrix[track_row[tid]], dimension)
            else:
                if not track.get("audio_path"):
                    raise ValueError("track has no local audio_path; a platform URL alone is insufficient")
                audio_path = (Path(base_dir) / track["audio_path"]).resolve()
                audio_hash = _file_hash(audio_path)
                fingerprints[tid] = audio_hash
                cache_key = _fingerprint({"audio": audio_hash, "profile": profile})
                cache_path = Path(cache_dir) / f"{cache_key}.npy"
                if cache_path.is_file():
                    vector = _unit_vector(np.load(cache_path, allow_pickle=False), dimension)
                else:
                    if encoder is None:
                        encoder = MertEncoder(profile)
                    if getattr(encoder, "profile", None) != profile:
                        raise ValueError("audio encoder profile differs from the library")
                    vector = _unit_vector(encoder(audio_path), dimension)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, vector, allow_pickle=False)
            valid_ids.append(tid)
            vectors.append(vector)
            statuses.append(dict(track_id=tid, status="success", error_code="", error_message=""))
        except (OSError, ValueError, RuntimeError) as exc:
            if fail_on_track_error:
                raise
            statuses.append(dict(track_id=tid, status="failed", error_code=type(exc).__name__, error_message=str(exc)))
            warnings.append(f"track {tid} was skipped: {exc}")
    if not vectors:
        raise ValueError("no usable query tracks; " + "; ".join(warnings))
    if len(valid_ids) < len(album["tracks"]):
        warnings.append(f"full query means {len(valid_ids)} usable tracks out of {len(album['tracks'])} declared tracks")
    return valid_ids, np.stack(vectors), statuses, fingerprints, warnings


def map_query_genres(album, artifacts, config):
    """Map source genre names into the local vocabulary, preserving unknown-label warnings.

    Args:
        album: Source album with explicit local_genre_ids and external genre_names.
        artifacts: Local library containing genre_ids.
        config: Pipeline settings with an optional genre_mapping of names to local ID lists.

    Returns:
        Tuple of unique local genre IDs and warnings. Numeric source genre IDs are
        never assumed to belong to the FMA namespace.
    """
    vocabulary = set(artifacts["genre_ids"])
    mapped = set(album["local_genre_ids"])
    if mapped - vocabulary:
        raise ValueError("explicit local_genre_ids contain unknown library IDs")
    names = config.get("local_genre_names", {})
    mapping = {name.casefold(): values for name, values in config.get("genre_mapping", {}).items()}
    warnings = []
    for name in album["genre_names"]:
        values = mapping.get(name.casefold(), names.get(name.casefold()))
        if values is None:
            warnings.append(f"unmapped source genre: {name}")
            continue
        values = _strings(values, f"genre mapping for {name}")
        if set(values) - vocabulary:
            raise ValueError(f"genre mapping for {name} references unknown local IDs")
        mapped.update(values)
    return sorted(mapped), warnings


def build_external_query(album, ids, vectors, request, artifacts, profile, config, warnings=None):
    """Aggregate a source album without adding any rows to the local library.

    Args:
        album: Normalized external metadata.
        ids: Usable source track IDs aligned with vectors.
        vectors: Unit float32 [T,D] track embeddings.
        request: Settings with the source-prefixed query ID and desired subset/method.
        artifacts: Local genre vocabulary and candidate metadata.
        profile: Library-compatible embedding settings.
        config: Genre mapping settings.
        warnings: Optional extraction warnings to retain.

    Returns:
        QueryRepresentation with a sampled query vector, locally mapped metadata and
        diversity computed from all usable tracks before sampling.
    """
    selected = sample_tracks(ids, request.track_setting, request.seed)
    rows = {tid: row for row, tid in enumerate(ids)}
    selected_vectors = vectors[[rows[tid] for tid in selected]]
    vector = aggregate(selected_vectors, request.aggregation, selected)
    genres, genre_warnings = map_query_genres(album, artifacts, config)
    metadata = {key: album[key] for key in ("title", "artist_names", "source_artist_ids", "source_url",
                "artwork_url", "genre_names", "release_date", "storefront", "upc")}
    metadata.update(declared_track_count=len(album["tracks"]), usable_track_count=len(ids))
    return QueryRepresentation(
        query_album_id=request.query_album_id, embedding=vector,
        selected_track_ids=[f"{album['query_album_id']}:track:{tid}" for tid in selected],
        embedding_profile=dict(profile), genre_ids=genres, artist_ids=list(album["local_artist_ids"]),
        diversity=compute_diversity(vectors), exclude_album_ids=list(album["exclude_album_ids"]),
        source=album["source"], metadata=metadata, warnings=list(warnings or []) + genre_warnings,
        aggregation=request.aggregation, track_setting=request.track_setting, seed=request.seed,
        track_embeddings=selected_vectors,
    )


def run_pipeline(config, project_root, providers=None, encoder=None):
    """Resolve a query source, prepare its representation and search the fixed local library.

    Args:
        config: Query-pipeline YAML settings, including input, paths and retrieval options.
        project_root: Root for configured library and output paths.
        providers: Optional platform adapter registry; adapters supply normalized metadata.
        encoder: Optional compatible track encoder for application integration or tests.

    Returns:
        RetrievalResponse. Saves response, query metadata and a provenance manifest.
        External runs also save query track vectors, status CSV and selected album vector.
    """
    root, paths = Path(project_root).resolve(), config["paths"]
    artifacts = load_retrieval_artifacts(root / paths["representation_dir"], root / paths["prepared_dir"])
    retrieval_config = config.get("retrieval", {})
    options = {field.name: retrieval_config[field.name] for field in fields(RetrievalRequest)
               if field.name in retrieval_config and field.name != "query_album_id"}
    input_config = config["input"]
    source = input_config.get("source")
    external, extra = None, {}
    if source == "local":
        request = RetrievalRequest(query_album_id=input_config["album_id"], **options)
        metadata = dict(source="local", album_id=request.query_album_id)
    else:
        album, base = load_album_input(input_config, root, providers)
        profile = resolve_embedding_profile(artifacts, config, root)
        artifacts = dict(artifacts, embedding_profile=profile)
        request = RetrievalRequest(query_album_id=album["query_album_id"], **options)
        ids, vectors, statuses, fingerprints, warnings = prepare_track_embeddings(
            album, base, profile, root / paths["cache_dir"], encoder,
            config.get("fail_on_track_error", False))
        genre_rows = read_table(root / paths["prepared_dir"] / "genres.csv", "genres")
        names = {}
        for row in genre_rows:
            names.setdefault(row["name"].casefold(), []).append(row["genre_id"])
        query_config = dict(config, local_genre_names=names)
        external = build_external_query(album, ids, vectors, request, artifacts, profile, query_config, warnings)
        metadata = dict(source=external.source, album_id=album["album_id"], **external.metadata,
                        genre_ids=external.genre_ids, local_artist_ids=external.artist_ids,
                        exclude_album_ids=external.exclude_album_ids, embedding_profile=profile)
        metadata["track_id_mapping"] = {track["track_id"]: f"{request.query_album_id}:track:{track['track_id']}"
                                        for track in album["tracks"]}
        extra = dict(ids=ids, vectors=vectors, statuses=statuses, fingerprints=fingerprints)
    response = retrieve(request, artifacts, retrieval_config, query_representation=external)
    provenance = dict(request=asdict(request), query=metadata, input_fingerprints=extra.get("fingerprints", {}),
                      retrieval_config=retrieval_config, representation=artifacts["representation_manifest"])
    run_id = _fingerprint(provenance)[:16]
    output = root / paths["output_dir"] / run_id
    output.mkdir(parents=True, exist_ok=True)
    save_retrieval_response(response, output / "response.json")
    _dump(output / "query.json", metadata)
    if external is not None:
        np.save(output / "query_embedding.npy", external.embedding, allow_pickle=False)
        np.save(output / "track_embeddings.npy", extra["vectors"], allow_pickle=False)
        namespaced = [f"{request.query_album_id}:track:{tid}" for tid in extra["ids"]]
        write_table(output / "track_index.csv", "track_index", [
            dict(row_index=i, track_id=tid) for i, tid in enumerate(namespaced)])
        write_table(output / "extraction_status.csv", "extraction_status", [
            dict(row, track_id=f"{request.query_album_id}:track:{row['track_id']}") for row in extra["statuses"]])
        _dump(output / "selected_tracks.json", external.selected_track_ids)
    files = {path.name: {"sha256": _file_hash(path)} for path in output.iterdir() if path.name != "manifest.json"}
    _dump(output / "manifest.json", dict(schema_version=SCHEMA_VERSION, module="query_pipeline",
          artifact_id=run_id, input_kind=source, query_source=metadata["source"],
          **provenance, files=files, warnings=response.warnings))
    print(f"retrieved {len(response.results)} local albums; saved query run to {output}")
    return response


def main(argv=None):
    """Run --config or --check-config through the pipeline's single CLI entry point.

    Args:
        argv: Optional command-line arguments; None uses process arguments.

    Returns:
        RetrievalResponse for a normal run, or None for a configuration check.
    """
    return run_module("query_pipeline", run_pipeline, argv)


if __name__ == "__main__":
    main()
