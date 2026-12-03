# Query Pipeline and UI

`album_similarity/query_pipeline.py` converts different album inputs into a query and searches the existing local library:

```text
Input adapter → track embeddings → sampling/aggregation → retrieval
```

## Inputs

Configure `input` in `configs/query_pipeline.yaml`:

| Source | Input |
|---|---|
| `local` | Existing local `album_id` |
| `manifest` | `path` to an external album JSON |
| Platform provider | Registered callable or `adapter: package.module:function` |

An external audio manifest can contain:

```json
{
  "source": "uploaded",
  "album_id": "my-album",
  "title": "My Album",
  "genre_names": ["Rock"],
  "tracks": [{"track_id": "track-1", "audio_path": "audio/track-1.wav"}]
}
```

Audio paths are relative to the manifest. For precomputed input, provide `embeddings_dir` containing `track_embeddings.npy` and `track_index.csv`, plus a matching `embedding_profile`.

Optional `local_genre_ids`, `local_artist_ids` and `exclude_album_ids` use local library IDs. Genre names resolve through `genre_mapping`, then local names ignoring case. Unknown names generate warnings; platform artist IDs are not automatically mapped.

A provider accepts `(input_config, project_root)` and returns the same album dictionary, optionally with `base_dir`. Platform clients and audio acquisition are not built in. Metadata or a platform URL alone cannot produce audio embeddings.

## Functions

| Function | Input → output |
|---|---|
| `load_album_input` | Source settings → normalized metadata and asset base directory |
| `resolve_embedding_profile` | Library and configuration → declared compatible profile |
| `prepare_track_embeddings` | Album, paths, profile and encoder → `[T,D]` vectors, IDs, statuses, fingerprints and warnings |
| `map_query_genres` | Source labels and local vocabulary → mapped IDs and warnings |
| `build_external_query` | Metadata, track vectors and request → `QueryRepresentation` |
| `MertEncoder` | Profile and local audio → track embedding; loads MERT on demand |
| `run_pipeline` / `main` | Configuration and optional providers/encoder → response and saved artifacts |

Sampling, mean/medoid aggregation and diversity reuse `representation.py`. Diversity uses all usable tracks before sampling. Failed tracks are reported; `fail_on_track_error: true` stops immediately. Cache keys include audio content and the full profile.

## Compatibility and outputs

External and library embedding profiles must match, not just their dimensions. Read the profile from the upstream manifest or configure `paths.embedding_profile` with a library-owner-confirmed JSON.

Audio encoding requires the actual model name, pinned revision, dimension, sample rate, last hidden layer, mean pooling and L2 normalization. Supported preprocessing is mono librosa/soxr_hq decoding without amplitude normalization, using either the full input or a configured center segment.

Outputs under `paths.output_dir/<run_id>/` are:

- `response.json`, `query.json`, `manifest.json`: rankings, metadata and provenance.
- External queries also save `query_embedding.npy`, `track_embeddings.npy`, `track_index.csv`, `extraction_status.csv` and `selected_tracks.json`.

External queries never modify the candidate library.

## Run

From the repository root, prepare the local library and configure input/profile paths:

```bash
python -m pip install -e ".[audio]"
python -m album_similarity.query_pipeline --config configs/query_pipeline.yaml
```

Local and precomputed-vector inputs need only base dependencies.

## UI

```bash
python -m pip install -e ".[ui,analysis]"
python -m album_similarity.ui --config configs/ui.yaml
```

Use Streamlit 1.28 or later and open the printed Local URL. The page provides local album search, sampling/aggregation settings, genre weighting, artist exclusion, Top-K, explained Surprise strategies and track playback when audio exists. Other tabs show saved experiments and dataset information.

The UI reads prepared metadata, track embeddings and album representations. It does not run MERT or experiments interactively. External input forms are not yet included; they can call this pipeline later.
