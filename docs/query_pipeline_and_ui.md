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

A provider accepts `(input_config, project_root)` and returns the same album dictionary, optionally with `base_dir`. Apple Music is built in (see [Apple Music](#apple-music)); other platforms need their own provider that downloads audio. Metadata or a platform URL alone cannot produce audio embeddings.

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

Use Streamlit 1.40 or later and open the printed Local URL. The Search tab takes its query album from the FMA library or from Apple Music (switch at the top). Under the search, one row holds the track-count pills, a Settings pop-out (seed, mean/medoid, genre weight, hide same artist) and a Surprise me pop-out with the two strategies; every control has a help tooltip and a line below shows the current settings. Then come the query album, the Surprise pick when one was asked for, and the Top-K. Every album card has a player whose track list is sorted by similarity to the query album vector, so the closest track plays first; FMA audio comes from `data/raw/fma_medium`. Other tabs show saved experiments and dataset information.

Track lists show titles from `data/prepared/track_info.csv` and link each track to its FMA page. The hosted version (`hosted/streamlit_app.py`, `configs/ui_hosted.yaml`) searches FMA albums only: it has an Apple Music tab pointing to the README's local setup, and its players link to FMA instead of playing local files. The UI reads prepared metadata, track embeddings and album representations and never runs experiments. MERT runs only for Apple Music queries (next section).

## Apple Music

`album_similarity/apple_music.py` is a provider for this pipeline. It reads an album from Apple's public iTunes Search API (no key): the tracklist, a 30-second preview per song and the album's primary genre. FMA Medium is also 30-second clips. Previews are AAC; ffmpeg converts them to float WAV at their own sample rate and channel count, then `MertEncoder` applies the library profile (librosa mono, soxr_hq resampling to 24 kHz, full clip, last hidden state, mean pooling, L2). Songs without a preview are reported as unusable tracks.

The Apple genre is translated to FMA genre names with `configs/apple_genres.yaml`, then resolved through `genres.csv`. Names that don't resolve give an `unmapped source genre` warning; with no match, the genre score is unavailable and ranking falls back to audio. Apple artist IDs are not mapped, so same-artist exclusion does not apply.

Requirements:

- `ffmpeg` on the PATH and the `audio` extra (`python -m pip install -e ".[audio,ui]"`).
- `configs/library_embedding_profile.json` (in the repository, because every copy must embed outside audio the way the library was built), as `paths.embedding_profile` expects:

```json
{"model_name": "m-a-p/MERT-v1-95M", "revision": "main", "sample_rate": 24000,
 "layer": "last_hidden_state", "pooling": "mean", "segment_strategy": "full",
 "segment_seconds": null, "dimension": 768, "l2_normalize": true, "decoder": "librosa",
 "resample_type": "soxr_hq", "mono": true, "amplitude_normalization": "none"}
```

`audio.py` loaded MERT without a pinned revision. Replace `"main"` with the commit the library was extracted with, from the extraction machine: `cat ~/.cache/huggingface/hub/models--m-a-p--MERT-v1-95M/refs/main`.

**UI:** choose Apple Music at the top, then paste an album link (`https://music.apple.com/<store>/album/<name>/<id>`) or search text, with the two-letter storefront in the small box, and press Find. "Embed previews" downloads and embeds them once; changing the track count or settings afterwards only reruns retrieval. The album gets the same card, player, results and Surprise pick as an FMA album; hiding same-artist albums isn't offered because Apple artists can't be matched to FMA artists. Settings are under `apple_music` in `configs/ui.yaml`.

**CLI:** set the input in `configs/query_pipeline.yaml`:

```yaml
input:
  source: apple_music
  adapter: album_similarity.apple_music:provider
  url: https://music.apple.com/us/album/<name>/<id>
```

Optional input keys: `country` (overrides the link's storefront), `preview_dir` (default `outputs/query_cache/apple_music`) and `genre_map` (default `configs/apple_genres.yaml`).

Downloaded previews stay under `preview_dir` while the app runs and are deleted when it quits (`python -m album_similarity.ui` cleans up after Streamlit stops, and at start if an earlier run crashed). Embeddings stay in `paths.cache_dir` (about 3 KB per track, gitignored), so reopening an album re-downloads its previews but skips MERT.