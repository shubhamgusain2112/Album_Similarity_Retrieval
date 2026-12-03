# Album Retrieval

`album_similarity/retrieval.py` searches a precomputed local album library. The CLI, UI and experiments share `retrieve(request, artifacts, config, query_representation=None)`.

## Inputs and outputs

- **Library:** prepared album metadata and genre vectors; album matrices, indexes, eligible tracks, diversity statistics and a representation manifest. Track embeddings are located through the manifest or an explicit directory.
- **Request:** query ID, mean/medoid aggregation, track setting, seed, genre weight, Top-K, artist exclusion and mode.
- **External query:** optional `QueryRepresentation` with a compatible vector, mapped metadata, selected tracks, diversity and embedding profile.

IDs are strings. Audio matrices are unit float32 arrays with explicit row indexes. Only the query is sampled; candidates use complete albums.

The API returns `RetrievalResponse`: selected tracks, track count, diversity, ranked albums, similarity scores, shared genres and warnings. The CLI saves `<request_id>.json` and `<request_id>.manifest.json` under `paths.output_dir`.

## Functions

| Function | Input → output |
|---|---|
| `load_retrieval_artifacts` | Artifact directories → validated, ID-aligned library dictionary |
| `validate_retrieval_artifacts` | Library dictionary → validation or error |
| `build_query_representation` | Request and library → `[D]` query vector and selected IDs |
| `validate_external_query` | External query, request and library → compatibility validation |
| `filter_candidates` | Query and artist settings → eligible candidate IDs |
| `compute_similarities` | `[D]` query and `[C,D]` candidates → audio cosine scores |
| `compute_genre_similarities` | Genre vectors and availability mask → scores or `None` |
| `normalize_audio_scores` | Raw cosine → `(cosine + 1) / 2` |
| `fuse_scores` | Audio, genre and weight `w` → `(1-w)*audio + w*genre` |
| `rank_top_k` | IDs, scores and K → ranked candidate positions |
| `rank_surprise` | Scores, strategy and thresholds → positions and Surprise scores |
| `build_retrieval_response` | Ranked scores and query details → response dataclass |
| `retrieve` | Request, library and settings → `RetrievalResponse` |
| `save_retrieval_response` | Response and path → JSON file path |
| `run_pipeline` / `main` | Configuration → load, retrieve and save |

## Behavior

Track settings are `one`, `three`, `five`, `half` and `full`. The query is excluded; same-artist exclusion is optional. Ties use numeric-aware album ID order. Insufficient candidates produce fewer results.

Missing genres return `None`. `audio_fallback` retains audio scores; `exclude` requires a labeled query and removes unlabeled candidates. RQ3 uses `exclude` to keep candidates fixed across weights.

| Mode | Ranking |
|---|---|
| `standard` | Fused score |
| `surprise_a` | High genre, low audio; score = genre − audio |
| `surprise_b` | High audio, low genre; score = audio − genre |

Surprise applies configured high/low percentiles, currently 80/30, to eligible labeled candidates and requires a positive difference. Empty results are valid. `final_score` remains the fused score; `surprise_score` is separate.

External queries require the library's embedding profile and locally mapped genre/artist IDs. They do not change the library. See [Query Pipeline and UI](query_pipeline_and_ui.md).

## Run

From the repository root in the project environment, set library paths and an existing `query_album_id` in `configs/retrieval.yaml`:

```bash
python -m album_similarity.retrieval --config configs/retrieval.yaml
```

For UI or repeated queries, call `load_retrieval_artifacts` once and reuse its dictionary. Retrieval does not perform MERT inference.
