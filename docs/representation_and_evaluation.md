# Album Representation & Evaluation


## 1. Reproduce the results

### Prerequisites

- The repository cloned, with the project's virtual environment active and dependencies
  installed: `python -m pip install -e ".[analysis]"` (adds `scipy` and `matplotlib`).
- FMA Medium audio and `fma_metadata` in `data/raw/` exactly as described in
  `docs/data_preparation.md`.
- Embedding outputs, which are committed to the repo:
  `data/embeddings/track_embeddings.npy`, `data/embeddings/manifest.json`, and
  `outputs/tracks.csv`.

All commands run from the repository root. They are the same in PowerShell and in a
Unix shell.

### Steps

| # | Command | What it does | Expected result |
|---|---|---|---|
| 1 | `python -m album_similarity.adapt_embeddings` | Converts raw embeddings into contract form (see §3.1) | 22514 retained tracks, 14 failed, 4 albums drop below 3 tracks |
| 2 | `python -m album_similarity.data --config configs/data.yaml` | metadata tables | `data/prepared/albums.csv` with about 3397 rows |
| 3 | `python -m album_similarity.representation --config configs/representation.yaml` | Album vectors, diversity, sampling plan | 3393 eligible albums, 4 excluded, 206,973 sampling rows. Takes about 10 s |
| 4 | `python -m album_similarity.evaluation --config configs/evaluation.yaml` | All experiments, statistics, figures | 413,946 stability rows. Takes about 5 min |
| 5 | `python -m pytest -q tests/` | Full test suite | All tests pass |

Step 1 only needs to run once per machine. Step 2 must have produced a nonempty
`albums.csv`: if it has only a header row, the audio was not found (check
`data/prepared/quality_report.json` → `audio_exclusions`).

For a quick check before a full run, set `max_query_albums: 100` in
`configs/evaluation.yaml`. Evaluation then uses a fixed, hash-chosen subset of 100
albums and finishes in about 10 seconds.

### Reproducibility guarantees

- **Same inputs give byte-identical outputs on the same machine.** No timestamps or
  absolute paths are written, all randomness comes from seeds (§3.3), and every
  manifest records a SHA-256 for each file it lists, so a rerun can be checked with
  `git diff` or by comparing hashes.
- Across different machines, the floating-point math in BLAS libraries can differ in
  the last bits. This can, very rarely, swap two albums whose scores tie to about 1e-7.
  The summary statistics are not affected in any meaningful way.
- `evaluation` refuses to run if its `seed`, `repeats`, `track_settings` or
  `aggregations` differ from the ones the representation run used. The experiments
  regenerate the sampling plan, and this check guarantees it is the same plan that was
  saved.

---

## 2. Output files

### `data/representations/default/` (from `representation`, gitignored)

| File | Contents |
|---|---|
| `album_index.csv` | `row_index, album_id`. Row *i* of both album matrices is this album |
| `album_embeddings_mean.npy` | float32 `[3393, 768]`, unit-length rows: the mean of each album's track vectors, renormalized |
| `album_embeddings_medoid.npy` | float32 `[3393, 768]`: each album's most central real track |
| `eligible_albums.csv` | `album_id, valid_track_ids, valid_track_count, has_genres` |
| `album_stats.csv` | `album_id, valid_track_count, diversity_mean_cosine_distance` |
| `sampling_plan.csv` | One row per (album, setting, repeat): the derived `seed` and the `selected_track_ids` |
| `exclusions.json` | Excluded albums and unavailable album/setting pairs, each with a reason |
| `manifest.json` | Config snapshot, counts, diversity summary, file hashes, ID and seed conventions |

### `outputs/experiments/` (from `evaluation`)

| File | Contents |
|---|---|
| `stability.csv` | One row per (album, aggregation, setting, repeat): `top5_overlap`, `embedding_cosine`, `diversity`. 33 MB, so it's gitignored; rerun to regenerate |
| `weight_sensitivity.csv` | RQ3 rows. Empty until D's `retrieve()` exists |
| `surprise_comparison.csv` | Surprise A vs B rows. Empty until D's `retrieve()` exists |
| `summary.csv` | `experiment, metric, group, count, mean, std`. Album-level: repeats are averaged within each album first, `count` is a number of albums, and `std` uses ddof=1 |
| `analysis.json` | RQ1 mean-vs-medoid tests, RQ2 correlations, diversity tertiles, coverage, confounds, and plain-language methods notes |
| `skipped.json` | Every skipped case with its reason |
| `figures/*.png` | Plots for RQ1, RQ2, and (once available) RQ3 and Surprise |
| `config.json`, `manifest.json` | Config snapshot; retrieval backend used; file hashes |

---

## 3. Design decisions and conventions

These rules are shared with D's retrieval and the UI. Changing one means changing it
everywhere.

### 3.1 Embedding adaptation (`album_similarity/adapt_embeddings.py`)

B's raw matrix is aligned row by row with `outputs/tracks.csv`, stores the 14 failed
extractions as zero vectors, and is not normalized. The adapter makes four changes:

1. Removes the failed rows. It cross-checks two signals, zero vectors in the matrix and
   the failure list in B's manifest, and stops if they disagree.
2. L2-normalizes every remaining row.
3. Writes `track_index.csv`, so rows are identified by `track_id` and row order no
   longer matters anywhere downstream.
4. Writes `extraction_status.csv`, covering all 22,528 tracks.

It reads `outputs/tracks.csv` on purpose: B's matrix is aligned to that exact file.
Never pair B's matrix with a regenerated `tracks.csv`.

### 3.2 IDs and ordering

IDs are strings. Whenever IDs need an order, numeric IDs sort **numerically**, so `"9"`
comes before `"10"`. This is the same rule as `data._sort_id`. It is used for album row
order, sampling, medoid tie-breaks, and ranking tie-breaks.

### 3.3 Sampling and seeds

- `one` → 1 track, `three` → 3 tracks, `five` → 5 tracks, `half` → ceil(n/2) tracks,
  `full` → every track. Albums need at least 3 valid tracks (`min_tracks: 3`), so every
  setting except `five` is available for every eligible album. `five` needs 5 tracks
  and raises `ValueError` otherwise. It was added for the UI; the experiments still use
  one / three / half / full, so the RQ1/RQ2 results are unchanged.
- Each plan row's seed is `derive_sampling_seed(seed, album_id, setting, repeat_id)`, a
  SHA-256 digest of those four values. It does not use Python's `hash()`, which is
  randomized per process.
- **Query convention:** `retrieve()` must select query tracks with
  `sample_tracks(valid_track_ids, request.track_setting, request.seed)`. The
  experiments pass each plan row's own seed, so every request reproduces exactly that
  row's tracks.

### 3.4 Aggregation and diversity

- **Mean:** the average of the track vectors, rescaled to length 1.
- **Medoid:** the real track with the smallest total cosine distance to the album's
  other tracks. Ties within 1e-6 go to the smallest `track_id`, so a two-track album
  always picks its smaller ID.
- **Diversity:** the mean cosine distance from each track to the full-album mean,
  computed from all valid tracks. It is the same value whichever aggregation is used
  for retrieval. The values are small (median about 0.06, range 0.004–0.27) because
  MERT track vectors are all fairly similar to each other.

### 3.5 Exclusions

Four albums (`13766`, `16454`, `16911`, `19194`) are excluded. Each lost one track to a
failed extraction and dropped from 3 valid tracks to 2. Albums without genre labels stay
in. Retrieval reports their genre score as `None`, and that does not affect RQ1/RQ2,
which run audio-only.

---

## 4. For Person D: making `retrieve()` work with the experiments

Evaluation already calls retrieval through the shared interface. Until
`retrieval.retrieve` is implemented, `retrieval_backend: auto` falls back to an
audio-only stand-in, `album_similarity/baseline.py`. Once your functions stop raising
`NotImplementedError`, `auto` switches to them automatically; no evaluation code changes
are needed.

### 4.1 The artifacts dictionary

`retrieval.load_retrieval_artifacts(representation_dir, prepared_dir)` must return a
dictionary. The experiments read the keys below. `baseline.load_baseline_artifacts`
builds exactly this dictionary, so you can call it from your loader or copy it:

| Key | Type | Used for |
|---|---|---|
| `album_ids` | `list[str]` | eligible albums, in the row order of the album matrices |
| `album_row` | `dict[str, int]` | album → matrix row |
| `album_matrices` | `{"mean": [A,D], "medoid": [A,D]}` float32 | precomputed full-album vectors |
| `track_ids`, `track_row`, `track_embeddings` | as named; float32 `[N,D]` | building partial query vectors |
| `valid_track_ids` | `dict[str, list[str]]` | sampling (numeric order) |
| `diversity` | `dict[str, float]` | `RetrievalResponse.diversity` and the RQ2 analysis |
| `albums` | `dict[str, record]` from `albums.csv` | `artist_ids` (same-artist exclusion), `genre_ids`, `title` |
| `has_genres` | `dict[str, bool]` | missing-genre handling |
| `album_genres`, `genre_row` | A's multi-hot matrix `[A_all, G]` and album → row | genre similarity |

The track embeddings live in `data/embeddings/default/` (written by the adapter), not
in `representation_dir`. Read them from `retrieval.yaml`'s `paths.embeddings_dir`.

### 4.2 Requirements on `retrieve()`

1. **Follow the seed convention in §3.3.** Evaluation checks this on every call. If
   `response.selected_track_ids` differs from the sampling plan, it stops with a
   message naming the album and seed.
2. **Candidates are complete albums.** Only the query is sampled; candidate albums use
   their precomputed full vectors.
3. **Exclude the query album**, plus albums that share any artist when
   `exclude_same_artist` is true.
4. **Order results by descending `final_score`, then ascending `album_id` in numeric
   order** (§3.2).
5. **Never invent results.** If there are fewer candidates than `top_k`, return fewer.
   Evaluation records those cases as skipped.
6. **Surprise modes:** evaluation calls these with `top_k` equal to the number of
   albums, so `len(results)` is the number of candidates that pass the strategy's
   filter. An empty `results` list is valid and is kept as a `no_candidates` row.
7. **Fill `genre_score`** (or `None` when either album has no genres) and
   `surprise_score` (Surprise modes only), because RQ3 and the Surprise comparison
   summarize them.
8. Implement `build_query_representation(request, artifacts)` returning
   `(query_vector, selected_track_ids)`; evaluation uses it for `embedding_cosine`.

### 4.3 How to verify your implementation

At `genre_weight: 0.0` in standard mode, your ranking should equal the baseline's,
provided `normalize_audio_scores` is monotonic (a min-max rescale is). So:

1. Set `max_query_albums: 200` and `retrieval_backend: baseline`, run evaluation, and
   keep a copy of `outputs/experiments/summary.csv`.
2. Set `retrieval_backend: shared` and run again.
3. The `stability` rows of the two summaries should match to about the third decimal.
   Exact equality is expected unless two candidates score within floating-point noise
   of each other. Larger differences point to tie-breaking (§3.2), candidate exclusion,
   or the seed convention (§3.3).

`retrieval_backend: shared` fails loudly instead of falling back, so use it to be sure
your code is the one being run.

---

## 5. Results so far

These were produced with the **baseline backend** (audio-only, standard mode) on all
3393 albums. RQ1/RQ2 use `genre_weight 0.0`, so D's backend should reproduce them
exactly (§4.3). RQ3 and Surprise Me have not run yet. Values are album-level means.

### RQ1: Stability with partial albums; mean vs medoid

| Setting | Top-5 overlap (mean) | Top-5 overlap (medoid) | Cosine to full (mean) | Cosine to full (medoid) |
|---|---|---|---|---|
| one | 0.204 | 0.279 | 0.936 | 0.900 |
| three | 0.582 | 0.541 | 0.988 | 0.945 |
| half | 0.532 | 0.446 | 0.988 | 0.930 |
| full | 1.000 | 1.000 | 1.000 | 1.000 |

- With one track, the medoid has higher top-5 overlap but lower vector cosine. With
  three tracks or half the album, the mean is more stable on both measures. All of these
  differences are significant (Wilcoxon signed-rank, p < 1e-45; see
  `analysis.json → rq1_aggregation`).
- **Caveat: "three" vs "half".** "three" looks more stable than "half" even though both
  hear about 57% of the album on average. That's because 600 albums (17.7%) have exactly
  3 tracks, so "three" hears the whole album and scores 1.0 by definition. Without them,
  "three" drops to 0.492 (mean) and 0.442 (medoid), below "half". Use
  `analysis.json → diversity → coverage` and `figures/stability_by_fraction.png`, not the
  raw "three" average.
- `ranking_consistency` (Spearman's rho on the shared top-5 albums) is defined only
  when at least two albums are shared, so its `count` in `summary.csv` is below 3393.
  Treat it as secondary.

### RQ2: Diversity vs stability

The more varied an album is, the less stable its retrieval with a partial album. Spearman
correlations between diversity and album-mean top-5 overlap (n = 3393 albums):

| Setting | mean | medoid |
|---|---|---|
| one | −0.71 | −0.53 |
| three | −0.59 | −0.39 |
| half | −0.55 | −0.20 |

By diversity tertile (mean aggregation, "three"), top-5 overlap falls from 0.744 (low)
to 0.592 (mid) to 0.410 (high).

Caveats to state in the report:

- **Use top-5 overlap, not embedding cosine, as the RQ2 outcome.** With mean
  aggregation, the cosine between one random track and the album mean averages exactly
  1 − diversity, so that correlation (−0.99) holds by definition and is not a finding.
- **Diversity correlates with album size** (rho = 0.28), and "three" hears a smaller
  fraction of larger albums. The "half" setting, which always hears the same fraction,
  shows the same negative relationship, so size alone doesn't explain it.

Figures: `stability_by_setting.png`, `stability_by_fraction.png`,
`diversity_scatter_mean.png`, `diversity_scatter_medoid.png`, `diversity_groups.png`.

---

## 6. The UI

Run it with:

```
python -m pip install -e ".[ui]"
python -m album_similarity.ui --config configs/ui.yaml
```

This opens the Streamlit app in a browser (normally at http://localhost:8501). It needs
the representation outputs (steps 1–3). The "Experiment results" tab also needs step 4,
or the committed `outputs/experiments/` files.

- **Look:** light theme only, white / black / green, JetBrains Mono, from
  `.streamlit/config.toml`. Its `toolbarMode = "minimal"` removes the app menu, which
  is where Streamlit's light/dark switch lives. The launcher starts Streamlit from the
  repository root so it finds that file. The font loads from Google Fonts; offline, it
  falls back to Courier Prime (if installed) or the system monospace font.
- **Search:** one search box near the top of the page. Typing matches album titles
  *and* genre names. Genre tags above it narrow the list. A parent genre such as Rock
  also matches its subgenres (Punk, Hardcore, ...), and several tags match albums with
  any of them. "random" picks an album from the current list.
- **How many tracks should be used?** 1, 3, 5, half of the album, or the full album.
  "5 tracks" is offered only for albums with at least 5 tracks (2246 of 3393). The seed,
  mean/medoid, genre weight, and same-artist toggle are under "more options".
- **Experiment results:** RQ1/RQ2 tables and figures, read from `outputs/experiments/`.
  Nothing is recomputed.
- **Before D's retrieval exists:** the UI uses the same `auto` backend choice as
  evaluation (`retrieval_backend` in `configs/ui.yaml`). Under the baseline, the
  genre-weight slider is fixed at 0 and Surprise Me is disabled; both say why on screen.
  They switch on by themselves once `retrieval.retrieve` is implemented. The Surprise
  strategy has no preselected default until `surprise.default_strategy` is set in
  `configs/retrieval.yaml`.
- Every query goes through `retrieve()` with a `RetrievalRequest`. The UI never samples
  tracks or scores albums itself, so it always matches the experiments.
- Artist and track names are not in A's prepared tables, so the UI shows artist IDs and
  track IDs. Showing names would need an extra column from A's data module.

---

## 7. Files added or changed by Part C

| Path | Status |
|---|---|
| `album_similarity/adapt_embeddings.py` | new |
| `album_similarity/representation.py` | implemented |
| `album_similarity/evaluation.py` | implemented |
| `album_similarity/baseline.py` | new; temporary audio-only retrieval |
| `album_similarity/ui.py` | implemented (Streamlit) |
| `configs/ui.yaml` | `retrieval_backend`, `paths.retrieval_config` |
| `.streamlit/config.toml` | new; UI theme (light only, colours, font) |
| `album_similarity/contracts.py` | `five` added to `TrackSetting` (additive; see §3.3) |
| `tests/test_ui.py` | new; runs the page against a recording stand-in for Streamlit |
| `configs/representation.yaml` | `min_tracks: 3`, `paths.genre_index` |
| `configs/evaluation.yaml` | `retrieval_backend`, `max_query_albums`, `paths.retrieval_config` |
| `tests/test_representation.py`, `tests/test_representation_pipeline.py`, `tests/test_evaluation.py` | new |
| `.gitignore` | ignores `outputs/experiments/stability.csv` |
| `docs/representation_and_evaluation.md` | this file |