# Album Similarity Retrieval using Music Embeddings and Genre Information
LIACS, Leiden University
| Team                  | Student ID |                                      | 
| :--------             | :---:      | :------                              |
| **Binghao Guo**       | s4640667   | https://github.com/BGuoMax           |
| **Shubham Gusain**    | s4846761   | https://github.com/shubhamgusain2112 |
| **Zhou Tong**         | s4854756   | https://github.com/ztong3771         |
| **Siwen Zhang**       | s4683226   | https://github.com/ssswzh            |

### Prerequisites
We are working in Python 3.11 and I think FFmpeg will be necessary as well so install those.

Copy and paste :)

### Clone the repo

```
git clone https://github.com/shubhamgusain2112/Album_Similarity_Retrieval.git
cd .\Album_Similarity_Retrieval
```

### Set up the ```.venv```

```
python -m venv .venv
.\.venv\Scripts\activate
# or use uv
uv venv --python 3.11
uv sync
source .venv/bin/activate
```

### Dataset:
Download FMA Medium dataset [[Link]](https://github.com/mdeff/fma) and metadata, unzip them to `data/raw/` folder:
```bash
mkdir -p data/raw/
curl -O https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
python -m zipfile -e fma_metadata.zip data/raw/
curl -O https://os.unil.cloud.switch.ch/fma/fma_medium.zip
python -m zipfile -e fma_medium.zip data/raw/
```
or on Windows:
```
mkdir -p data/raw/
curl.exe -O https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
python -m zipfile -e fma_metadata.zip data/raw/
curl.exe -O https://os.unil.cloud.switch.ch/fma/fma_medium.zip
python -m zipfile -e fma_medium.zip data/raw/
```

### Directory structure
The Python package lives directly in the project root:

```text
Album_Similarity_Retrieval/
├── .streamlit/
│   └── config.toml              # UI config
├── album_similarity/
│   ├── __init__.py
│   ├── contracts.py             # shared data formats (requests, responses, tables)
│   ├── utils.py
│   ├── data.py                  # FMA metadata, data/prepared/
│   ├── audio.py                 # MERT embedding extraction
│   ├── adapt_embeddings.py      # cleans and normalizes raw track embeddings
│   ├── representation.py        # album vectors (mean / medoid), sampling, diversity
│   ├── retrieval.py             # similarity search
│   ├── baseline.py              # temporary audio-only search
│   ├── evaluation.py            # experiments (RQ1-RQ3), statistics, figures
│   ├── query_pipeline.py        # outside albums -> embeddings -> search
│   ├── query_audio.py           # MERT encoder for outside audio
│   ├── apple_music.py           # Apple Music lookup and previews
│   ├── hosting.py               # rebuilds search files for the hosted app
│   ├── ui.py                    # Streamlit app
│   └── ui_apple.py              # Apple Music input in the Search tab
├── configs/                     # one .yaml per module, plus ui_hosted.yaml,
│                                #   apple_genres.yaml, library_embedding_profile.json
├── data/
│   ├── raw/                     # FMA data goes here
│   │   ├── fma_medium/
│   │   └── fma_metadata/
│   ├── prepared/                # created by data.py (the files the hosted app needs are pushed)
│   ├── embeddings/
│   │   ├── track_embeddings.npy # MERT track embeddings
│   │   ├── manifest.json
│   │   └── default/             # created by adapt_embeddings.py
│   └── representations/
│       └── default/             # created by representation.py
├── docs/
│   ├── data_preparation.md
│   ├── query_pipeline_and_ui.md
│   ├── representation_and_evaluation.md
│   └── retrieval_development.md
├── hosted/
│   ├── streamlit_app.py         # hosted entry point (Streamlit Community Cloud)
│   └── requirements.txt
├── outputs/
│   ├── tracks.csv               # track list the embeddings were extracted from
│   ├── experiments/             # results, summary tables and figures/
│   └── retrieval/
├── tests/
├── test_embedding.npy
├── LICENSE
├── pyproject.toml
├── uv.lock
└── README.md
```

The root `data/` directory stores dataset files.

### Install the packages for running the code
On top of the `.venv` setup above (run from the repo folder, with the `.venv` active):

```
pip install -e ".[analysis,ui]" pytest
# or use uv
uv sync --extra analysis --extra ui
uv pip install pytest
```

### Run everything locally
Run these from the repo folder, in this order. Each step uses the output of the one before.


1. Prepare the FMA metadata (needs the dataset in data/raw/)
```
python -m album_similarity.data --config configs/data.yaml
```
2. Clean and normalize the track embeddings (already in the repo)
```
python -m album_similarity.adapt_embeddings
```
3. Build the album vectors and diversity scores
```
python -m album_similarity.representation --config configs/representation.yaml
```
4. Run the experiments and make the plots
```
python -m album_similarity.evaluation --config configs/evaluation.yaml
python -m album_similarity.retrieval_experiments
```
5. Start the app
```
python -m album_similarity.ui --config configs/ui.yaml
```
Check
```
python -m pytest -q tests/
```

The plots are saved in `outputs/experiments/figures/`.

More details on every step and output file: `docs/representation_and_evaluation.md`.

## Run locally with Apple Music
The hosted version only searches the FMA albums. To use an Apple Music album as the query, run the app on your own computer:

1. Do the setup above (clone, `.venv`, FMA Medium and metadata in `data/raw/`).
2. Install [FFmpeg](https://ffmpeg.org/download.html) and make sure `ffmpeg -version` works in your terminal (it decodes Apple's previews).
3. Install the packages, including the `audio` extra (PyTorch, Transformers, librosa):
```
pip install -e ".[audio,analysis,ui]"
# or, with uv (list every extra in one command; uv sync removes extras you leave out)
uv sync --extra audio --extra analysis --extra ui
```
4. Run steps 1-3 of "Run everything locally" once, if you haven't.
5. Start the app:
```
python -m album_similarity.ui --config configs/ui.yaml
```
6. In the Search tab, choose **Apple Music**, paste an album link (or type artist and album) and press **Find**, then **Embed previews**. The first time downloads the MERT model (about 400 MB).

Apple's 30-second previews are embedded with the same settings as the library (`configs/library_embedding_profile.json`). They are deleted when you stop the app with Ctrl+C; the embeddings stay cached in `outputs/query_cache/`. Details: `docs/query_pipeline_and_ui.md`, section Apple Music.

## Hosted version
`hosted/streamlit_app.py` runs the FMA-only version on [Streamlit Community Cloud](https://streamlit.io/cloud), straight from this repository:

- It needs only the files in the repository: the prepared metadata in `data/prepared/` and the raw embeddings in `data/embeddings/`. On its first start it rebuilds the normalized embeddings and album vectors (`album_similarity/hosting.py`).
- `hosted/requirements.txt` is used instead of `uv.lock`, so no PyTorch is installed.
- The FMA audio is not in the repository (about 22 GB), so each track links to its page on freemusicarchive.org instead of playing.

To deploy: sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **Create app**, pick this repository and branch, and set the main file path to `hosted/streamlit_app.py`. Every push to that branch updates the app.

To update the committed metadata after changing the data step, re-run step 1 and commit the files in `data/prepared/` that `.gitignore` allows.

Track titles, artist names and FMA links come from the FMA metadata (`tracks.csv` and `raw_tracks.csv` in `fma_metadata.zip`), which the FMA dataset authors release under CC BY 4.0.
