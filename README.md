# Album Similarity Retrieval using Music Embeddings and Genre Information
LIACS, Leiden University
| Team                  | Student ID | Github Link                                                  | 
| :--------             | :---:      |                                                      ------: |
| **Binghao Guo**       | s4640667   | [BGuoMax](https://github.com/BGuoMax)                        |
| **Shubham Gusain**    | s4846761   | [shubhamgusain2112](https://github.com/shubhamgusain2112)    |
| **Zhou Tong**         | s4854756   | [ztong3771](https://github.com/ztong3771)                    |
| **Siwen Zhang**       | s4683226   | [ssswzh](https://github.com/ssswzh)                          |

## Try it out online!
[albumsimilarity.streamlit.app](https://albumsimilarity.streamlit.app/)

## Online app or localhost?
If you'd like to check out the features of this project (limited to the FMA medium dataset catalogue), visit the online app from the link [above](#try-it-out-online).

If you'd like to try out the full implementation or search for your album using Apple Music, follow the steps outlined [below](#prerequisites).

## Prerequisites
This project uses **Python 3.11** and requires **FFmpeg**.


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

# Or use uv:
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
If ```curl``` asks for a URL on windows, quit and run ```curl.exe -O``` instead of ```curl -O```.

### Install the packages for running the code
On top of the `.venv` setup above (run from the repo folder, with the `.venv` active):

```
pip install -e ".[analysis,ui]" pytest

# Or use uv:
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
python -m album_similarity.data_statistics
python -m album_similarity.retrieval_experiments
```
5. Start the app
```
python -m album_similarity.ui --config configs/ui.yaml
```

If the locally hosted app does not launch automatically, check ```localhost:8501``` (default localhost for streamlit) in your browser.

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

# Or, with uv (list every extra in one command; uv sync removes extras you leave out):
uv sync --extra audio --extra analysis --extra ui
```
4. Run steps 1-3 of [Run everything locally](#run-everything-locally) once, if you haven't.
5. Start the app:
```
python -m album_similarity.ui --config configs/ui.yaml
```
6. In the Search tab, choose **Apple Music**, paste an album link (or type artist and album) and press **Find**, then **Embed previews**. The first time downloads the MERT model (about 400 MB).

Apple's 30-second previews are embedded with the same settings as the library (`configs/library_embedding_profile.json`). They are deleted when you stop the app with Ctrl+C; the embeddings stay cached in `outputs/query_cache/`. Details: `docs/query_pipeline_and_ui.md`, section Apple Music.



## Directory structure
The Python package lives directly in the project root:

```text
Album_Similarity_Retrieval/
├── .streamlit/
│   └── config.toml              # UI config
│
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
│
├── configs/                     # one .yaml per module, plus ui_hosted.yaml,
│                                #   apple_genres.yaml, library_embedding_profile.json
│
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
│
├── docs/
│   ├── data_preparation.md
│   ├── query_pipeline_and_ui.md
│   ├── representation_and_evaluation.md
│   └── retrieval_development.md
│
├── hosted/
│   ├── streamlit_app.py         # hosted entry point (Streamlit Community Cloud)
│   └── requirements.txt
│
├── outputs/
│   ├── tracks.csv               # track list the embeddings were extracted from
│   ├── experiments/             # results, summary tables and figures/
│   └── retrieval/
│
├── tests/
├── test_embedding.npy
├── LICENSE
├── pyproject.toml
├── uv.lock
└── README.md
```

The root `data/` directory stores dataset files.
