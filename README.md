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
│   ├── representation.py        # album vectors (mean / medoid), sampling, diversity
│   ├── retrieval.py             # similarity search
│   ├── baseline.py              # temporary audio-only search
│   ├── evaluation.py            # experiments (RQ1-RQ3), statistics, figures
│   └── ui.py                    # Streamlit app
├── configs/                     # one .yaml per module
├── data/
│   ├── raw/                     # FMA data goes here
│   │   ├── fma_medium/
│   │   └── fma_metadata/
│   ├── prepared/                # created by data.py
│   ├── embeddings/
│   │   ├── track_embeddings.npy # MERT track embeddings
│   │   ├── manifest.json
│   │   └── default/             # created by scripts/adapt_embeddings.py
│   └── representations/
│       └── default/             # created by representation.py
├── docs/
│   ├── data_preparation.md
│   └── representation_and_evaluation.md
├── outputs/
│   ├── tracks.csv               # track list the embeddings were extracted from
│   ├── experiments/             # results, summary tables and figures/
│   └── retrieval/
├── scripts/
│   └── adapt_embeddings.py      # cleans and normalizes the embeddings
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
python scripts/adapt_embeddings.py
```
3. Build the album vectors and diversity scores
```
python -m album_similarity.representation --config configs/representation.yaml
```
4. Run the experiments and make the plots
```
python -m album_similarity.evaluation --config configs/evaluation.yaml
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
