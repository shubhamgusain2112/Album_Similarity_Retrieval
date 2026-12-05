"""Entry point for the hosted version on Streamlit Community Cloud: FMA search only.

Set this file as the app's main file when deploying. requirements.txt next to it is used
instead of the repository's uv.lock, so the hosted app installs no PyTorch or MERT.
Run the full app locally with: python -m album_similarity.ui --config configs/ui.yaml
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from album_similarity.ui import build_app  # noqa: E402
from album_similarity.utils import load_config  # noqa: E402

config, root = load_config(ROOT / "configs" / "ui_hosted.yaml", "ui")
build_app(config, root)
