"""Rebuild the generated search files the hosted app needs, on its first start.

The repository holds the raw MERT matrix (data/embeddings/track_embeddings.npy), the track
list it is aligned to (outputs/tracks.csv) and the prepared metadata (data/prepared/). The
normalized embeddings and album representations are derived from those deterministically,
so instead of committing them the hosted app runs the same two steps as a local setup:

    python -m album_similarity.adapt_embeddings
    python -m album_similarity.representation --config configs/representation.yaml
"""
from pathlib import Path

from album_similarity.utils import load_config


def prepare_hosted_data(project_root, representation_config="configs/representation.yaml"):
    """Create data/embeddings/default and data/representations/default when missing.

    Returns:
        List of the steps that ran ([] when everything was already there).
    """
    root = Path(project_root)
    config, _ = load_config(root / representation_config, "representation")
    paths = config["paths"]
    built = []
    if not (root / paths["embeddings_dir"] / "track_embeddings.npy").is_file():
        from album_similarity import adapt_embeddings
        adapt_embeddings.main(["--project-root", str(root), "--out-dir", paths["embeddings_dir"]])
        built.append("embeddings")
    if not (root / paths["output_dir"] / "manifest.json").is_file():
        from album_similarity import representation
        representation.run_pipeline(config, root)
        built.append("representations")
    return built
