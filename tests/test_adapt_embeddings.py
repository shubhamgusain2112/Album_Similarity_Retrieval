"""Verify the packaged adapter entry point and its saved artifact contract."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from album_similarity import adapt_embeddings
from album_similarity.utils import load_indexed_vectors, read_table, write_table


class AdaptEmbeddingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / "data/embeddings"
        self.raw.mkdir(parents=True)
        write_table(self.root / "outputs/tracks.csv", "tracks", [
            dict(track_id=f"{i:03d}", album_id="album_a", artist_id="artist_a",
                 audio_path=f"data/raw/{i:03d}.wav", genre_ids=[])
            for i in range(1, 5)])
        np.save(self.raw / "track_embeddings.npy",
                np.array([[3, 4], [0, 0], [np.nan, 0], [0, 2]], dtype=np.float32))
        self.manifest = self.raw / "manifest.json"
        self.manifest.write_text(json.dumps({
            "model_name": "fixture", "failed_track_details": [
                {"track_id": "002", "error": "decode failed"},
                {"track_id": "003", "error": "nonfinite embedding"}]}))

    def test_module_writes_normalized_indexed_outputs_and_keeps_raw_inputs(self):
        original = (self.raw / "track_embeddings.npy").read_bytes()
        with redirect_stdout(StringIO()):
            code = adapt_embeddings.main(["--project-root", str(self.root)])
        self.assertEqual(code, 0)
        output = self.raw / "default"
        ids, matrix = load_indexed_vectors(output / "track_embeddings.npy", output / "track_index.csv", "track_id")
        self.assertEqual(ids, ["001", "004"])
        np.testing.assert_allclose(matrix, [[.6, .8], [0, 1]])
        status = read_table(output / "extraction_status.csv", "extraction_status")
        self.assertEqual([row["status"] for row in status], ["ok", "failed", "failed", "ok"])
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["produced_by"], "album_similarity.adapt_embeddings")
        self.assertEqual(manifest["retained_track_count"], 2)
        self.assertEqual((self.raw / "track_embeddings.npy").read_bytes(), original)

    def test_check_only_creates_no_output_directory(self):
        with redirect_stdout(StringIO()):
            code = adapt_embeddings.main(["--project-root", str(self.root), "--check-only"])
        self.assertEqual(code, 0)
        self.assertFalse((self.raw / "default").exists())

    def test_inconsistent_failure_manifest_is_rejected(self):
        self.manifest.write_text(json.dumps({"failed_track_details": []}))
        with self.assertRaisesRegex(ValueError, "disagree"):
            adapt_embeddings.main(["--project-root", str(self.root), "--check-only"])

    def test_module_cli_works_outside_the_repository(self):
        repository = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repository) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-m", "album_similarity.adapt_embeddings", "--project-root", str(self.root), "--check-only"],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--check-only: nothing written", result.stdout)
        self.assertFalse((self.raw / "default").exists())
