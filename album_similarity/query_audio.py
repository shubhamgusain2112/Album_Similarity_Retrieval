"""Callable audio encoder for external queries; no command-line entry point."""
import numpy as np


class MertEncoder:
    """Lazily load MERT once and reproduce an explicitly supplied embedding profile."""

    def __init__(self, profile):
        """Prepare an encoder with the same model and preprocessing as the local library.

        Args:
            profile: Dictionary with model_name, revision, sample_rate, layer, pooling,
                segment_strategy, segment_seconds, dimension and l2_normalize.

        Returns:
            None. Initializes a reusable encoder; model loading waits for encode calls.
        """
        required = {"model_name", "revision", "sample_rate", "layer", "pooling",
                    "segment_strategy", "segment_seconds", "dimension", "l2_normalize"}
        if required - profile.keys() or not profile.get("revision"):
            raise ValueError("MERT needs a complete, revision-pinned library embedding profile")
        if profile["layer"] != "last_hidden_state" or profile["pooling"] != "mean":
            raise ValueError("this encoder supports last_hidden_state with temporal mean pooling")
        if profile["segment_strategy"] not in ("full", "center") or profile["l2_normalize"] is not True:
            raise ValueError("use full/center segments and L2-normalized embeddings")
        if profile.get("decoder") != "librosa" or profile.get("resample_type") != "soxr_hq":
            raise ValueError("this encoder requires a librosa/soxr_hq library profile")
        if profile.get("mono") is not True or profile.get("amplitude_normalization") != "none":
            raise ValueError("this encoder supports mono audio without amplitude normalization")
        if type(profile["sample_rate"]) is not int or profile["sample_rate"] <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if profile["segment_strategy"] == "center":
            seconds = profile["segment_seconds"]
            if not isinstance(seconds, (int, float)) or not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("center segments require positive segment_seconds")
        elif profile["segment_seconds"] is not None:
            raise ValueError("full segments must set segment_seconds to null")
        self.profile = dict(profile)
        self._runtime = None

    def _load(self):
        """Load optional dependencies and a pinned model only when encoding is requested."""
        if self._runtime is not None:
            return self._runtime
        try:
            import torch
            from transformers import AutoModel, Wav2Vec2FeatureExtractor
        except ImportError as exc:
            raise RuntimeError('install audio dependencies: python -m pip install -e ".[audio]"') from exc
        name, revision = self.profile["model_name"], self.profile["revision"]
        processor = Wav2Vec2FeatureExtractor.from_pretrained(name, revision=revision)
        model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True)
        if processor.sampling_rate != self.profile["sample_rate"] or model.config.hidden_size != self.profile["dimension"]:
            raise ValueError("model sample rate or dimension differs from the library profile")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval().to(device)
        self._runtime = torch, model, processor, device
        return self._runtime

    def __call__(self, audio_path):
        """Decode, resample, segment and encode one track.

        Args:
            audio_path: Local audio file readable by librosa.

        Returns:
            Finite float32 [D] embedding. The query pipeline applies L2 normalization.
        """
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError('install audio dependencies: python -m pip install -e ".[audio]"') from exc
        target = self.profile["sample_rate"]
        audio, _ = librosa.load(str(audio_path), sr=target, mono=True, res_type="soxr_hq")
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("audio must contain finite, nonempty samples")
        if self.profile["segment_strategy"] == "center":
            length = max(1, round(self.profile["segment_seconds"] * target))
            start = max(0, (len(audio) - length) // 2)
            audio = audio[start:start + length]
        torch, model, processor, device = self._load()
        inputs = processor(audio, sampling_rate=target, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            vector = model(**inputs).last_hidden_state.mean(dim=1).squeeze(0)
        return vector.cpu().numpy().astype(np.float32)
