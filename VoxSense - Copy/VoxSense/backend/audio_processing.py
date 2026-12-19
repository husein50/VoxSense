from __future__ import annotations

import numpy as np
import librosa
import torch


def prepare_features(audio_path: str, config: dict) -> torch.Tensor:
    """Reproduce the notebook's load -> trim -> fix length -> features -> normalize path."""
    sample_rate = int(config["sample_rate"])
    duration = float(config["duration_seconds"])
    samples_per_file = int(config["samples_per_file"])
    trim_db = float(config["trim_db"])
    n_mels = int(config["n_mels"])
    n_fft = int(config["n_fft"])
    hop_length = int(config["hop_length"])

    signal, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    if signal is None or len(signal) == 0:
        raise ValueError("The uploaded audio contains no decodable samples.")

    trimmed, _ = librosa.effects.trim(signal, top_db=trim_db)
    signal = trimmed if len(trimmed) > 0 else signal

    if len(signal) < samples_per_file:
        signal = np.pad(signal, (0, samples_per_file - len(signal)))
    else:
        signal = signal[:samples_per_file]
    signal = np.asarray(signal, dtype=np.float32)
    if not np.isfinite(signal).all():
        raise ValueError("Audio contains non-finite values.")

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=float(config.get("mel_power", 2.0)),
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    delta = librosa.feature.delta(log_mel, order=1)
    absolute_level = np.maximum(
        librosa.power_to_db(
            mel,
            ref=float(config.get("absolute_level_reference", 1.0)),
            top_db=None,
        ),
        float(config.get("absolute_level_floor_db", -80.0)),
    )
    features = np.stack([log_mel, delta, absolute_level]).astype(np.float32)

    expected_order = [
        "log_mel_relative", "delta_order_1", "log_mel_absolute"
    ]
    if config["feature_channel_order"] != expected_order:
        raise ValueError(
            "Artifact feature_channel_order differs from the notebook's supported order."
        )

    mean = np.asarray(config["feature_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(config["feature_std"], dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    normalized = ((features[None, ...] - mean) / std).astype(np.float32)

    if normalized.shape[1:] != (int(config["in_channels"]), n_mels, 302):
        raise ValueError(
            f"Unexpected feature shape {normalized.shape[1:]}; "
            "expected (3, 64, 302) for the supplied notebook."
        )
    if not np.isfinite(normalized).all():
        raise ValueError("Feature normalization produced non-finite values.")

    return torch.from_numpy(normalized)
