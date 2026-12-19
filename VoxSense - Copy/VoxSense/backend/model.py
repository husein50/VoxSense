from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download


class CNN_BiLSTM(nn.Module):
    """Architecture copied from the supplied SER notebook."""

    def __init__(
        self,
        in_channels: int = 3,
        n_mels: int = 64,
        num_classes: int = 8,
        channels: tuple[int, int, int] = (32, 64, 96),
        hidden_size: int = 96,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        def conv_block(input_channels: int, output_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Dropout2d(0.1),
            )

        self.cnn = nn.Sequential(
            conv_block(in_channels, channels[0]),
            conv_block(channels[0], channels[1]),
            conv_block(channels[1], channels[2]),
        )
        lstm_input_size = channels[2] * (n_mels // 8)
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 4, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        batch, channels, freq, time = x.shape
        x = x.permute(0, 3, 1, 2).reshape(batch, time, channels * freq)
        sequence, _ = self.lstm(x)
        x = torch.cat((sequence.mean(dim=1), sequence.max(dim=1).values), dim=1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    # Checkpoints exported by the notebook are plain state_dict files.
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # compatibility with older PyTorch releases
        return torch.load(path, map_location=device)


def load_model_bundle(
    repo_id: str,
    cache_dir: str,
    token: str | None = None,
    revision: str = "main",
) -> tuple[list[CNN_BiLSTM], dict[str, Any], torch.device]:
    """Download the artifact bundle once, then load the selected ensemble."""
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token or None,
            allow_patterns=["model_config.json", "selected_cnn_bilstm_*.pth"],
        )
    )
    config_path = snapshot / "model_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"{repo_id} does not contain model_config.json at revision {revision}."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    required = [
        "architecture", "model_files", "num_classes", "class_names",
        "in_channels", "cnn_channels", "hidden_size", "dropout",
        "sample_rate", "duration_seconds", "samples_per_file", "trim_db",
        "n_mels", "n_fft", "hop_length", "feature_channel_order",
        "feature_mean", "feature_std",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Artifact config is missing required keys: {missing}")
    if config["architecture"] != "CNN_BiLSTM":
        raise ValueError(f"Unsupported architecture: {config['architecture']}")
    if len(config["class_names"]) != int(config["num_classes"]):
        raise ValueError("class_names length does not match num_classes.")
    if len(config["feature_mean"]) != int(config["in_channels"]):
        raise ValueError("feature_mean channel count does not match in_channels.")
    if len(config["feature_std"]) != int(config["in_channels"]):
        raise ValueError("feature_std channel count does not match in_channels.")
    if len(config["model_files"]) < 1:
        raise ValueError("The artifact config selects no model checkpoints.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: list[CNN_BiLSTM] = []
    for filename in config["model_files"]:
        checkpoint_path = snapshot / filename
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Selected checkpoint is missing: {filename}")
        model = CNN_BiLSTM(
            in_channels=int(config["in_channels"]),
            n_mels=int(config["n_mels"]),
            num_classes=int(config["num_classes"]),
            channels=tuple(int(v) for v in config["cnn_channels"]),
            hidden_size=int(config["hidden_size"]),
            dropout=float(config["dropout"]),
        ).to(device)
        model.load_state_dict(_load_checkpoint(checkpoint_path, device), strict=True)
        model.eval()
        models.append(model)

    return models, config, device
