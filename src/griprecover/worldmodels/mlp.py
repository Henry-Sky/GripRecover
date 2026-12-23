"""Small one-step state-delta MLP for the phase-one diagnostic comparison."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(
        nn.Linear(73, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 53),
    )


class FrozenWorldModel:
    feature_size = 13

    def __init__(self, directory):
        from griprecover.policies.ppo import file_digest

        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        for name, digest in self.manifest["files"].items():
            if file_digest(directory / name) != digest:
                raise ValueError("World-model artifact mismatch")
        self.fingerprint = self.manifest["files"]
        self.normalization = dict(np.load(directory / "normalization.npz"))
        self.model = network()
        self.model.load_state_dict(
            torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def features(self, state, action):
        n = self.normalization
        x = np.concatenate((state, action))
        x = np.clip((x - n["x_mean"]) / n["x_std"], -10, 10).astype(np.float32)
        with torch.no_grad():
            standardized_delta = self.model(torch.from_numpy(x)).numpy()
        # Object pose/velocity delta features, in training-target standard units.
        return np.clip(standardized_delta[40:53], -10, 10).astype(np.float32)


def train_world_model(dataset, directory, *, epochs=30, seed=17):
    from griprecover.policies.ppo import file_digest, rl_metadata

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = np.load(dataset)
    train = data["is_train"]
    assert train.any() and (~train).any()
    assert not set(data["episode_id"][train]) & set(data["episode_id"][~train])
    x = np.concatenate((data["state"], data["action"]), axis=1)
    y = data["next_state"] - data["state"]
    norms = {
        "x_mean": x[train].mean(0),
        "x_std": np.maximum(x[train].std(0), 1e-3),
        "y_mean": y[train].mean(0),
        "y_std": np.maximum(y[train].std(0), 1e-3),
    }
    xt = torch.as_tensor(
        np.clip((x - norms["x_mean"]) / norms["x_std"], -10, 10), dtype=torch.float32
    )
    yt = torch.as_tensor((y - norms["y_mean"]) / norms["y_std"], dtype=torch.float32)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ids = np.flatnonzero(train)
    start = time.perf_counter()
    history = []
    for _ in range(epochs):
        model.train()
        losses = []
        for batch in np.array_split(
            rng.permutation(ids), max(1, int(np.ceil(len(ids) / 256)))
        ):
            loss = torch.mean((model(xt[batch]) - yt[batch]) ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite world-model loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation = float(torch.mean((model(xt[~train]) - yt[~train]) ** 2))
        history.append(
            {
                "epoch": len(history) + 1,
                "train_mse": float(np.mean(losses)),
                "validation_mse": validation,
            }
        )
    with torch.no_grad():
        pred = model(xt[~train]).numpy() * norms["y_std"] + norms["y_mean"]
    torch.save(model.state_dict(), directory / "model.pt")
    np.savez(directory / "normalization.npz", **norms)
    manifest = {
        "schema_version": 1,
        "metadata": rl_metadata(),
        "architecture": [73, 128, 128, 53],
        "target": "next_state - state; componentwise quaternion delta, not a rollout simulator",
        "feature": "13 normalized predicted object-state deltas under current fixed reference action",
        "files": {
            n: file_digest(directory / n) for n in ("model.pt", "normalization.npz")
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = {
        "complete": True,
        "metadata": manifest["metadata"],
        "dataset_sha256": file_digest(Path(dataset)),
        "seed": seed,
        "epochs": epochs,
        "train_transitions": int(train.sum()),
        "validation_transitions": int((~train).sum()),
        "train_episode_ids": np.unique(data["episode_id"][train]).tolist(),
        "validation_episode_ids": np.unique(data["episode_id"][~train]).tolist(),
        "history": history,
        "validation_physical_delta_mse": float(np.mean((pred - y[~train]) ** 2)),
        "zero_delta_physical_mse": float(np.mean(y[~train] ** 2)),
        "wall_time_s": time.perf_counter() - start,
    }
    (directory / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
