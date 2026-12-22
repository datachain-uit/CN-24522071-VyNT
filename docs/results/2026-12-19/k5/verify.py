"""Run from repository root with Python 3.11, on trusted local K5 outputs only."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, "src")
from rlsched.envs import load_yaml, normalize_env_cfg
from rlsched.schedulers.decima import make_decima


def check_run(root, tb):
    config = load_yaml("configs/train/decima_smoke.yaml")
    assert config["trainer"]["use_tensorboard"] is False
    config["trainer"]["use_tensorboard"] = tb
    config["env"] = normalize_env_cfg(load_yaml(config.pop("env_config")) | config["env"])
    actual = load_yaml(root / "config.yaml")
    assert Path(actual["trainer"]["artifacts_dir"]).resolve() == root.resolve()
    config["trainer"]["artifacts_dir"] = actual["trainer"]["artifacts_dir"]
    assert actual == config
    meta = json.loads((root / "meta.json").read_text())
    assert meta["trainer_seed"] == meta["train_seed_index"] == 0
    assert meta["pyg_fallback"] is False
    assert meta["git_commit"] == "e5bd294d9abe7660721d20660b8bce26bd037159-dirty"
    print(root.as_posix(), "resolved configuration and metadata OK")
    logs = {p.name: p.read_text(encoding="utf8", errors="replace") for p in (root / "stdout").glob("*.out")}
    assert re.findall(r"Iteration (\d+) complete\.", logs["main.out"]) == ["1", "2"]
    assert "Training complete." in logs["main.out"]
    assert not re.search(r"\b(?:nan|inf|infinity|traceback|exception|aborting)\b", "\n".join(logs.values()), re.I)
    print("Progress 2/2. No exception or nonfinite marker in trainer/worker stdout.")
    previous = None
    for i in (1, 2):
        folder = root / "checkpoints" / str(i)
        path = folder / "model.pt"
        state = json.loads((folder / "state.json").read_text())
        assert state["iteration"] == i - 1 and math.isfinite(state["avg_num_jobs"])
        assert path.stat().st_size > 0
        model = make_decima(config["env"]["num_executors"], str(path), config["agent"])
        weights = model.state_dict()
        assert weights and all(t.device.type == "cpu" and torch.isfinite(t).all() for t in weights.values())
        print(path.as_posix(), path.stat().st_size, "bytes", "sha256", hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"make_decima OK, {len(weights)} finite tensors, state.json iteration {i-1}")
        if previous is not None:
            changed = sum(not torch.equal(t, previous[key]) for key, t in weights.items())
            print(f"{changed} tensors differ between checkpoints")
            assert changed
        previous = weights
    events = list(root.rglob("events.out.tfevents.*"))
    if not tb:
        assert not events
        print("No TensorBoard events as configured.")
        return
    assert len(events) == 1 and events[0].stat().st_size > 0
    print("TensorBoard event files:", len(events), "size:", events[0].stat().st_size, "bytes")
    event = EventAccumulator(str(events[0]), size_guidance={"scalars": 0}).Reload()
    tags = sorted(event.Tags()["scalars"])
    assert {"policy loss", "entropy", "approx kl div"} <= set(tags)
    for tag in tags:
        series = event.Scalars(tag)
        assert [s.step for s in series] == [0, 1] and all(math.isfinite(s.value) for s in series)
        print(tag, [(s.step, s.value) for s in series])
    print(len(tags), "scalar tags with two finite values each.")


if __name__ == "__main__":
    check_run(Path(sys.argv[1]), "--tb" in sys.argv[2:])
    print("PASS")
