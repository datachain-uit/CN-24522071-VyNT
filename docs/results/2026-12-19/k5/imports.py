import importlib, importlib.metadata, platform
from pathlib import Path
from packaging.requirements import Requirement
print(platform.platform(), platform.machine(), platform.python_version())
for file in ("requirements.txt", "requirements-rl.txt"):
    for line in Path(file).read_text(encoding="utf8").splitlines():
        if not line or line.startswith(("#","-")): continue
        req = Requirement(line)
        v = importlib.metadata.version(req.name)
        assert v in req.specifier, (req, v)
        mod = importlib.import_module("yaml" if req.name=="PyYAML" else req.name.replace("-", "_"))
        print(req.name,v,"import OK")
import torch
print("Torch CUDA build:",torch.version.cuda,"available:",torch.cuda.is_available())
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
print("SummaryWriter and EventAccumulator import OK")
