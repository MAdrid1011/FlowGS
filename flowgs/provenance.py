"""Content fingerprint for both Git checkouts and anonymous source archives."""
from hashlib import sha256
from pathlib import Path

import torch


def runtime_metadata():
    import gsplat

    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for pattern in ("flowgs/*.py", "csrc/*.cu", "csrc/*.py", "benchmarks/run_*.py"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return {
        "schema": "flowgs-distributed-v2", "runtime_sha256": digest.hexdigest(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gsplat": gsplat.__version__,
        "device": torch.cuda.get_device_name(), "backend": torch.distributed.get_backend(),
    }


def resume_sweep(path, rank):
    """Only append to measurements from matching source and schema, even after an archive export."""
    import json

    metadata = runtime_metadata()
    previous = {}
    if rank == 0 and path.exists():
        previous = json.loads(path.read_text())
        if previous.get("runtime_sha256") != metadata["runtime_sha256"] or previous.get("schema") != metadata["schema"]:
            raise ValueError(f"{path} contains a different runtime. Choose a fresh results directory.")
    return {**previous, **metadata}
