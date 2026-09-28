"""Fingerprinting, immutable input checks and process locks."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import torch
from pilot.run import save_json
from diagnostic.run import sha, csv_write, npz_write, pt_write, checked_complete, mark_complete

ROOT=Path(__file__).resolve().parents[1]


def sources():
    paths=[p for folder in ("pilot","robustness","diagnostic","prediction") for p in (ROOT/folder).glob("*.py")]
    paths += list((ROOT/"prediction").glob("*.json"))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def assert_sources(manifest):
    if sources()!=manifest["source"]:
        raise RuntimeError("Experiment source changed; use the recorded source snapshot or collect a new run")


def environment():
    return {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
            "torch":torch.__version__,"cuda":torch.version.cuda}


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is using {root}") from None
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)


def identity(c,data,stage,frozen=None):
    return {"config":c,"source":sources(),"data":data,"stage":stage,
            "environment":environment(),"frozen_evaluation":frozen}


def output_path(c,ident,stage):
    fingerprint=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:12]
    parent=Path(c["output_dir"]+("-evaluation" if stage=="evaluation" else ""))
    return parent/fingerprint


def initialize(root,ident):
    path=root/"manifest.json"
    if path.exists():
        if json.loads(path.read_text())!=ident: raise RuntimeError("Run identity mismatch")
    else:
        save_json(path,ident)
        for name in ident["source"]:
            dest=root/"source"/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
