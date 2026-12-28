"""Resolve the exact Chronos-2 base used by all three adapters."""
import hashlib
import os
from pathlib import Path

MODEL_ID = "amazon/chronos-2"
REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
DIGESTS = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_base(download=False):
    local = os.getenv("CHRONOS2_BASE_DIR")
    if local:
        folder = Path(local).resolve()
    else:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(MODEL_ID, revision=REVISION,
                                        allow_patterns=list(DIGESTS), local_files_only=not download))
    for file, expected in DIGESTS.items():
        if sha256(folder / file) != expected:
            raise ValueError(f"Incorrect Chronos-2 base file: {file}")
    return folder


def load_adapter(directory, device):
    from chronos import Chronos2Pipeline
    from peft import PeftModel

    base = Chronos2Pipeline.from_pretrained(str(resolve_base()), device_map=device, local_files_only=True)
    tuned = PeftModel.from_pretrained(base.model, str(directory), local_files_only=True)
    return Chronos2Pipeline(model=tuned.merge_and_unload().eval())


if __name__ == "__main__":
    print(resolve_base(download=True))
