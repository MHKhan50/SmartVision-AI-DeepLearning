"""Pin every model file to its current Hugging Face commit and SHA-256 in src/models.lock.json.

Run it once after a model is re-released, then commit the lock file:

    python3 tools/pin_models.py

The dashboard then downloads exactly these files and refuses any file whose SHA-256 differs.
"""
from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import models  # noqa: E402


def head_commit(kind: str, repo: str) -> str:
    api = f"{models.HF}/api/{'spaces' if kind == 'space' else 'models'}/{repo}/revision/main"
    with urllib.request.urlopen(api, timeout=60) as r:
        return json.load(r)["sha"]


def main() -> None:
    pins = {}
    commits: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, parts in models.FILES.items():
            for part, (kind, repo, filename) in parts.items():
                rev = commits.setdefault(repo, head_commit(kind, repo))
                path = models.fetch(models.hf_url(kind, repo, filename, rev), Path(tmp) / rev[:12])
                pins[f"{name}/{part}"] = {"repo": repo, "file": filename, "revision": rev, "sha256": models.sha256(path)}
                print(f"{name}/{part}: {repo}@{rev[:12]} {pins[f'{name}/{part}']['sha256'][:16]}...")
        # the detector is named inside the fracture config.json
        cfg = json.loads(models.fetch(models.hf_url(*models.FILES["fracture"]["config"][:2], "config.json", commits[models.FILES["fracture"]["config"][1]]), Path(tmp) / "cfg").read_text())
        kind, repo, filename = models.detector_spec(cfg)
        rev = commits[repo]
        path = models.fetch(models.hf_url(kind, repo, filename, rev), Path(tmp) / rev[:12])
        pins["fracture/detector"] = {"repo": repo, "file": filename, "revision": rev, "sha256": models.sha256(path)}
        print(f"fracture/detector: {repo}@{rev[:12]} {pins['fracture/detector']['sha256'][:16]}...")
    models.LOCK.write_text(json.dumps(pins, indent=2) + "\n")
    print(f"wrote {models.LOCK}")


if __name__ == "__main__":
    main()
