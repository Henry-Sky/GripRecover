"""Fetch only the pinned, MIT-licensed Wuji right-hand assets into this project."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets/hands/wuji/source.json"
DESTINATION = ROOT / "third_party/wuji-description"


def blob_sha1(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    revision = manifest["revision"]
    base_url = (
        f"https://raw.githubusercontent.com/wuji-technology/wuji-description/{revision}"
    )

    def fetch(item: dict) -> int:
        relative = Path(item["path"])
        destination = DESTINATION / relative
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe asset path: {relative}")
        if destination.exists():
            if blob_sha1(destination.read_bytes()) != item["git_blob_sha1"]:
                raise ValueError(
                    f"Existing asset differs from pinned upstream: {relative}"
                )
            return 0
        with urlopen(f"{base_url}/{relative.as_posix()}", timeout=60) as response:
            content = response.read()
        if blob_sha1(content) != item["git_blob_sha1"]:
            raise ValueError(
                f"Downloaded asset differs from pinned upstream: {relative}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return len(content)

    with ThreadPoolExecutor(max_workers=4) as executor:
        downloaded_bytes = sum(executor.map(fetch, manifest["files"]))
    print(
        json.dumps(
            {
                "revision": revision,
                "verified_files": len(manifest["files"]),
                "downloaded_bytes": downloaded_bytes,
                "destination": str(DESTINATION),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
