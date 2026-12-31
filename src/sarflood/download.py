"""Download files from a public Google Cloud Storage bucket over HTTPS, checking every file.

No Google account or gsutil is needed: the bucket allows anonymous listing and reading.
Each file is checked against the size and MD5 hash that the bucket reports, so a broken
or partial download is caught and retried instead of silently used.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

LIST_URL = "https://storage.googleapis.com/storage/v1/b/{bucket}/o"
FILE_URL = "https://storage.googleapis.com/{bucket}/{name}"
TIMEOUT_S = 60


@dataclass(frozen=True)
class RemoteFile:
    name: str  # object path inside the bucket
    size: int  # bytes
    md5_b64: str  # base64 MD5, as the bucket reports it


def list_objects(bucket: str, prefix: str) -> list[RemoteFile]:
    """All objects under a prefix, following page tokens."""
    files: list[RemoteFile] = []
    token = None
    while True:
        query = {"prefix": prefix, "fields": "items(name,size,md5Hash),nextPageToken"}
        if token:
            query["pageToken"] = token
        url = LIST_URL.format(bucket=bucket) + "?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
            page = json.load(response)
        for item in page.get("items", []):
            if item["name"].endswith("/"):
                continue  # folder placeholder objects
            files.append(RemoteFile(item["name"], int(item["size"]), item["md5Hash"]))
        token = page.get("nextPageToken")
        if not token:
            return files


def md5_b64(path: Path, chunk: int = 1 << 20) -> str:
    """Base64-encoded MD5 of a file, the format Google Cloud Storage uses."""
    digest = hashlib.md5()  # integrity check only, not security
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode("ascii")


def is_complete(path: Path, remote: RemoteFile) -> bool:
    """True if the local file exists with the right size and hash."""
    return path.is_file() and path.stat().st_size == remote.size and md5_b64(path) == remote.md5_b64


def fetch(bucket: str, remote: RemoteFile, root: Path, retries: int = 3) -> Path:
    """Download one object to root/<object path>, unless a verified copy is already there."""
    dest = Path(root) / remote.name
    if is_complete(dest, remote):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = FILE_URL.format(bucket=bucket, name=urllib.parse.quote(remote.name))
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, open(tmp, "wb") as fh:
                while block := response.read(1 << 20):
                    fh.write(block)
            if is_complete(tmp, remote):
                tmp.replace(dest)
                return dest
            raise OSError(f"size or MD5 mismatch for {remote.name}")
        except OSError:
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")
