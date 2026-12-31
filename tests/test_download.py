"""Tests for the download integrity checks (no network access)."""

import base64
import hashlib

from sarflood.download import RemoteFile, is_complete, md5_b64


def test_md5_matches_cloud_storage_format(tmp_path):
    payload = b"radar chips" * 1000
    path = tmp_path / "file.bin"
    path.write_bytes(payload)
    expected = base64.b64encode(hashlib.md5(payload).digest()).decode()
    assert md5_b64(path) == expected


def test_is_complete_rejects_wrong_size_or_hash(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"abc")
    good = RemoteFile("x", 3, md5_b64(path))
    assert is_complete(path, good)
    assert not is_complete(path, RemoteFile("x", 4, good.md5_b64))
    assert not is_complete(path, RemoteFile("x", 3, "AAAAAAAAAAAAAAAAAAAAAA=="))
    assert not is_complete(tmp_path / "missing.bin", good)
