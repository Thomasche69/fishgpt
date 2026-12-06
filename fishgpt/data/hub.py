"""Where the prepared data lives: a private Hugging Face dataset, or a local folder in tests.

The Hugging Face token is read from the HF_TOKEN environment variable. It never appears in an
error message: every failure is re-raised as a HubError whose text has the token blanked out and
whose original exception is dropped (so a traceback can't show it either).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Protocol


class HubError(RuntimeError):
    pass


class Store(Protocol):
    def exists(self, path: str) -> bool: ...
    def size(self, path: str) -> int | None: ...
    def upload(self, local: Path, path: str) -> None: ...
    def download(self, path: str, dest: Path) -> Path: ...  # returns dest / path
    def delete_folder(self, prefix: str) -> None: ...  # gone from history too


class LocalStore:
    """A folder that behaves like the dataset repo."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def exists(self, path: str) -> bool:
        return (self.root / path).is_file()

    def size(self, path: str) -> int | None:
        target = self.root / path
        return target.stat().st_size if target.is_file() else None

    def upload(self, local: Path, path: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)

    def download(self, path: str, dest: Path) -> Path:
        target = Path(dest) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / path, target)
        return target

    def delete_folder(self, prefix: str) -> None:
        shutil.rmtree(self.root / prefix, ignore_errors=True)


def append_run_log(store: Store, work: Path, path: str, entry: dict) -> None:
    """Add one entry to a run log in the store (timings and dates, kept out of the manifests)."""
    import json

    entries = json.loads(store.download(path, work).read_text()) if store.exists(path) else []
    entries.append(entry)
    local = Path(work) / path
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(entries, indent=2) + "\n")
    store.upload(local, path)


def redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


class HubStore:
    """A private Hugging Face dataset repo."""

    def __init__(self, repo_id: str, token: str | None = None, api=None):
        token = token if token is not None else os.environ.get("HF_TOKEN")
        if not token:
            raise HubError("HF_TOKEN is not set: add it in Colab's Secrets panel and run the setup cell")
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.repo_id, self.token, self.api = repo_id, token, api

    # ---- the Store interface ----------------------------------------------------------

    def exists(self, path: str) -> bool:
        return self._call(self.api.file_exists, self.repo_id, path, repo_type="dataset")

    def size(self, path: str) -> int | None:
        found = self._call(self.api.get_paths_info, self.repo_id, [path], repo_type="dataset")
        return getattr(found[0], "size", None) if found else None

    def upload(self, local: Path, path: str) -> None:
        self._call(
            self.api.upload_file,
            path_or_fileobj=str(local),
            path_in_repo=path,
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message=f"Add {path}",
        )

    def download(self, path: str, dest: Path) -> Path:
        local = self._call(self.api.hf_hub_download, self.repo_id, path, repo_type="dataset", local_dir=str(dest))
        return Path(local)

    def delete_folder(self, prefix: str) -> None:
        """Delete the folder, then its large files from the repo's history, so the storage is freed."""
        try:
            self._call(self.api.delete_folder, prefix, self.repo_id, repo_type="dataset", commit_message=f"Delete {prefix}/")
        except HubError as e:
            if "not found" not in str(e):  # already deleted by an earlier run: still purge the history
                raise
        lfs = self._call(lambda: list(self.api.list_lfs_files(self.repo_id, repo_type="dataset")))
        old = [f for f in lfs if f.filename.startswith(prefix + "/")]
        if old:
            self._call(self.api.permanently_delete_lfs_files, self.repo_id, old, repo_type="dataset")

    # ---- errors -------------------------------------------------------------------------

    def _call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HubError:
            raise
        except Exception as e:  # noqa: BLE001 - every failure gets the same treatment
            raise HubError(f"{self._explain(e)}: {redact(str(e), self.token)}") from None

    def _explain(self, e: Exception) -> str:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            return "Hugging Face doesn't accept HF_TOKEN (deleted, expired or mistyped)"
        if status == 403:
            return (f"HF_TOKEN can't write to {self.repo_id}: give the fine-grained token read and write "
                    "access to that repo")
        if status == 404:
            return f"{self.repo_id} not found, or not visible to this token"
        return "Hugging Face request failed"
