"""Where the prepared data lives: a private Hugging Face dataset, or a local folder in tests.

The Hugging Face token is read from the HF_TOKEN environment variable. It never appears in an
error message: every failure is re-raised as a HubError whose text has the token blanked out and
whose original exception is dropped (so a traceback can't show it either).

A request that fails for a reason that may pass (a dropped connection, a timeout, the Hub busy or
down) is tried again after 10 s, 1 min and 5 min. A refusal (bad token, no access, not found) is not.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Protocol


RETRY_DELAYS = (10, 60, 300)  # seconds to wait before each new try


class HubError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # the HTTP status, when the Hub answered


class Store(Protocol):
    def exists(self, path: str) -> bool: ...
    def size(self, path: str) -> int | None: ...
    def upload(self, local: Path, path: str) -> None: ...
    def upload_many(self, files: list[tuple[Path, str]], message: str = "Add batch") -> None: ...
    def download(self, path: str, dest: Path) -> Path: ...  # returns dest / path
    def delete_folder(self, prefix: str) -> None: ...  # gone from history too
    def check_write(self) -> None: ...  # raises HubError now if uploads would be refused
    def list_files(self, prefix: str) -> list[str]: ...  # every file under prefix/, sorted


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

    def upload_many(self, files: list[tuple[Path, str]], message: str = "Add batch") -> None:
        for local, path in files:
            self.upload(local, path)

    def download(self, path: str, dest: Path) -> Path:
        target = Path(dest) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / path, target)
        return target

    def delete_folder(self, prefix: str) -> None:
        shutil.rmtree(self.root / prefix, ignore_errors=True)

    def check_write(self) -> None:
        pass  # a local folder can always be written

    def list_files(self, prefix: str) -> list[str]:
        folder = self.root / prefix
        return sorted(p.relative_to(self.root).as_posix() for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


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
    """Blank out the secret as given, and as stripped of whitespace (the form HubStore sends)."""
    for form in (secret, (secret or "").strip()):
        if form:
            text = text.replace(form, "***")
    return text


def _status(e: Exception) -> int | None:
    return getattr(getattr(e, "response", None), "status_code", None)


def _may_pass(status: int | None, error_text: str = "") -> bool:
    """Worth another try: anything but a refusal (a 4xx other than timeout, rate limit, or HF's
    transient LFS-pointer race on rapid commits)."""
    if status == 400 and "LFS pointer pointed to a file that does not exist" in error_text:
        return True
    return status is None or status in (408, 429) or status >= 500


class HubStore:
    """A private Hugging Face dataset repo."""

    def __init__(self, repo_id: str, token: str | None = None, api=None, sleep=time.sleep):
        # Stripped: a secret saved with a trailing newline would otherwise end up, whole, in an error.
        token = (token if token is not None else os.environ.get("HF_TOKEN") or "").strip()
        if not token:
            raise HubError("HF_TOKEN is not set: add it in Colab's Secrets panel and run the setup cell")
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.repo_id, self.token, self.api, self.sleep = repo_id, token, api, sleep

    # ---- the Store interface ----------------------------------------------------------

    def exists(self, path: str) -> bool:
        # Not api.file_exists: that answers False for a repo this token can't see, which would turn a
        # bad token or repo name into "not done yet". get_paths_info raises instead.
        return self.size(path) is not None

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

    def upload_many(self, files: list[tuple[Path, str]], message: str = "Add batch") -> None:
        """Upload multiple files in a single Hub commit (avoids HF's 128 commits/hour limit)."""
        if not files:
            return
        if len(files) == 1:
            self.upload(*files[0])
            return
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for local, remote in files]
        self._call(
            self.api.create_commit,
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=message,
        )

    def download(self, path: str, dest: Path) -> Path:
        local = self._call(self.api.hf_hub_download, self.repo_id, path, repo_type="dataset", local_dir=str(dest))
        return Path(local)

    def check_write(self) -> None:
        """Fail now, rather than after an hour's work, if the token can't write to the repo."""
        try:
            self._call(self.api.auth_check, self.repo_id, repo_type="dataset", write=True)
        except HubError as e:
            if e.status in (403, 404):  # the Hub answers a token without write access with either
                raise HubError(f"HF_TOKEN can't write to {self.repo_id}: check the repo name in the setup "
                               "cell, and give the fine-grained token read and write access to that repo",
                               e.status) from None
            raise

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
        for wait in (*RETRY_DELAYS, None):
            try:
                return fn(*args, **kwargs)
            except HubError:
                raise
            except Exception as e:  # noqa: BLE001 - every failure gets the same treatment
                status = _status(e)
                raw = str(e)
                message = f"{self._explain(status)}: {redact(raw, self.token)}"
                if wait is None or not _may_pass(status, raw):
                    raise HubError(message, status) from None
            print(f"  {message}; trying again in {wait} s", flush=True)
            self.sleep(wait)

    def list_files(self, prefix: str) -> list[str]:
        files = self._call(self.api.list_repo_files, self.repo_id, repo_type="dataset")
        return sorted(f for f in files if f.startswith(prefix + "/"))

    def _explain(self, status: int | None) -> str:
        if status == 401:
            return "Hugging Face doesn't accept HF_TOKEN (deleted, expired or mistyped)"
        if status == 403:
            return (f"HF_TOKEN can't write to {self.repo_id}: give the fine-grained token read and write "
                    "access to that repo")
        if status == 404:
            return f"{self.repo_id} not found, or not visible to this token"
        return "Hugging Face request failed"
