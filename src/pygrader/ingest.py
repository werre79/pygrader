"""Safe submission ingestion with size, path-traversal, zip-bomb, and UTF-8 guards."""

from __future__ import annotations

import io
import os
import stat
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pygrader.utils import (
    RESERVED_MODULES,
    sanitize_display_filename,
    validate_rel_posix_path,
)

_CHUNK_SIZE = 64 * 1024
_READABLE_FILE_MODE = 0o644
_TRAVERSABLE_DIR_MODE = 0o755

_IMPORTABLE_SUFFIXES = (".py", ".so", ".pyd")


class InvalidSubmissionError(Exception):
    """Raised when a submission violates input, encoding, archive, or size rules."""


@dataclass(slots=True)
class IngestedSubmission:
    """Result of validating and materializing a submission into a working directory."""

    submission_dir: Path
    filename: str
    python_files: list[Path]


def _validate_rel_posix_path(raw_path: str) -> PurePosixPath:
    """Validate an archive or entry relative POSIX path and reject traversal attempts."""
    try:
        return validate_rel_posix_path(raw_path)
    except ValueError as exc:
        raise InvalidSubmissionError(str(exc)) from exc


def _is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    """Return True if ZipInfo carries Unix symlink mode bits."""
    unix_mode = info.external_attr >> 16
    return bool(unix_mode and stat.S_ISLNK(unix_mode))


def _ensure_dir_mode(path: Path) -> None:
    """Create directories if needed and ensure world-traversable 0o755 permissions."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, _TRAVERSABLE_DIR_MODE)


def _write_clean_file(root: Path, rel_path: PurePosixPath, data: bytes) -> Path:
    """Write file bytes under root after verifying path containment and setting 0o644."""
    resolved_root = root.resolve()
    dest = root.joinpath(*rel_path.parts)
    if not dest.resolve().is_relative_to(resolved_root):
        raise InvalidSubmissionError(f"Path escapes submission root: {rel_path}")
    curr = root
    _ensure_dir_mode(curr)
    for part in rel_path.parts[:-1]:
        curr = curr / part
        _ensure_dir_mode(curr)
    dest.write_bytes(data)
    os.chmod(dest, _READABLE_FILE_MODE)
    return dest


def _read_zip_entry_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    remaining_budget: int,
) -> bytes:
    """Stream-read one zip member while strictly enforcing remaining unpacked byte budget."""
    chunks: list[bytes] = []
    read_bytes = 0
    try:
        with zf.open(info, "r") as handle:
            while True:
                chunk = handle.read(_CHUNK_SIZE)
                if not chunk:
                    break
                read_bytes += len(chunk)
                if read_bytes > remaining_budget:
                    raise InvalidSubmissionError("Unpacked archive exceeds size limit")
                chunks.append(chunk)
    except InvalidSubmissionError:
        raise
    except (RuntimeError, zipfile.BadZipFile, zlib.error, EOFError, OSError) as exc:
        raise InvalidSubmissionError(f"Failed to read archive member {info.filename!r}: {exc}") from exc
    return b"".join(chunks)


def _maybe_unwrap_top_dir(
    entries: list[tuple[PurePosixPath, bytes]],
    entry_rel: PurePosixPath,
) -> list[tuple[PurePosixPath, bytes]]:
    """Strip a single wrapper folder when it hides entry_file rather than matching it at root."""
    rel_paths = {rel for rel, _ in entries}
    if entry_rel in rel_paths:
        return entries
    if not entries or any(len(rel.parts) < 2 for rel, _ in entries):
        return entries
    top_dirs = {rel.parts[0] for rel, _ in entries}
    if len(top_dirs) != 1:
        return entries
    stripped = [(PurePosixPath(*rel.parts[1:]), data) for rel, data in entries]
    if entry_rel in {rel for rel, _ in stripped}:
        return stripped
    return entries


def _top_level_module_name(rel: PurePosixPath) -> str | None:
    """Return the import name a submission path occupies at the top of ``sys.path``."""
    if len(rel.parts) > 1:
        return rel.parts[0]
    if rel.suffix.lower() in _IMPORTABLE_SUFFIXES:
        return rel.name.split(".", 1)[0]
    return None


def _reject_shadowing_modules(
    entries: list[tuple[PurePosixPath, bytes]], entry_rel: PurePosixPath
) -> None:
    """Reject top-level files/packages that would shadow pytest, startup hooks, or stdlib."""
    task_owned = _top_level_module_name(entry_rel)
    for rel, _ in entries:
        name = _top_level_module_name(rel)
        if name is not None and name != task_owned and name in RESERVED_MODULES:
            raise InvalidSubmissionError(
                f"Archive entry {rel.as_posix()} shadows the module {name!r} "
                "used by the Python runtime or test runner; rename it"
            )


def _ingest_code_text(
    target_dir: Path,
    entry_rel: PurePosixPath,
    code_text: str,
    max_submission_bytes: int,
) -> IngestedSubmission:
    normalized = code_text.lstrip("\ufeff")
    if not normalized.strip():
        raise InvalidSubmissionError("Submitted code text is empty")
    try:
        raw = normalized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidSubmissionError("Submitted code text must be valid UTF-8") from exc
    if len(raw) > max_submission_bytes:
        raise InvalidSubmissionError(
            f"Submitted code exceeds maximum size of {max_submission_bytes} bytes"
        )
    dest = _write_clean_file(target_dir, entry_rel, raw)
    return IngestedSubmission(
        submission_dir=target_dir,
        filename=entry_rel.as_posix(),
        python_files=[dest],
    )


def _ingest_single_py(
    target_dir: Path,
    entry_rel: PurePosixPath,
    safe_name: str,
    file_bytes: bytes,
) -> IngestedSubmission:
    try:
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidSubmissionError("Uploaded .py file must be valid UTF-8") from exc
    if not decoded.strip():
        raise InvalidSubmissionError("Uploaded .py file is empty")
    dest = _write_clean_file(target_dir, entry_rel, decoded.encode("utf-8"))
    return IngestedSubmission(
        submission_dir=target_dir,
        filename=safe_name,
        python_files=[dest],
    )


def _ingest_zip(
    target_dir: Path,
    entry_rel: PurePosixPath,
    safe_name: str,
    file_bytes: bytes,
    max_files: int,
    max_unpacked_bytes: int,
) -> IngestedSubmission:
    try:
        zf = zipfile.ZipFile(io.BytesIO(file_bytes), "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise InvalidSubmissionError(f"Invalid .zip archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > max_files * 4:
            raise InvalidSubmissionError("Archive contains too many entries")

        file_infos: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        seen_files: set[PurePosixPath] = set()
        seen_dirs: set[PurePosixPath] = set()
        for info in infos:
            if _is_symlink_zipinfo(info):
                raise InvalidSubmissionError(f"Symlinks are forbidden in archive: {info.filename!r}")
            raw_member = info.filename
            while raw_member.startswith("./"):
                raw_member = raw_member[2:]
            if raw_member in ("", ".") and info.is_dir():
                continue
            rel = _validate_rel_posix_path(raw_member)
            if (
                "__MACOSX" in rel.parts
                or "__pycache__" in rel.parts
                or rel.suffix.lower() in {".pyc", ".pyo"}
            ):
                continue
            if info.is_dir():
                if rel in seen_files:
                    raise InvalidSubmissionError(
                        f"Path collision between file and directory in archive: {rel}"
                    )
                seen_dirs.add(rel)
                continue
            if rel in seen_files or rel in seen_dirs:
                raise InvalidSubmissionError(f"Duplicate or colliding path in archive: {rel}")
            for parent in rel.parents:
                if parent != PurePosixPath("."):
                    if parent in seen_files:
                        raise InvalidSubmissionError(
                            f"Path collision between file and directory in archive: {parent}"
                        )
                    seen_dirs.add(parent)
            seen_files.add(rel)
            file_infos.append((info, rel))

        if len(file_infos) > max_files:
            raise InvalidSubmissionError(
                f"Archive contains {len(file_infos)} files, maximum allowed is {max_files}"
            )

        remaining = max_unpacked_bytes
        staged: list[tuple[PurePosixPath, bytes]] = []
        for info, rel in file_infos:
            payload = _read_zip_entry_bounded(zf, info, remaining)
            remaining -= len(payload)
            if rel.suffix == ".py":
                try:
                    payload = payload.decode("utf-8-sig").encode("utf-8")
                except UnicodeDecodeError as exc:
                    raise InvalidSubmissionError(
                        f"Python file in archive must be valid UTF-8: {rel}"
                    ) from exc
            staged.append((rel, payload))

        if not any(rel.suffix == ".py" for rel, _ in staged):
            raise InvalidSubmissionError("Archive must contain at least one Python (.py) file")

    final_entries = _maybe_unwrap_top_dir(staged, entry_rel)
    if entry_rel not in {rel for rel, _ in final_entries}:
        raise InvalidSubmissionError(
            f"Archive must contain the task entry file {entry_rel.as_posix()}"
        )
    _reject_shadowing_modules(final_entries, entry_rel)
    python_files: list[Path] = []
    for rel, payload in final_entries:
        try:
            written = _write_clean_file(target_dir, rel, payload)
        except OSError as exc:
            raise InvalidSubmissionError(f"Invalid archive entry path {rel}: {exc}") from exc
        if rel.suffix == ".py":
            python_files.append(written)
    python_files.sort()
    return IngestedSubmission(
        submission_dir=target_dir,
        filename=safe_name,
        python_files=python_files,
    )


def ingest_submission(
    target_dir: Path,
    entry_file: str,
    *,
    code_text: str | None = None,
    file_name: str | None = None,
    file_bytes: bytes | None = None,
    max_files: int = 50,
    max_submission_bytes: int = 2 * 1024 * 1024,
    max_unpacked_bytes: int = 2 * 1024 * 1024,
) -> IngestedSubmission:
    """Validate and store a pasted, single-file, or zip submission into target_dir."""
    if (code_text is None) == (file_bytes is None):
        raise InvalidSubmissionError("Provide exactly one of code_text or file_bytes")

    entry_rel = _validate_rel_posix_path(entry_file)

    if code_text is not None:
        return _ingest_code_text(target_dir, entry_rel, code_text, max_submission_bytes)

    assert file_bytes is not None
    if not file_bytes:
        raise InvalidSubmissionError("Uploaded file is empty")
    if len(file_bytes) > max_submission_bytes:
        raise InvalidSubmissionError(
            f"Uploaded submission exceeds maximum size of {max_submission_bytes} bytes"
        )
    if not file_name or "\x00" in file_name:
        raise InvalidSubmissionError("Uploaded file must include a valid filename")

    safe_name = sanitize_display_filename(file_name, "")
    if not safe_name:
        raise InvalidSubmissionError("Uploaded file must include a valid filename")
    suffix = PurePosixPath(safe_name).suffix.lower()
    if suffix == ".py":
        return _ingest_single_py(target_dir, entry_rel, safe_name, file_bytes)
    if suffix == ".zip":
        return _ingest_zip(
            target_dir,
            entry_rel,
            safe_name,
            file_bytes,
            max_files=max_files,
            max_unpacked_bytes=max_unpacked_bytes,
        )
    raise InvalidSubmissionError(f"Unsupported file extension {suffix!r}; expected .py or .zip")


def ingest_files(
    target_dir: Path, entry_file: str, files: Mapping[str, bytes], *, file_name: str
) -> IngestedSubmission:
    """Stage files that were accepted before the way they came: ``file_name`` alone or an archive."""
    if not file_name.lower().endswith(".zip"):
        (data,) = files.values()
        return ingest_submission(target_dir, entry_file, file_name=file_name, file_bytes=data)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return ingest_submission(
        target_dir,
        entry_file,
        file_name=file_name,
        file_bytes=archive.getvalue(),
        # The contents were within the limits; this archive is not packed as well as the first one.
        max_submission_bytes=4 * 1024 * 1024,
    )
