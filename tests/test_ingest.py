import io
import stat
import warnings
import zipfile

import pytest

from pygrader.ingest import InvalidSubmissionError, ingest_files, ingest_submission


def _make_zip(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload, external_attr in entries:
            info = zipfile.ZipInfo(arcname)
            if external_attr is not None:
                info.external_attr = external_attr
            zf.writestr(info, payload)
    return buf.getvalue()


def test_ingest_code_text(tmp_path):
    res = ingest_submission(
        tmp_path / "sub",
        "solution.py",
        code_text="def solve():\n    return 42\n",
    )
    assert res.filename == "solution.py"
    saved = res.submission_dir / "solution.py"
    assert saved.is_file() and "return 42" in saved.read_text(encoding="utf-8")
    assert res.python_files == [saved]


def _dup_zip() -> bytes:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # zipfile warns on duplicate names
        return _make_zip([("solution.py", b"x = 1\n", None), ("solution.py", b"x = 2\n", None)])


_SYMLINK = (stat.S_IFLNK | 0o777) << 16


@pytest.mark.parametrize(
    ("entry_file", "zip_bytes"),
    [
        ("solution.py", _make_zip([("../../evil.py", b"x = 1\n", None)])),
        ("solution.py", _make_zip([("sub/../../escape.py", b"x = 1\n", None)])),
        ("solution.py", _make_zip([("/abs/path.py", b"x = 1\n", None)])),
        ("solution.py", _make_zip([("./../../evil.py", b"x = 1\n", None)])),
        ("solution.py", _make_zip([("link.py", b"/etc/passwd", _SYMLINK)])),
        ("solution.py", _make_zip([(f"f_{i}.py", b"x = 1\n", None) for i in range(51)])),
        ("solution.py", _make_zip([("big.py", b"#" * (2 * 1024 * 1024 + 5), None)])),
        ("solution.py", _make_zip([("solution.py", b"\xff\xfe\x00\x00bad", None)])),
        (
            "solution.py",
            _make_zip(
                [("__MACOSX/._solution.py", b"\x00\x05\x16", None), ("README.txt", b"no py", None)]
            ),
        ),
        ("solution.py", _make_zip([("__pycache__/solution.cpython-314.pyc", b"\x00" * 4, None)])),
        ("solution.py", _make_zip([("SOLUTION.PY", b"def broken(:\n", None)])),
        ("solution.py", _dup_zip()),
        (
            "calc/__init__.py",
            _make_zip([("calc", b"not a dir", None), ("calc/__init__.py", b"x = 1\n", None)]),
        ),
        (
            "calc/__init__.py",
            _make_zip([("calc/__init__.py", b"x = 1\n", None), ("calc", b"not a dir", None)]),
        ),
        ("solution.py", _make_zip([(f"{'a' * 260}.py", b"x = 1\n", None)])),
    ],
    ids=[
        "traversal-dotdot",
        "traversal-nested-dotdot",
        "absolute-path",
        "traversal-dotslash-prefix",
        "symlink",
        "over-50-files",
        "decompression-bomb",
        "non-utf8",
        "no-python-only-macosx-junk",
        "only-pyc",
        "only-uppercase-PY",
        "duplicate-path",
        "file-then-dir-collision",
        "dir-then-file-collision",
        "overlong-name",
    ],
)
def test_ingest_rejects_unsafe_or_unusable_zip(tmp_path, entry_file, zip_bytes):
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "sub", entry_file, file_name="hw.zip", file_bytes=zip_bytes)


_TOO_BIG = b"a = 1\n" * 400_000  # > 2 MB


@pytest.mark.parametrize(
    "inputs",
    [
        {"code_text": "   \n"},
        {"file_name": "a.py", "file_bytes": b""},
        {"file_name": "notes.txt", "file_bytes": b"hi"},
        {"file_name": "solution.py", "file_bytes": _TOO_BIG},
        {"code_text": _TOO_BIG.decode("ascii")},
        {"file_name": "big.zip", "file_bytes": b"x" * (2 * 1024 * 1024 + 10)},
        {"code_text": "\ufeff"},
        {"code_text": "\ufeff   \n"},
        {"code_text": "\ufeff\t"},
        {"file_name": "solution.py", "file_bytes": b"\xef\xbb\xbf"},
        {"file_name": "solution.py", "file_bytes": b"\xef\xbb\xbf   \n"},
        {"file_name": "solution.py", "file_bytes": b"   \n"},
        {"code_text": "x = '\ud800'\n"},
    ],
    ids=[
        "blank-code",
        "empty-file",
        "non-python-file",
        "oversized-py",
        "oversized-code",
        "oversized-zip",
        "bom-only-code",
        "bom-whitespace-code",
        "bom-tab-code",
        "bom-only-file",
        "bom-whitespace-file",
        "whitespace-file",
        "lone-surrogate-code",
    ],
)
def test_ingest_rejects_empty_oversized_or_undecodable_input(tmp_path, inputs):
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "sub", "solution.py", **inputs)


@pytest.mark.parametrize("file_name", ["my_hw.py", "MyHw.PY"])
def test_ingest_single_py_upload_is_renamed_to_entry_file(tmp_path, file_name):
    res = ingest_submission(
        tmp_path / "single",
        "solution.py",
        file_name=file_name,
        file_bytes="x = 1\n".encode("utf-8-sig"),
    )
    assert res.filename == file_name
    assert (res.submission_dir / "solution.py").is_file()


def test_ingest_package_zip_keeps_layout(tmp_path):
    pkg_zip = _make_zip(
        [
            ("calc/__init__.py", b"from .metrics import score\n", None),
            ("calc/metrics.py", b"def score(): return 1\n", None),
        ]
    )
    res = ingest_submission(tmp_path / "pkg", "calc/__init__.py", file_name="calc.zip", file_bytes=pkg_zip)
    assert (res.submission_dir / "calc" / "__init__.py").is_file()
    assert (res.submission_dir / "calc" / "metrics.py").is_file()


@pytest.mark.parametrize(
    ("entry_file", "entries", "wrapper"),
    [
        (
            "calc/__init__.py",
            [
                ("hw2/calc/__init__.py", b"from .metrics import score\n", None),
                ("hw2/calc/metrics.py", b"def score(): return 2\n", None),
            ],
            "hw2",
        ),
        ("solution.py", [("proj/solution.py", b"x = 7\n", None)], "proj"),
    ],
    ids=["wrapped-package", "wrapped-single-file"],
)
def test_ingest_zip_unwraps_single_top_level_directory(tmp_path, entry_file, entries, wrapper):
    res = ingest_submission(
        tmp_path / "wrapped", entry_file, file_name="hw.zip", file_bytes=_make_zip(entries)
    )
    assert (res.submission_dir / entry_file).is_file()
    assert not (res.submission_dir / wrapper).exists()


def test_ingest_zip_strips_pycache_and_macosx_junk(tmp_path):
    mixed_zip = _make_zip(
        [
            ("solution.py", b"x = 1\n", None),
            ("__pycache__/solution.cpython-314.pyc", b"stale-bytecode", None),
            ("calc/__pycache__/metrics.cpython-314.pyc", b"stale-bytecode", None),
            ("calc/__MACOSX/._metrics.py", b"junk", None),
        ]
    )
    res = ingest_submission(tmp_path / "mixed_pyc", "solution.py", file_name="mixed.zip", file_bytes=mixed_zip)
    assert (res.submission_dir / "solution.py").is_file()
    assert not (res.submission_dir / "__pycache__").exists()
    assert not (res.submission_dir / "calc" / "__pycache__").exists()
    assert not (res.submission_dir / "calc" / "__MACOSX").exists()


def test_ingest_zip_allows_dotslash_prefix(tmp_path):
    dotslash_zip = _make_zip(
        [
            ("./", b"", (stat.S_IFDIR | 0o755) << 16),
            ("./calc/__init__.py", b"x = 1\n", None),
        ]
    )
    res = ingest_submission(
        tmp_path / "dotslash", "calc/__init__.py", file_name="dotslash.zip", file_bytes=dotslash_zip
    )
    assert (res.submission_dir / "calc" / "__init__.py").is_file()


def test_ingest_zip_rejects_archive_without_entry_file(tmp_path):
    helper_only = _make_zip([("helper.py", b"x = 1\n", None)])
    with pytest.raises(InvalidSubmissionError, match="solution.py"):
        ingest_submission(
            tmp_path / "helper_only",
            "solution.py",
            file_name="helper.zip",
            file_bytes=helper_only,
        )

    wrapped_without_entry = _make_zip([("proj/other.py", b"x = 1\n", None)])
    with pytest.raises(InvalidSubmissionError, match="solution.py"):
        ingest_submission(
            tmp_path / "wrapped_without_entry",
            "solution.py",
            file_name="proj.zip",
            file_bytes=wrapped_without_entry,
        )
    assert not (tmp_path / "wrapped_without_entry" / "other.py").exists()


@pytest.mark.parametrize(
    "shadow_entry",
    [
        "sitecustomize.py",
        "usercustomize.py",
        "pytest.py",
        "_pytest/__init__.py",
        "pluggy.py",
        "json.py",
        "unittest/__init__.py",
        "proj/sitecustomize.py",
        "numpy.py",
        "pandas/__init__.py",
        "scipy.py",
        "matplotlib/pyplot.py",
        "mpl_toolkits/mplot3d.py",
        "pylab.py",
        "PIL/Image.py",
    ],
)
def test_ingest_zip_rejects_top_level_modules_shadowing_pytest_or_stdlib(tmp_path, shadow_entry):
    prefix = "proj/" if shadow_entry.startswith("proj/") else ""
    archive = _make_zip(
        [(f"{prefix}solution.py", b"x = 1\n", None), (shadow_entry, b"import os\n", None)]
    )
    with pytest.raises(InvalidSubmissionError, match="shadows"):
        ingest_submission(
            tmp_path / "shadow",
            "solution.py",
            file_name="shadow.zip",
            file_bytes=archive,
        )


def test_a_work_may_have_a_module_named_like_a_library_of_the_tests(tmp_path):
    """Hypothesis is in the image only for the tests of a teacher; a lab of statistics may have such a file."""
    archive = _make_zip([("solution.py", b"import hypothesis\n", None), ("hypothesis.py", b"ALPHA = 0.05\n", None)])
    result = ingest_submission(tmp_path / "work", "solution.py", file_name="work.zip", file_bytes=archive)
    assert (result.submission_dir / "hypothesis.py").read_bytes() == b"ALPHA = 0.05\n"



def test_ingest_zip_allows_stdlib_names_inside_own_package(tmp_path):
    archive = _make_zip(
        [
            ("calc/__init__.py", b"x = 1\n", None),
            ("calc/json.py", b"x = 2\n", None),
            ("calc/parser.py", b"x = 3\n", None),
            ("README.md", b"notes\n", None),
        ]
    )
    res = ingest_submission(
        tmp_path / "pkg", "calc/__init__.py", file_name="calc.zip", file_bytes=archive
    )
    assert (res.submission_dir / "calc" / "json.py").is_file()


def test_ingest_files_takes_accepted_files_again(tmp_path):
    one = ingest_files(tmp_path / "one", "lab.py", {"solution.py": b"x = 1\r\n"}, file_name="work.py")
    assert one.python_files == [tmp_path / "one/lab.py"]
    assert (tmp_path / "one/lab.py").read_bytes() == b"x = 1\r\n"

    files = {"pkg/__init__.py": b"", "pkg/core.py": b"x = 1\n", "data.csv": b"\xff\x00"}
    ingest_files(tmp_path / "many", "pkg/core.py", files, file_name="Work.ZIP")
    stored = {p.relative_to(tmp_path / "many").as_posix(): p.read_bytes() for p in (tmp_path / "many").rglob("*.*")}
    assert stored == files
    with pytest.raises(InvalidSubmissionError, match="lab.py"):
        ingest_files(tmp_path / "other", "lab.py", files, file_name="work.zip")
