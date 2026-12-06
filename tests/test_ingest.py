import io
import stat
import zipfile

import pytest

from pygrader.ingest import InvalidSubmissionError, ingest_submission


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


def test_ingest_single_py_renames_and_package_safe_zip_unwrap(tmp_path):
    res_single = ingest_submission(
        tmp_path / "single",
        "solution.py",
        file_name="my_hw.py",
        file_bytes="x = 1\n".encode("utf-8-sig"),
    )
    assert res_single.filename == "my_hw.py"
    assert (res_single.submission_dir / "solution.py").is_file()

    pkg_zip = _make_zip(
        [
            ("calc/__init__.py", b"from .metrics import score\n", None),
            ("calc/metrics.py", b"def score(): return 1\n", None),
        ]
    )
    res_pkg = ingest_submission(
        tmp_path / "pkg",
        "calc/__init__.py",
        file_name="calc.zip",
        file_bytes=pkg_zip,
    )
    assert (res_pkg.submission_dir / "calc" / "__init__.py").is_file()
    assert (res_pkg.submission_dir / "calc" / "metrics.py").is_file()

    wrapped_pkg_zip = _make_zip(
        [
            ("hw2/calc/__init__.py", b"from .metrics import score\n", None),
            ("hw2/calc/metrics.py", b"def score(): return 2\n", None),
        ]
    )
    res_wrapped_pkg = ingest_submission(
        tmp_path / "wrapped_pkg",
        "calc/__init__.py",
        file_name="hw2.zip",
        file_bytes=wrapped_pkg_zip,
    )
    assert (res_wrapped_pkg.submission_dir / "calc" / "__init__.py").is_file()
    assert not (res_wrapped_pkg.submission_dir / "hw2").exists()

    wrapped_single_zip = _make_zip([("proj/solution.py", b"x = 7\n", None)])
    res_wrapped_single = ingest_submission(
        tmp_path / "wrapped_single",
        "solution.py",
        file_name="proj.zip",
        file_bytes=wrapped_single_zip,
    )
    assert (res_wrapped_single.submission_dir / "solution.py").is_file()
    assert not (res_wrapped_single.submission_dir / "proj").exists()


def test_ingest_rejects_empty_inputs(tmp_path):
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "e1", "solution.py", code_text="   \n")
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "e2", "solution.py", file_name="a.py", file_bytes=b"")
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "e3", "solution.py", file_name="notes.txt", file_bytes=b"hi")


def test_ingest_rejects_oversized_single_py_and_code_text(tmp_path):
    too_big = b"a = 1\n" * 400_000  # > 2 MB
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "big_py",
            "solution.py",
            file_name="solution.py",
            file_bytes=too_big,
        )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "big_text",
            "solution.py",
            code_text=too_big.decode("ascii"),
        )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "big_zip",
            "solution.py",
            file_name="big.zip",
            file_bytes=b"x" * (2 * 1024 * 1024 + 10),
        )


def test_ingest_rejects_traversal_non_utf8_and_non_python_zip(tmp_path):
    for bad_name in ("../../evil.py", "sub/../../escape.py", "/abs/path.py"):
        bad_zip = _make_zip([(bad_name, b"x = 1\n", None)])
        with pytest.raises(InvalidSubmissionError):
            ingest_submission(
                tmp_path / f"trav_{hash(bad_name)}",
                "solution.py",
                file_name="bad.zip",
                file_bytes=bad_zip,
            )

    sym_zip = _make_zip([("link.py", b"/etc/passwd", (stat.S_IFLNK | 0o777) << 16)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "sym",
            "solution.py",
            file_name="sym.zip",
            file_bytes=sym_zip,
        )

    many_zip = _make_zip([(f"f_{i}.py", b"x = 1\n", None) for i in range(51)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "many",
            "solution.py",
            file_name="many.zip",
            file_bytes=many_zip,
        )

    bomb_zip = _make_zip([("big.py", b"#" * (2 * 1024 * 1024 + 5), None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "bomb",
            "solution.py",
            file_name="bomb.zip",
            file_bytes=bomb_zip,
        )

    non_utf8_zip = _make_zip([("solution.py", b"\xff\xfe\x00\x00bad", None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "nonutf8",
            "solution.py",
            file_name="badenc.zip",
            file_bytes=non_utf8_zip,
        )

    no_py_zip = _make_zip(
        [
            ("__MACOSX/._solution.py", b"\x00\x05\x16", None),
            ("README.txt", b"no python here", None),
        ]
    )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "nopy",
            "solution.py",
            file_name="nopy.zip",
            file_bytes=no_py_zip,
        )


def test_ingest_rejects_zip_duplicate_paths_file_dir_collisions_and_overlong_names(tmp_path):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dup_zip = _make_zip(
            [
                ("solution.py", b"x = 1\n", None),
                ("solution.py", b"x = 2\n", None),
            ]
        )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(tmp_path / "dup", "solution.py", file_name="dup.zip", file_bytes=dup_zip)

    collision_a = _make_zip(
        [
            ("calc", b"not a dir", None),
            ("calc/__init__.py", b"x = 1\n", None),
        ]
    )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "coll_a",
            "calc/__init__.py",
            file_name="coll_a.zip",
            file_bytes=collision_a,
        )

    collision_b = _make_zip(
        [
            ("calc/__init__.py", b"x = 1\n", None),
            ("calc", b"not a dir", None),
        ]
    )
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "coll_b",
            "calc/__init__.py",
            file_name="coll_b.zip",
            file_bytes=collision_b,
        )

    overlong_zip = _make_zip([(f"{'a' * 260}.py", b"x = 1\n", None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "longname",
            "solution.py",
            file_name="longname.zip",
            file_bytes=overlong_zip,
        )


def test_ingest_rejects_bom_only_whitespace_and_strips_pycache_pyc(tmp_path):
    for bad_text in ("\ufeff", "\ufeff   \n", "\ufeff\t"):
        with pytest.raises(InvalidSubmissionError):
            ingest_submission(tmp_path / "bom_text", "solution.py", code_text=bad_text)

    for bad_bytes in (b"\xef\xbb\xbf", b"\xef\xbb\xbf   \n", b"   \n"):
        with pytest.raises(InvalidSubmissionError):
            ingest_submission(
                tmp_path / "bom_py",
                "solution.py",
                file_name="solution.py",
                file_bytes=bad_bytes,
            )

    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "surrogate_text",
            "solution.py",
            code_text="x = '\ud800'\n",
        )

    only_pyc_zip = _make_zip([("__pycache__/solution.cpython-314.pyc", b"\x00\x00\x00\x00", None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "only_pyc",
            "solution.py",
            file_name="only_pyc.zip",
            file_bytes=only_pyc_zip,
        )

    mixed_zip = _make_zip(
        [
            ("solution.py", b"x = 1\n", None),
            ("__pycache__/solution.cpython-314.pyc", b"stale-bytecode", None),
            ("calc/__pycache__/metrics.cpython-314.pyc", b"stale-bytecode", None),
            ("calc/__MACOSX/._metrics.py", b"junk", None),
        ]
    )
    res = ingest_submission(
        tmp_path / "mixed_pyc",
        "solution.py",
        file_name="mixed.zip",
        file_bytes=mixed_zip,
    )
    assert (res.submission_dir / "solution.py").is_file()
    assert not (res.submission_dir / "__pycache__").exists()
    assert not (res.submission_dir / "calc" / "__pycache__").exists()
    assert not (res.submission_dir / "calc" / "__MACOSX").exists()


def test_ingest_zip_rejects_uppercase_py_only_and_allows_dotslash_prefix(tmp_path):
    upper_only_zip = _make_zip([("SOLUTION.PY", b"def broken(:\n", None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "upper_only",
            "solution.py",
            file_name="upper.zip",
            file_bytes=upper_only_zip,
        )

    # Single-file upload with .PY still renames to task.entry_file safely.
    single_upper = ingest_submission(
        tmp_path / "single_upper",
        "solution.py",
        file_name="MyHw.PY",
        file_bytes=b"x = 1\n",
    )
    assert (single_upper.submission_dir / "solution.py").is_file()

    dotslash_zip = _make_zip(
        [
            ("./", b"", (stat.S_IFDIR | 0o755) << 16),
            ("./calc/__init__.py", b"x = 1\n", None),
        ]
    )
    dotslash_res = ingest_submission(
        tmp_path / "dotslash",
        "calc/__init__.py",
        file_name="dotslash.zip",
        file_bytes=dotslash_zip,
    )
    assert (dotslash_res.submission_dir / "calc" / "__init__.py").is_file()

    dotslash_traversal = _make_zip([("./../../evil.py", b"x = 1\n", None)])
    with pytest.raises(InvalidSubmissionError):
        ingest_submission(
            tmp_path / "dotslash_trav",
            "solution.py",
            file_name="trav.zip",
            file_bytes=dotslash_traversal,
        )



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
