import json
import os
import subprocess
import sys

import numpy as np
import pytest

from annlite import __version__, cli, vecio
from tests.conftest import BASE_FILE, GT_FILE, QUERY_FILE


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture(scope="module")
def index_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("cli") / "sift.ann")
    args = ["build", BASE_FILE, "-o", path, "--limit", "1500", "--M", "8",
            "--ef-construction", "40", "--quiet"]  # fmt: skip
    assert cli.main(args) == 0
    return path


def test_version_and_module_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "annlite", "--version"], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0 and proc.stdout.strip() == f"annlite {__version__}"


def test_no_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2 and "usage:" in capsys.readouterr().err


def test_build_reports_what_it_wrote(capsys, tmp_path):
    out_path = tmp_path / "idx é 🌍.ann"
    code, out, err = run(capsys, "build", BASE_FILE, "-o", out_path, "--type", "ivf",
                         "--limit", "800", "--nlist", "8")  # fmt: skip
    assert code == 0
    assert "built ivf index: 800 vectors, dimension 128, metric l2" in out
    assert f"wrote {out_path} (" in out and "per vector)" in out
    assert "read 800 vectors" in err and "training on 800 vectors" in err


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf", "ivfpq"])
def test_build_query_round_trip_for_every_type(capsys, tmp_path, kind):
    path = tmp_path / f"{kind}.ann"
    extra = ["--store-vectors"] if kind == "ivfpq" else []
    built = run(capsys, "build", BASE_FILE, "-o", path, "--type", kind, "--limit", "600", "--M",
                "8", "--ef-construction", "40", "--nlist", "8", "--quiet", *extra)  # fmt: skip
    assert built[0] == 0
    rerank = ["--rerank", "4"] if kind == "ivfpq" else []
    code, out, _ = run(capsys, "query", path, BASE_FILE, "--limit", "3", "-k", "2", "--json",
                       *rerank)  # fmt: skip
    assert code == 0
    payload = json.loads(out)
    assert payload["index"] == kind and [r["ids"][0] for r in payload["results"]] == [0, 1, 2]
    assert payload["results"][0]["distances"][0] == 0.0
    assert run(capsys, "verify", path)[0] == 0


def test_query_text_output_and_search_options(capsys, index_file):
    code, out, _ = run(capsys, "query", index_file, QUERY_FILE, "--limit", "2", "-k", "3",
                       "--ef", "50")  # fmt: skip
    lines = out.splitlines()
    assert code == 0 and lines[0].startswith("query 0: ") and lines[0].count(":") == 4
    assert lines[2].startswith("2 queries in ")
    code, _, err = run(capsys, "query", index_file, QUERY_FILE, "--nprobe", "4")
    assert code == 2 and "--nprobe does not apply to a hnsw index" in err


def test_query_filters(capsys, index_file, tmp_path):
    allow = tmp_path / "allow.txt"
    allow.write_text("10\r\n20\r\n30\r\n", encoding="utf-8")
    code, out, _ = run(capsys, "query", index_file, QUERY_FILE, "--limit", "1", "-k", "5",
                       "--allow", allow, "--json")  # fmt: skip
    assert code == 0 and sorted(json.loads(out)["results"][0]["ids"]) == [10, 20, 30]
    code, out, _ = run(capsys, "query", index_file, QUERY_FILE, "--limit", "4", "-k", "5",
                       "--allow-range", "100:400", "--json")  # fmt: skip
    ids = [i for r in json.loads(out)["results"] for i in r["ids"]]
    assert len(ids) == 20 and all(100 <= i < 400 for i in ids)


def test_query_output_file_and_dash(capsys, index_file, tmp_path):
    out_file = tmp_path / "res.json"
    code, out, _ = run(capsys, "query", index_file, QUERY_FILE, "--limit", "1", "--json",
                       "-o", out_file)  # fmt: skip
    assert code == 0 and out == "" and json.loads(out_file.read_text(encoding="utf-8"))["k"] == 10
    code, out, _ = run(capsys, "query", index_file, QUERY_FILE, "--limit", "1", "--json", "-o", "-")
    assert code == 0 and json.loads(out)["k"] == 10
    code, _, err = run(capsys, "query", index_file, QUERY_FILE, "-o", tmp_path / "no" / "x.txt")
    assert code == 2 and "cannot write" in err


def test_info_text_and_json(capsys, index_file):
    code, out, _ = run(capsys, "info", index_file)
    assert code == 0 and "hnsw index, format version 1" in out
    assert "vectors: 1,500 live, 0 tombstoned, dimension 128" in out and "links0" in out
    code, out, _ = run(capsys, "info", index_file, "--json")
    info = json.loads(out)
    assert info["type"] == "hnsw" and info["params"]["M"] == 8
    assert info["file_bytes"] == os.path.getsize(index_file)
    assert {s["name"] for s in info["sections"]} >= {"vectors", "links0", "levels"}


def test_add_delete_compact_workflow(capsys, index_file, tmp_path):
    work = tmp_path / "work.ann"
    extra = tmp_path / "extra.npy"
    np.save(extra, vecio.read_vectors(BASE_FILE)[1500:1510])
    code, out, _ = run(capsys, "add", index_file, extra, "-o", work, "--quiet")
    assert code == 0 and "added 10 vectors (ids 1500..1509); index now holds 1,510" in out
    code, out, _ = run(capsys, "delete", work, "--ids", "0,1,1509")
    assert code == 0 and "deleted 3 vectors; index now holds 1,507 live and 3 tombstoned" in out
    code, out, _ = run(capsys, "query", work, BASE_FILE, "--limit", "1", "-k", "1", "--json")
    assert json.loads(out)["results"][0]["ids"] != [0]
    code, _, err = run(capsys, "delete", work, "--ids", "0")
    assert code == 2 and "id 0 is not in the index" in err
    assert run(capsys, "delete", work, "--ids", "0,5", "--missing-ok")[0] == 0
    ids_file = tmp_path / "gone.txt"
    ids_file.write_text("7\n8\n", encoding="utf-8")
    assert run(capsys, "delete", work, "--ids-file", ids_file)[0] == 0
    packed = tmp_path / "packed.ann"
    code, out, _ = run(capsys, "compact", work, "-o", packed)
    assert code == 0 and "1,510 slots (6 tombstoned) -> 1,504 slots" in out
    code, out, _ = run(capsys, "verify", packed, "--json")
    report = json.loads(out)
    assert code == 0 and report["ok"] and report["stats"]["vectors"] == 1504
    # the original index file was never modified
    assert json.loads(run(capsys, "info", index_file, "--json")[1])["live_vectors"] == 1500


def test_add_with_wrong_dimension_or_duplicate_ids(capsys, index_file, tmp_path):
    narrow = tmp_path / "narrow.npy"
    np.save(narrow, np.zeros((2, 5), dtype=np.float32))
    code, _, err = run(capsys, "add", index_file, narrow, "-o", tmp_path / "o.ann")
    assert code == 2 and "has dimension 5 but the index has 128" in err
    ok = tmp_path / "ok.npy"
    np.save(ok, np.ones((2, 128), dtype=np.float32))
    ids = tmp_path / "ids.txt"
    ids.write_text("3 4", encoding="utf-8")
    code, _, err = run(capsys, "add", index_file, ok, "--ids", ids, "-o", tmp_path / "o.ann")
    assert code == 2 and "id 3 is already in the index" in err
    assert not (tmp_path / "o.ann").exists()


def test_verify_detects_corruption_with_exit_code_1(capsys, index_file, tmp_path):
    blob = bytearray(open(index_file, "rb").read())
    blob[len(blob) // 2] ^= 0x10
    bad = tmp_path / "bad.ann"
    bad.write_bytes(blob)
    code, out, _ = run(capsys, "verify", bad)
    assert code == 1 and "PROBLEM:" in out and "checksum mismatch in section" in out
    assert out.strip().endswith("FAILED")
    code, out, _ = run(capsys, "verify", bad, "--json")
    assert code == 1 and json.loads(out)["ok"] is False
    for command in (["query", bad, QUERY_FILE], ["info", bad], ["compact", bad, "-o", bad]):
        code, _, err = run(capsys, *command)
        assert code == 1 and err.startswith("annlite: corrupt index:") and err.count("\n") == 1


def test_verify_reports_graph_stats_and_reachability_gate(capsys, index_file):
    code, out, _ = run(capsys, "verify", index_file)
    assert code == 0 and "reachable_per_layer" in out
    assert out.strip().endswith("OK: checksums and structure are valid")
    assert run(capsys, "verify", index_file, "--min-reachable", "0.9")[0] == 0


def test_not_an_index_file(capsys, tmp_path):
    for name, content in (("empty.ann", b""), ("text.ann", "hello\r\nworld 🌍\r\n".encode())):
        path = tmp_path / name
        path.write_bytes(content)
        code, _, err = run(capsys, "info", path)
        assert code == 1 and "corrupt index" in err and "Traceback" not in err


@pytest.mark.parametrize(
    "argv,message",
    [
        (["build", "missing.fvecs", "-o", "x.ann"], "file not found: missing.fvecs"),
        (["query", "missing.ann", QUERY_FILE], "index file not found: missing.ann"),
        (["info", "."], "is a folder, not an index file"),
        (["build", ".", "-o", "x.ann"], "is a folder, not a vector file"),
        (["build", GT_FILE, "-o", "x.ann"], "holds integer ids, not vectors"),
        (["gt", BASE_FILE, QUERY_FILE, "-o", "gt.txt", "--limit", "50", "-k", "3"],
         "unsupported output type"),
        (["gt", BASE_FILE, QUERY_FILE, "-o", "gt.ivecs", "--limit", "5", "-k", "9"],
         "k=9 is larger than the number of base vectors"),
        (["build", BASE_FILE, "-o", "x.ann", "--type", "ivf", "--limit", "10", "--nlist", "50"],
         "nlist=50 needs at least 50 training vectors"),
        (["build", BASE_FILE, "-o", "x.ann", "--type", "ivfpq", "--limit", "300", "--pq-m", "7"],
         "cannot be cut into 7 equal parts"),
        (["bench", BASE_FILE, QUERY_FILE, "--gt", GT_FILE, "--limit", "500"],
         "drop --gt to compute the truth for the subset"),
        (["bench", BASE_FILE, QUERY_FILE, "--gt", QUERY_FILE, "--limit", "500"],
         "ground truth must hold whole-number row ids"),
    ],
)  # fmt: skip
def test_expected_failures_are_one_line_and_exit_2(capsys, tmp_path, monkeypatch, argv, message):
    monkeypatch.chdir(tmp_path)
    code, out, err = run(
        capsys, *argv, *(["--quiet"] if argv[0] in ("build", "gt", "bench") else [])
    )
    assert code == 2 and message in err
    assert err.startswith("annlite: error: ") and err.count("\n") == 1 and "Traceback" not in err


@pytest.mark.parametrize(
    "argv",
    [
        ["build", "v.fvecs", "-o", "x.ann", "--M", "1"],
        ["build", "v.fvecs", "-o", "x.ann", "--M", "0"],
        ["build", "v.fvecs", "-o", "x.ann", "--ef-construction", "-5"],
        ["build", "v.fvecs", "-o", "x.ann", "--nlist", "0"],
        ["build", "v.fvecs", "-o", "x.ann", "--pq-bits", "9"],
        ["build", "v.fvecs", "-o", "x.ann", "--limit", "0"],
        ["build", "v.fvecs", "-o", "x.ann", "--type", "btree"],
        ["build", "v.fvecs", "-o", "x.ann", "--metric", "hamming"],
        ["build", "v.fvecs", "-o", "x.ann", "--seed", "abc"],
        ["build", "v.fvecs"],
        ["query", "x.ann", "q.fvecs", "-k", "0"],
        ["query", "x.ann", "q.fvecs", "--ef", "0"],
        ["query", "x.ann", "q.fvecs", "--nprobe", "1.5"],
        ["query", "x.ann", "q.fvecs", "--allow-range", "9:3"],
        ["query", "x.ann", "q.fvecs", "--allow-range", "abc"],
        ["query", "x.ann", "q.fvecs", "--allow", "a", "--allow-range", "1:2"],
        ["delete", "x.ann"],
        ["verify", "x.ann", "--min-reachable", "1.5"],
        ["bench", "b.fvecs", "q.fvecs", "--ef", "10,0"],
        ["bench", "b.fvecs", "q.fvecs", "--nprobe", ""],
        ["bench", "b.fvecs", "q.fvecs", "--index", "flat,btree"],
        ["bench", "b.fvecs", "q.fvecs", "--repeat", "0"],
        ["bench", "b.fvecs", "q.fvecs", "--min-recall", "2"],
        ["bench", "b.fvecs", "q.fvecs", "-k", "0"],
        ["frobnicate"],
    ],
)
def test_invalid_flag_values_are_usage_errors(capsys, argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "usage:" in err and "Traceback" not in err


def test_delete_with_bad_id_text(capsys, index_file):
    code, _, err = run(capsys, "delete", index_file, "--ids", "1,two")
    assert code == 2 and "'two' is not a valid id" in err
    code, _, err = run(capsys, "delete", index_file, "--ids", ",")
    assert code == 2 and "no ids given" in err


def test_gt_matches_the_published_ground_truth(capsys, tmp_path):
    out_file = tmp_path / "gt.ivecs"
    code, out, _ = run(capsys, "gt", BASE_FILE, QUERY_FILE, "-o", out_file, "-k", "10", "--quiet")
    assert code == 0 and "exact 10 nearest neighbours of 100 queries over 10,000 vectors" in out
    mine, published = vecio.read_array(str(out_file)), vecio.read_array(GT_FILE)[:, :10]
    assert (mine == published).mean() > 0.995  # differences are equal-distance ties only


def test_bench_command_text_json_md_and_gate(capsys, tmp_path):
    common = ["bench", BASE_FILE, QUERY_FILE, "--limit", "1000", "--queries-limit", "20",
              "--index", "flat,ivf", "--nlist", "8", "--nprobe", "1,8", "--no-heap",
              "--quiet"]  # fmt: skip
    code, out, _ = run(capsys, *common)
    assert code == 0 and "annlite bench: 1,000 base vectors, 128 dimensions, 20 queries" in out
    assert "ivf    nlist=8  nprobe=8" in out
    code, out, _ = run(capsys, *common, "--format", "json")
    report = json.loads(out)
    assert code == 0 and [r["recall@10"] for r in report["results"]][0] == 1.0
    out_file = tmp_path / "bench.md"
    code, out, _ = run(capsys, *common, "--format", "md", "-o", out_file)
    assert code == 0 and out == "" and "| ivf |" in out_file.read_text(encoding="utf-8")
    code, _, err = run(capsys, *common, "--nprobe", "1", "--index", "ivf", "--min-recall", "0.999")
    assert code == 1 and "recall gate failed" in err and "ivf 0." in err
    assert run(capsys, *common, "--min-recall", "0.999")[0] == 0


def test_bench_with_published_ground_truth_and_index_dir(capsys, tmp_path):
    argv = ["bench", BASE_FILE, QUERY_FILE, "--gt", GT_FILE, "--index", "ivf", "--nlist", "16",
            "--nprobe", "16", "--index-dir", tmp_path / "cache", "--no-heap", "--format",
            "json"]  # fmt: skip
    code, out, err = run(capsys, *argv)
    assert code == 0 and json.loads(out)["results"][0]["recall@10"] == 1.0
    assert "ivf: building over 10,000 vectors" in err
    code, out, err = run(capsys, *argv)
    assert code == 0 and "ivf: loaded" in err and "building" not in err


def test_mutants_command(capsys, monkeypatch):
    from annlite import selfcheck

    fake = {"data": "d", "clean": [], "clean_ok": True, "mutants": [], "caught": 0, "total": 0,
            "ok": True}  # fmt: skip
    monkeypatch.setattr(selfcheck, "run_mutants", lambda log=None: fake)
    code, out, _ = run(capsys, "mutants")
    assert code == 0 and "0 of 0 planted bugs caught; clean run passes" in out
    monkeypatch.setattr(selfcheck, "run_mutants", lambda log=None: dict(fake, ok=False))
    code, out, _ = run(capsys, "mutants", "--json")
    assert code == 1 and json.loads(out)["ok"] is False


def test_ctrl_c_exits_130_and_leaves_no_partial_index(capsys, tmp_path, monkeypatch):
    from annlite import bench

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "build_index", interrupted)
    out_path = tmp_path / "never.ann"
    code, _, err = run(capsys, "build", BASE_FILE, "-o", out_path, "--limit", "50", "--quiet")
    assert code == 130 and err.strip() == "annlite: interrupted"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits; Windows ACLs differ")
def test_unreadable_and_unwritable_paths(capsys, index_file, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root ignores permission bits")
    locked = tmp_path / "locked.fvecs"
    locked.write_bytes(open(QUERY_FILE, "rb").read())
    locked.chmod(0)
    code, _, err = run(capsys, "query", index_file, locked)
    assert code == 2 and "cannot read" in err and "Permission denied" in err
    locked.chmod(0o600)
    folder = tmp_path / "readonly"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        code, _, err = run(capsys, "compact", index_file, "-o", folder / "x.ann")
        assert code == 2 and "cannot write" in err
    finally:
        folder.chmod(0o700)


def test_windows_style_path_in_error_message(capsys):
    code, _, err = run(capsys, "info", "C:\\data\\missing index.ann")
    assert code == 2 and "C:\\data\\missing index.ann" in err
