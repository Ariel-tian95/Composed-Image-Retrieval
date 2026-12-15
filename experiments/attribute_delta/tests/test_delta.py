"""CPU only. Data, directions and scores below are synthetic."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.attribute_delta import build_text_deltas as txt
from experiments.attribute_delta import core as c
from experiments.attribute_delta import prepare_features as prep
from experiments.attribute_delta import stage1_geometry as geo
from experiments.attribute_delta import stage2_retrieval as search
from experiments.attribute_delta import stage3_report as report
from experiments.attribute_delta import statistics_eval as stats
from experiments.attribute_delta.e6 import fusion
from experiments.attribute_delta.run_pipeline import main, pipeline


@pytest.fixture
def cfg():
    return {**c.read(c.HERE / "configs/protocol.json"), "bootstrap": 100}


def store(tmp_path, cfg):
    c.save(tmp_path / "protocol.json", {"mode": "SYNTHETIC", "config": cfg})
    return c.Store(tmp_path, cfg, dict(c.SPACE, checkpoint="mock", dim=8), "cpu")


def test_difference_sign_scale_and_lambda_zero():
    x = np.eye(3, dtype="f")
    t = x[[1, 2, 1]]
    with pytest.raises(ValueError):
        txt.differences(x, x[[1, 2, 0]])
    d = txt.differences(x * 4, t * 5)
    np.testing.assert_allclose(d, t - x)
    np.testing.assert_allclose(d, -txt.differences(t, x))
    np.testing.assert_allclose(c.residual(x, d, 1), t)
    np.testing.assert_allclose(np.linalg.norm(c.residual(x, d, 0.25), axis=-1), 1)
    for name in ["A2", "A3", "B1", "B2", "B3"]:
        v = search.transform(name, x, t, t, d, np.ones(3, bool), 0, 10)
        np.testing.assert_array_equal(v, x if name.startswith("A") else t)
    with pytest.raises(ValueError):
        c.residual(x, d[:1], 1)
    with pytest.raises(ValueError):
        c.unit(np.zeros(2))


def test_random_norm_and_reproducibility():
    d = np.arange(40).reshape(5, 8) * 0.1
    d[0] = 0
    x = c.equal_random(d, 17)
    np.testing.assert_allclose(
        np.linalg.norm(x, axis=-1), np.linalg.norm(d, axis=-1), rtol=2e-6
    )
    np.testing.assert_array_equal(x, c.equal_random(d, 17))
    assert not np.allclose(x, c.equal_random(d, 18))


def test_slerp_extremes():
    a = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype="f")
    b = np.array([[0, 1], [1, 0], [-1, 0], [1, 1e-8]], dtype="f")
    np.testing.assert_allclose(c.slerp(a, b, 0), a)
    np.testing.assert_allclose(c.slerp(a, b, 1), b)
    half = c.slerp(a, b, 0.5)
    np.testing.assert_allclose(half[0], np.sqrt(0.5))
    np.testing.assert_allclose(np.linalg.norm(half, axis=1), 1, atol=1e-6)
    assert abs(half[2, 0]) < 1e-6
    with pytest.raises(ValueError):
        c.slerp(a, b, 1.1)


@pytest.mark.parametrize(
    "bad", ["image_tokens", "text_hidden", "pseudo_word", "other_model"]
)
def test_incompatible_space(bad):
    x = np.eye(2, 768, dtype="f")
    meta = (
        dict(c.SPACE, projection=bad)
        if bad != "other_model"
        else dict(c.SPACE, checkpoint=bad)
    )
    with pytest.raises(ValueError):
        c.validate(x, x.shape, meta)
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        c.validate(x, x.shape, c.SPACE)


def test_reference_only_and_abstention(cfg):
    assert txt.parse(["from red to blue", "is silk"], {}, cfg) == (
        "color",
        "red",
        "blue",
    )
    assert txt.parse(["has long sleeves"], {"sleeve": "short-sleeved"}, cfg) == (
        "sleeve",
        "short-sleeved",
        "long-sleeved",
    )
    assert txt.parse(["white instead of black"], {}, cfg) == ("color", "black", "white")
    for t in [
        "red and blue",
        "not blue",
        "has a logo",
        "has longer sleeves",
        "keep blue",
        "red and sleeveless",
    ]:
        assert txt.parse([t], {"color": "black"}, cfg) is None
    assert txt.parse(["has long sleeves"], {}, cfg) is None


def test_split_and_label_leakage(tmp_path, cfg):
    ids = [f"id{i}" for i in range(61)]
    caps = [
        {"candidate": i, "captions": ["from red to blue", "is silk"], "target": ids[-1]}
        for i in ids[:30]
    ] * 2
    cfg["counts"]["dress"] = [60, 61]
    c.save(tmp_path / "image_splits/split.dress.val.json", ids)
    p = tmp_path / "captions/cap.dress.val.json"
    c.save(p, caps)
    _, rows, y = prep.metadata(tmp_path, "dress", cfg)
    for r in caps:
        r["target"] = ids[-2]
    c.save(p, caps)
    _, again, y2 = prep.metadata(tmp_path, "dress", cfg)
    assert rows == again and np.all(y != y2)
    assert not {r["ref"] for r in rows if r["split"] == "select"} & {
        r["ref"] for r in rows if r["split"] == "eval"
    }
    assert all("target" not in r for r in rows)


def test_recall_bootstrap_and_ties():
    np.testing.assert_array_equal(
        search.ranks(np.array([[1, 1, 0], [0.1, 0, 0.2]]), [1, 2]), [2, 1]
    )
    assert stats.hits([1, 10, 11, 50, 51]).mean(0).tolist() == [40, 80]
    assert stats.hits([[1, 51], [11, 12]]).tolist() == [[50, 50], [0, 100]]
    assert c.paired([np.ones((8, 2)), np.zeros((2, 2))], 1, 100) == [
        [0.5, 0.5],
        [0.5, 0.5],
    ]
    assert stats.macro(
        {"shirt": [10], "dress": [20], "toptee": [55, 55, 55]}
    ).tolist() == [100 / 3, 200 / 3]


def test_matching_and_unknowns():
    rows = [
        {"category": ("shirt",), "color": (v,), "material": ("silk",)}
        for v in ["red", "red", "blue", "blue", "blue"]
    ]
    pairs = list(geo.matched(rows, ("color", "red", "blue")))
    assert len(pairs) == 2 and len({v for x, y, *_ in pairs for v in (x, y)}) == 4
    assert geo.assess(rows[0], {"color": ("blue",)}, "color", "blue") == (
        True,
        None,
        None,
    )
    assert geo.assess(rows[0], {"material": ("silk",)}, "color", "blue") == (
        None,
        True,
        None,
    )
    assert geo.assess(rows[0], rows[2], "color", "blue") == (True, True, True)


def test_failure_output(tmp_path):
    p = tmp_path / "missing"
    args = [
        "--stage",
        "all",
        "--out",
        str(tmp_path / "out"),
        "--checkpoint",
        str(p),
        "--imat",
        str(p),
        "--fashion",
        str(p),
    ]
    assert main(args) == 1
    r = c.read(tmp_path / "out/report.json")
    assert r["failures"] and r["conclusions"]["B1"]["status"] == "FAILED"
    assert (tmp_path / "out/report.md").exists() and (
        tmp_path / "out/status.csv"
    ).exists()
    assert main(["--stage", "report", "--out", str(tmp_path / "out")]) == 0


def test_cache_integrity(tmp_path, cfg):
    s = store(tmp_path, cfg)
    shape = {"x": (2, 8)}
    s.cache("example", 1, lambda: {"x": np.eye(2, 8)}, shape)
    s.cache("example", 1, lambda: pytest.fail("cache miss"), shape)
    with pytest.raises(ValueError):
        s.cache("example", 2, None, shape)
    (tmp_path / "cache/example.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        s.cache("example", 1, None, shape)


def test_gate():
    def flags(gain):
        return stats.gate(
            {
                k: {"all": {"gain": v}}
                for k, v in [("B1", gain), ("B2", [0.1, 0]), ("B3", [0, 0])]
            },
            -1,
        )

    assert all(flags([0.2, -1]).values())
    assert not all(flags([0.2, -1.01]).values())
    assert not all(flags([0.1, 0]).values())


def fixture_data(cfg, positive):
    x, y = np.eye(8, dtype="f")[:2]
    g = np.stack([x] * 60 + [y])
    key = ("color", "red", "blue")
    ds = {key: np.stack([y - x, y - x])}
    rows = [
        {
            "split": a,
            "index": 0,
            "change": key if i % 2 else None,
            "ref": a,
            "id": str(i),
        }
        for i, a in enumerate(["select"] * 4 + ["eval"] * 4)
    ]
    data = {
        cat: {
            "g": g,
            "q": g[:8] if positive else np.stack([y] * 8),
            "t": np.stack([y] * 8),
            "ids": list(range(61)),
            "rows": rows,
            "targets": np.full(8, 60),
            "visual": np.zeros((8, 61), dtype="f"),
        }
        for cat in c.CATS
    }
    cfg["historical_B0"] = {cat: ([0, 0] if positive else [100, 100]) for cat in c.CATS}
    return data, ds


@pytest.mark.parametrize("positive", [True, False])
def test_full_search_stop_and_resume(tmp_path, cfg, positive):
    data, ds = fixture_data(cfg, positive)
    s = store(tmp_path, cfg)

    def run():
        runner = search.Retrieval(s, data, ds, None, None)
        runner.run()
        report.generate(tmp_path)
        assert not s.errors
        return c.read(tmp_path / "report.json")

    r = run()
    ev = r["retrieval"]["events"]
    assert ev["B"]["early_stop"] != positive
    assert set(ev["B"]["weights"].values()) == ({1} if positive else {0.1})
    assert ("C1" in r["retrieval"]["metrics"]) == positive
    assert len(r["retrieval"]["search"]["A3"]) == 6
    assert len(list((tmp_path / "trials").glob("eval_B2*"))) == 3
    if positive:
        assert r["conclusions"]["B1"]["status"] == "POSITIVE"
        assert r["retrieval"]["metrics"]["B1"]["supported"]["gain"] == [100, 100]
        assert r["retrieval"]["score_distributions"]
    else:
        assert "成本控制" in ev["C_skip"]
    stamp = (tmp_path / "frozen_B.json").stat().st_mtime_ns
    assert run()["retrieval"] == r["retrieval"]
    assert (tmp_path / "frozen_B.json").stat().st_mtime_ns == stamp


def test_independent_failure(tmp_path, cfg):
    data, ds = fixture_data(cfg, True)
    s = store(tmp_path, cfg)
    data["shirt"]["q"] = None
    search.Retrieval(s, data, ds, None, None).run()
    report.generate(tmp_path)
    r = c.read(tmp_path / "report.json")
    assert (
        r["experiments"]["A3"] == "DONE"
        and r["conclusions"]["B1"]["status"] == "FAILED"
    )


def test_e6_scale():
    q = torch.eye(3)
    regions = q[:, None, :].repeat(1, 3, 1)
    torch.testing.assert_close(fusion(q, q, regions, regions, regions, regions), q)


class MockEncoder:
    def text(self, strings):
        return np.stack(
            [
                c.unit(
                    np.random.default_rng(int(c.signature(t)[:8], 16)).normal(size=8)
                )
                for t in strings
            ]
        )

    def gallery(self, paths):
        return self.text([p.name for p in paths])

    def context(self, items):
        return self.gallery([p for p, _ in items])


def test_simulated_pipeline(tmp_path, cfg):
    out = tmp_path / "synthetic"
    cfg["counts"] = {cat: [24, 60] for cat in c.CATS}
    cfg["baseline_tolerance_pp"] = 100
    s = store(out, cfg)
    f = tmp_path / "fashion"
    im = tmp_path / "imat"
    labels = []
    for root in (f, im):
        (root / "images").mkdir(parents=True)
        for i in range(60):
            (root / "images" / f"{i}.jpg").touch()
    for i in range(12):
        labels.append(
            {
                "item_ID": str(i),
                "labels": {
                    "category": "shirt",
                    "material": "silk",
                    "color": "red" if i % 2 else "blue",
                },
            }
        )
    (im / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    for cat in c.CATS:
        c.save(f / f"image_splits/split.{cat}.val.json", list(map(str, range(60))))
        c.save(
            f / f"captions/cap.{cat}.val.json",
            [
                {
                    "candidate": str(i),
                    "target": str(i + 25),
                    "captions": ["is silk", "has a logo"],
                }
                for i in range(24)
            ],
        )
    args = SimpleNamespace(stage="all", fashion=f, imat=im, heads=None)
    pipeline(s, args, MockEncoder())
    report.generate(out)
    assert not s.errors
    r = c.read(out / "report.json")
    assert r["mode"] == "SYNTHETIC" and r["G2"]["color/red/blue"]["n"] == 6
    assert r["G3"]["color/red/blue"]["n"] == 6 and len(r["G1"]) == 30
    assert r["retrieval"]["metrics"]["A3"]["supported"]["n"] == 0
    assert r["retrieval"]["events"]["A"]["early_stop"]
    assert r["retrieval"]["events"]["A"]["weights"]["A3"] == 1
    assert (out / "queries.csv").exists()
    assert r["conclusions"]["B1"]["status"] == "NOT_EVALUATED"
    args.stage = "baseline"
    pipeline(s, args, MockEncoder())
    assert (out / "baseline_audit.json").exists()
    smoke_store = store(tmp_path / "smoke", cfg)
    args.stage = "smoke"
    pipeline(smoke_store, args, MockEncoder())
    assert not smoke_store.errors and (smoke_store.out / "smoke_only.json").exists()


def test_e6_auxiliary_scale():
    from experiments.attribute_delta.e6 import assist

    g = np.eye(3)
    d = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    base = np.ones((2, 3)) * 0.5
    fused, aux = assist(base, d, g, 0.1, "cpu")
    np.testing.assert_allclose(aux, d)
    np.testing.assert_allclose(fused, [[0.5, 0.7, 0.5], [0.5, 0.5, 0.5]])
    np.testing.assert_array_equal(assist(base, d, g, 0, "cpu")[0], base)


def test_imat_shard_order_and_checksum(tmp_path, cfg):
    s = store(tmp_path / "out", cfg)
    v = tmp_path / "feats_00000.npy"
    np.save(v, np.eye(2, 8))
    f = tmp_path / "labels_00000.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(
                {"idx": i, "item_ID": i, "labels": {"sleeve": ["Short Sleeves"]}}
            )
            for i in range(2)
        )
    )
    meta = {
        "space": s.space,
        "labels": "iMaterialist-ground-truth",
        "sha256": {p.name: c.digest(p) for p in (v, f)},
        "count": 2,
    }
    c.save(tmp_path / "provenance.json", meta)
    ids, labels, g = prep.load_imat(tmp_path, s, None)
    np.testing.assert_array_equal(g, np.eye(2, 8))
    assert ids == ["0", "1"] and labels[0]["sleeve"] == ("short-sleeved",)
    f.write_text(f.read_text().replace('"idx": 1', '"idx": 9'))
    with pytest.raises(ValueError, match="checksum"):
        prep.load_imat(tmp_path, s, None)
    meta["sha256"][f.name] = c.digest(f)
    c.save(tmp_path / "provenance.json", meta)
    with pytest.raises(ValueError, match="shard order"):
        prep.load_imat(tmp_path, s, None)


def test_cache_version_and_selection_lock(tmp_path, cfg):
    from experiments.attribute_delta.preflight_check import lock

    s = c.Store(tmp_path / "out", cfg, c.SPACE, "cpu")
    args = SimpleNamespace(
        fashion=tmp_path / "fiq",
        imat=tmp_path / "im",
        heads=None,
        checkpoint=tmp_path / "mock",
        stage="retrieval",
    )
    lock(s, args)
    lock(s, args)
    cfg["seed"] += 1
    with pytest.raises(ValueError, match="identity"):
        lock(s, args)


def test_control_gain_and_labels():
    m = {"gain": [0.4, 0.1], "ci95": [[0.01, 0.6], [-0.1, 0.2]]}
    assert report.classify(m, False) == "POSITIVE"
    m["ci95"][0][0] = -0.2
    assert report.classify(m, False) == "INCONCLUSIVE"
    m["gain"][0] = 0
    assert report.classify(m, True) == "PROXY_ONLY"
    assert report.classify(m, False) == "NO_GAIN"


def test_no_label_unsupported_all_baselines():
    x, t = np.eye(2, dtype="f"), np.flip(np.eye(2, dtype="f"), 1)
    for name in ("A2", "A3", "B1", "B2", "B3"):
        v = search.transform(name, x, t, t, x, np.zeros(2, bool), 0.5, 17)
        np.testing.assert_array_equal(v, c.unit(x + t) if name[0] == "A" else t)
