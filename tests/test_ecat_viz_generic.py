"""Generic plotting contracts: this suite imports neither CSI nor eqtools."""
import json
import warnings
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from ecat_viz import load_cpt, list_cmaps, publication_figsize, save_column_width
from ecat_viz import _font_utils as fonts, _style_utils as widths


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(fonts.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(fonts, "_font_probe_cache", None, raising=False)
    if hasattr(fonts._probe_chinese_fonts, "cache_clear"):
        fonts._probe_chinese_fonts.cache_clear()
    original = widths._registry._column_widths.copy()
    yield
    widths._registry._column_widths = original
    plt.close("all")


@pytest.mark.parametrize("scalar", [np.int32, np.int64, np.float32, np.float64])
def test_numpy_width_has_same_units_as_python_number(scalar):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert publication_figsize(scalar(10), unit="cm") == pytest.approx(
            publication_figsize(10, unit="cm"))


@pytest.mark.parametrize("value", [np.int64(-1), np.float32(-1), np.float32(0),
                                  np.float32(np.nan), np.float32(np.inf)])
def test_invalid_numpy_width_is_rejected(value):
    with pytest.raises(ValueError, match="finite positive"):
        publication_figsize(value)


def test_case_alias_save_and_reload_agree(tmp_path):
    path = tmp_path / "widths.json"
    path.write_text(json.dumps({"column_widths": {"REVIEW_WIDTH": 5},
                                "unrelated": {"keep": True}}), encoding="utf-8")
    save_column_width("review_width", 4, path)
    assert publication_figsize("REVIEW_WIDTH")[0] == 4
    widths._load_config_file(path)
    assert publication_figsize("review_width")[0] == 4
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"column_widths": {"review_width": 4}, "unrelated": {"keep": True}}


def test_equal_width_aliases_normalize_on_save(tmp_path):
    path = tmp_path / "widths.json"
    path.write_text('{"column_widths": {"WIDTH": 3, "width": 3}}', encoding="utf-8")
    save_column_width("other", 4, path)
    assert json.loads(path.read_text())["column_widths"] == {"width": 3, "other": 4}


def test_conflicting_width_aliases_are_atomic(tmp_path):
    path = tmp_path / "widths.json"
    original = '{"column_widths": {"review_good": 2, "review_width": 3, "REVIEW_WIDTH": 5}}'
    path.write_text(original, encoding="utf-8")
    before = widths._registry.list_column_widths()
    with pytest.warns(UserWarning, match="conflict"):
        widths._load_config_file(path)
    assert widths._registry.list_column_widths() == before
    with pytest.raises(ValueError, match="conflict"):
        save_column_width("review_width", 4, path)
    assert path.read_text(encoding="utf-8") == original
    assert widths._registry.list_column_widths() == before


def available_fonts(monkeypatch, names):
    from matplotlib import font_manager
    monkeypatch.setattr(font_manager.fontManager, "ttflist",
                        [SimpleNamespace(name=name) for name in names])


def test_font_refresh_bypasses_disk_and_memory(monkeypatch):
    available_fonts(monkeypatch, [])
    assert fonts.list_chinese_fonts() == {"sans": None, "serif": None}
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    assert fonts.list_chinese_fonts(refresh=True) == {"sans": "Microsoft YaHei", "serif": "SimSun"}
    assert fonts.list_chinese_fonts() == {"sans": "Microsoft YaHei", "serif": "SimSun"}


def test_refreshed_memory_wins_when_disk_cannot_be_updated(monkeypatch):
    fonts._save_font_cache({"cjk_fonts": {"sans": None, "serif": None}})
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    monkeypatch.setattr(fonts, "_save_font_cache", lambda data: None)
    expected = {"sans": "Microsoft YaHei", "serif": "SimSun"}
    assert fonts.list_chinese_fonts(refresh=True) == expected
    assert fonts.list_chinese_fonts() == expected


@pytest.mark.parametrize("data", [None, [], {}, {"cjk_fonts": None},
    {"cjk_fonts": {"sans": None}}, {"cjk_fonts": {"sans": [], "serif": None}}])
def test_invalid_font_cache_is_a_miss(data, monkeypatch):
    fonts._save_font_cache(data)
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    assert fonts.list_chinese_fonts() == {"sans": "Microsoft YaHei", "serif": "SimSun"}


def test_unavailable_cache_path_does_not_block_fonts(monkeypatch):
    def denied():
        raise PermissionError("read-only cache")
    monkeypatch.setattr(fonts, "_get_font_cache_path", denied)
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    assert fonts.list_chinese_fonts() == {"sans": "Microsoft YaHei", "serif": "SimSun"}


def test_unwritable_cache_directory_does_not_block_fonts(monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("read-only home")
    monkeypatch.setattr(fonts.Path, "mkdir", denied)
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    assert fonts.list_chinese_fonts(refresh=True)["sans"] == "Microsoft YaHei"


def test_font_result_cannot_mutate_memory_cache(monkeypatch):
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    result = fonts.list_chinese_fonts(refresh=True)
    result["sans"] = "user mutation"
    assert fonts.list_chinese_fonts()["sans"] == "Microsoft YaHei"


def test_expired_or_corrupt_font_cache_is_a_miss(monkeypatch):
    import os
    available_fonts(monkeypatch, ["Microsoft YaHei", "SimSun"])
    fonts._save_font_cache({"cjk_fonts": {"sans": None, "serif": None}})
    path = fonts._get_font_cache_path()
    os.utime(path, (0, 0))
    assert fonts.list_chinese_fonts()["sans"] == "Microsoft YaHei"
    monkeypatch.setattr(fonts, "_font_probe_cache", None)
    path.write_bytes(b"\xffcorrupt")
    assert fonts.list_chinese_fonts()["sans"] == "Microsoft YaHei"


@pytest.mark.parametrize("name", ["GMT_rainbow", "GMT_sealand", "GMT_topo"])
def test_2cpt_discovery_and_bare_lookup(name):
    assert name in list_cmaps()
    np.testing.assert_array_equal(load_cpt("cpt:" + name)(np.linspace(0, 1, 257)),
                                  load_cpt("cpt:" + name + ".2cpt")(np.linspace(0, 1, 257)))


def test_every_advertised_palette_loads():
    from importlib.resources import files
    names = {p.name.rsplit(".", 1)[0] for p in files("ecat_viz").joinpath("cpt").iterdir()
             if p.name.endswith((".cpt", ".2cpt"))}
    assert set(list_cmaps()) == names
    for name in names:
        assert np.isfinite(load_cpt("cpt:" + name)(np.linspace(0, 1, 257))).all()


def test_duplicate_palette_stem_prefers_cpt_but_explicit_suffix_wins(tmp_path, monkeypatch):
    from ecat_viz import cpt
    folder = tmp_path / "cpt"
    folder.mkdir()
    (folder / "same.cpt").write_text("0 0 0 0 1 255 0 0\n", encoding="utf-8")
    (folder / "same.2cpt").write_text("0 0 0 0 1 0 255 0\n", encoding="utf-8")
    monkeypatch.setattr(cpt, "files", lambda package: tmp_path)
    assert cpt.list_cpts() == ["same"]
    np.testing.assert_array_equal(load_cpt("cpt:same")(1.0), load_cpt("cpt:same.cpt")(1.0))
    assert load_cpt("cpt:same.2cpt")(1.0) != load_cpt("cpt:same")(1.0)


def test_rotated_geographic_geotiff_uses_affine_without_false_warning(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from affine import Affine
    from ecat_viz import plot_geotiff
    transform = Affine(.01, .002, 100, .001, -.01, 30)
    path = tmp_path / "rotated.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=3, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform) as target:
        target.write(np.arange(6, dtype="float32").reshape(2, 3), 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax, mesh = plot_geotiff(path, axis="geo", colorbar=False)
    assert not any("limited georeferencing" in str(w.message) for w in caught)
    xx, yy = np.meshgrid(np.arange(4), np.arange(3))
    x, y = transform * (xx, yy)
    np.testing.assert_allclose(mesh.get_coordinates(), np.stack([x, y], axis=-1))


def test_projected_crs_diagnostic_still_warns():
    Affine = pytest.importorskip("affine").Affine
    from ecat_viz.raster import _warn_if_geo_axis_has_limited_georeferencing
    src = SimpleNamespace(crs=SimpleNamespace(is_geographic=False),
        transform=Affine(10, 0, 500000, 0, -10, 3000000),
        bounds=SimpleNamespace(left=500000, bottom=2999980, right=500030, top=3000000),
        width=3, height=2)
    with pytest.warns(UserWarning, match="projected CRS") as caught:
        _warn_if_geo_axis_has_limited_georeferencing(src, axis="geo")
    assert "file bounds" not in str(caught[0].message)
