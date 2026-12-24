"""Regression contracts for explicit settings and exception-safe styling."""
import logging
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont, fontManager
import numpy as np
import pytest
from ecat_viz import (PlotStyle, bake_text_fonts, finish_fig,
                             register_preset, unregister_preset)

@pytest.fixture(autouse=True)
def isolate():
    with mpl.rc_context():
        yield
    plt.close("all")

@pytest.mark.parametrize("fail", [False, True])
def test_same_instance_nested_and_reused(fail):
    original = mpl.rcParams["font.size"]
    style = PlotStyle("science", fontsize=17)
    with style:
        try:
            with style:
                assert mpl.rcParams["font.size"] == 17
                if fail:
                    raise RuntimeError("body")
        except RuntimeError:
            pass
        assert mpl.rcParams["font.size"] == 17
    assert mpl.rcParams["font.size"] == original
    with style:
        assert mpl.rcParams["font.size"] == 17
    assert mpl.rcParams["font.size"] == original

@pytest.mark.parametrize("overrides", [{"font.size": "bad"}, {"unknown.key": 3}])
@pytest.mark.parametrize("persistent", [False, True])
def test_invalid_configuration_is_atomic(overrides, persistent):
    from ecat_viz._registry import _registry
    original = mpl.rcParams.copy()
    depth = _registry.get_stack_depth()
    with pytest.raises(ValueError, match="invalid rcParam"):
        if persistent:
            PlotStyle.apply("science", fontsize=19, rcparams=overrides)
        else:
            with PlotStyle("science", fontsize=19, rcparams=overrides):
                pytest.fail("invalid context entered")
    assert dict(mpl.rcParams) == dict(original)
    assert _registry.get_stack_depth() == depth

def test_application_failure_rolls_back(monkeypatch):
    original = mpl.rcParams.copy()
    setter = mpl.RcParams.__setitem__
    def fail_once(obj, key, value):
        if obj is mpl.rcParams and key == "font.size" and value == 19:
            raise RuntimeError("write failed")
        return setter(obj, key, value)
    monkeypatch.setattr(mpl.RcParams, "__setitem__", fail_once)
    with pytest.raises(RuntimeError, match="write failed"):
        with PlotStyle("science", fontsize=19, rcparams={"axes.linewidth": 3}):
            pass
    assert dict(mpl.rcParams) == dict(original)

def test_preset_cycle_has_path():
    register_preset("cycle_a", base="cycle_b")
    register_preset("cycle_b", base="cycle_a")
    try:
        with pytest.raises(ValueError, match="cycle_a -> cycle_b -> cycle_a"):
            with PlotStyle("cycle_a"):
                pass
    finally:
        unregister_preset("cycle_a")
        unregister_preset("cycle_b")

def test_persistent_and_context_are_paired():
    original = mpl.rcParams["font.size"]
    PlotStyle.apply("science", fontsize=13)
    try:
        with PlotStyle("science", fontsize=17):
            assert mpl.rcParams["font.size"] == 17
        assert mpl.rcParams["font.size"] == 13
    finally:
        PlotStyle.reset()
    assert mpl.rcParams["font.size"] == original

def test_font_choices_and_properties_survive_finish():
    with PlotStyle("science"):
        fig, ax = plt.subplots()
        explicit = ax.text(0, 0, "explicit", fontfamily="DejaVu Serif", weight="bold", style="italic", fontsize=15)
        mixed = ax.text(0, 1, "mixed", fontfamily=["DejaVu Serif", "sans-serif"])
        file_props = FontProperties(fname=findfont("DejaVu Sans"))
        file_text = ax.text(1, 0, "file", fontproperties=file_props)
        tex = ax.text(1, 1, "tex", usetex=True, fontfamily="serif")
        installed = {font.name.casefold() for font in fontManager.ttflist}
        expected = ["DejaVu Serif", *[name for name in mpl.rcParams["font.sans-serif"]
                                     if name.casefold() in installed]]
        finish_fig(fig)
        assert explicit.get_fontfamily() == ["DejaVu Serif"]
        assert explicit.get_fontweight() == "bold"
        assert explicit.get_fontstyle() == "italic"
        assert explicit.get_fontsize() == 15
        assert file_text.get_fontproperties().get_file() == file_props.get_file()
        assert tex.get_fontfamily() == ["serif"]
        assert mixed.get_fontfamily() == expected
        bake_text_fonts(fig)
        assert mixed.get_fontfamily() == expected
    mpl.rcParams["font.sans-serif"] = ["different"]
    assert mixed.get_fontfamily() == expected

def test_generic_families_keep_only_installed_candidates(monkeypatch):
    with PlotStyle("science", rcparams={
        "font.sans-serif": ["Missing font", "DejaVu Sans", "ARIAL", "sans-serif"],
    }):
        fig, ax = plt.subplots()
        generic = ax.text(0, 0, "generic", fontfamily="sans-serif")
        explicit = ax.text(0, 1, "explicit", fontfamily="Missing font")
        with monkeypatch.context() as patch:
            patch.setattr(fontManager, "ttflist", [
                SimpleNamespace(name="DejaVu Sans"), SimpleNamespace(name="Arial"),
            ])
            bake_text_fonts(fig)
        assert generic.get_fontfamily() == ["DejaVu Sans", "ARIAL"]
        assert explicit.get_fontfamily() == ["Missing font"]


def test_no_installed_generic_candidate_warns_once_and_keeps_text(monkeypatch):
    with PlotStyle("science", rcparams={
        "font.sans-serif": ["Missing font", "sans-serif"],
    }):
        fig, ax = plt.subplots()
        generic = ax.text(0, 0, "generic", fontfamily="sans-serif")
        with monkeypatch.context() as patch:
            patch.setattr(fontManager, "ttflist", [])
            with pytest.warns(UserWarning, match="no installed font") as caught:
                bake_text_fonts(fig)
        assert len(caught) == 1
        assert generic.get_fontfamily() == ["sans-serif"]


@pytest.mark.parametrize("style", ["science", "science-serif"])
def test_baked_builtin_style_renders_without_missing_family_logs(style, caplog):
    with PlotStyle(style):
        fig, ax = plt.subplots()
        ax.set(xlabel="Distance", ylabel="Displacement")
        fig.canvas.draw()
        before = np.asarray(fig.canvas.buffer_rgba()).copy()
        finish_fig(fig)
        fig.canvas.draw()
        np.testing.assert_array_equal(np.asarray(fig.canvas.buffer_rgba()), before)
    with caplog.at_level(logging.WARNING, logger="matplotlib.font_manager"):
        fig.canvas.draw()
    assert not any("findfont" in record.getMessage() for record in caplog.records)


def test_font_failure_warns_once_and_leaves_artist(monkeypatch):
    fig, ax = plt.subplots()
    first = ax.text(0, 0, "first", fontfamily="sans-serif")
    second = ax.text(0, 1, "second", fontfamily="serif")
    def fail(*args):
        raise ValueError("font update failed")
    monkeypatch.setattr(first, "set_fontproperties", fail)
    monkeypatch.setattr(second, "set_fontproperties", fail)
    with pytest.warns(UserWarning, match="2 text object") as caught:
        bake_text_fonts(fig)
    assert len(caught) == 1
    assert first.get_fontfamily() == ["sans-serif"]
    assert second.get_fontfamily() == ["serif"]

def test_display_caps_and_closes_only_target(monkeypatch):
    target = plt.figure(dpi=600)
    other = plt.figure(dpi=500)
    calls = []
    monkeypatch.setattr(plt, "show", lambda **kw: calls.append(kw))
    finish_fig(target, show=True, block=False, close=True, bake_fonts=False, screen_dpi=150)
    assert calls == [{"block": False}]
    assert target.dpi == 150
    assert other.dpi == 500
    assert not plt.fignum_exists(target.number)
    assert plt.fignum_exists(other.number)


def test_failed_enter_can_be_reused_and_preserves_unrelated_changes(monkeypatch):
    style = PlotStyle("science", fontsize=18)
    original = mpl.rcParams["font.size"]
    build = style._build_final_rcparams
    with monkeypatch.context() as patch:
        patch.setattr(style, "_build_final_rcparams", lambda: {"unknown.key": 1})
        with pytest.raises(ValueError):
            with style:
                pass
    assert style._build_final_rcparams == build
    with style:
        mpl.rcParams["lines.dashed_pattern"] = [9, 3]
    assert mpl.rcParams["font.size"] == original
    assert mpl.rcParams["lines.dashed_pattern"] == [9, 3]


def test_annotations_colorbar_and_3d_text_are_preserved(tmp_path):
    with PlotStyle("science"):
        fig, ax = plt.subplots()
        note = ax.annotate("note", (0, 0), fontfamily="DejaVu Serif")
        artist = ax.imshow([[1, 2], [3, 4]])
        colorbar = fig.colorbar(artist, ax=ax)
        colorbar.set_label("values", family="DejaVu Serif")
        three = fig.add_axes([0.1, 0.1, 0.2, 0.2], projection="3d")
        text3d = three.text(0, 0, 0, "depth", family="DejaVu Serif")
        finish_fig(fig, tmp_path / "mixed.png")
        assert note.get_fontfamily() == ["DejaVu Serif"]
        assert text3d.get_fontfamily() == ["DejaVu Serif"]
        assert colorbar.ax.yaxis.label.get_fontfamily() == ["DejaVu Serif"]
        assert (tmp_path / "mixed.png").stat().st_size > 0
