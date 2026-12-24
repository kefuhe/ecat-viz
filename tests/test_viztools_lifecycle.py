import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from ecat_viz import (
    DegreeFormatter,
    PlotStyle,
    cap_interactive_dpi,
    finish_fig,
    set_degree_formatter,
    show_fig,
    sci_plot_style,
)


def test_plotstyle_context_restores_rcparams_after_success_and_error():
    original = mpl.rcParams["font.size"]

    with PlotStyle("science", fontsize=13):
        assert mpl.rcParams["font.size"] == 13
    assert mpl.rcParams["font.size"] == original

    with pytest.raises(RuntimeError, match="stop"):
        with PlotStyle("science", fontsize=14):
            raise RuntimeError("stop")
    assert mpl.rcParams["font.size"] == original


def test_plotstyle_nested_context_restores_each_layer():
    original = mpl.rcParams["font.size"]

    with PlotStyle("science", fontsize=11):
        assert mpl.rcParams["font.size"] == 11
        with PlotStyle("science", fontsize=15):
            assert mpl.rcParams["font.size"] == 15
        assert mpl.rcParams["font.size"] == 11

    assert mpl.rcParams["font.size"] == original


def test_degree_formatter_uses_distinct_axis_instances():
    fig, ax = plt.subplots()

    set_degree_formatter(ax)

    assert isinstance(ax.xaxis.get_major_formatter(), DegreeFormatter)
    assert isinstance(ax.yaxis.get_major_formatter(), DegreeFormatter)
    assert ax.xaxis.get_major_formatter() is not ax.yaxis.get_major_formatter()
    plt.close(fig)


def test_font_presets_and_color_overlay_have_stable_responsibilities():
    science = PlotStyle("science")._build_final_rcparams()
    serif = PlotStyle("science-serif")._build_final_rcparams()
    colored = PlotStyle(["science", "colors-bright"])._build_final_rcparams()

    assert list(science["font.family"]) == ["sans-serif"]
    assert science["mathtext.fontset"] == "stixsans"
    assert list(serif["font.family"]) == ["serif"]
    assert serif["mathtext.fontset"] == "stix"
    for key in ("font.family", "font.sans-serif", "mathtext.fontset"):
        assert colored[key] == science[key]


def test_explicit_rcparams_have_final_priority():
    final = PlotStyle(
        "science",
        fontsize=8,
        rcparams={"font.size": 12, "axes.titlesize": 13},
    )._build_final_rcparams()

    assert final["font.size"] == 12
    assert final["axes.titlesize"] == 13


@pytest.mark.parametrize("base_size", [None, 9])
@pytest.mark.parametrize("option, keys", [
    ("tick_fontsize", ("xtick.labelsize", "ytick.labelsize")),
    ("legend_fontsize", ("legend.fontsize",)),
    ("title_fontsize", ("figure.titlesize",)),
])
def test_component_font_override_is_independent_and_restores_context(base_size, option, keys):
    base = {} if base_size is None else {"fontsize": base_size}
    expected = PlotStyle("science", **base)._build_final_rcparams()
    font_keys = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
                 "legend.fontsize", "figure.titlesize")
    before = {key: mpl.rcParams[key] for key in font_keys}
    with PlotStyle("science", **base, **{option: 13}):
        for key in font_keys:
            assert mpl.rcParams[key] == (13 if key in keys else expected[key])
    assert {key: mpl.rcParams[key] for key in font_keys} == before


def test_explicit_rcparams_override_component_font_sizes():
    with PlotStyle("science", tick_fontsize=12, legend_fontsize=13, title_fontsize=14,
                   rcparams={"xtick.labelsize": 5, "legend.fontsize": 6, "figure.titlesize": 7}):
        assert mpl.rcParams["xtick.labelsize"] == 5
        assert mpl.rcParams["ytick.labelsize"] == 12
        assert mpl.rcParams["legend.fontsize"] == 6
        assert mpl.rcParams["figure.titlesize"] == 7


def test_legacy_style_wrapper_preserves_science_mapping():
    expected = PlotStyle("science", fontsize=9)._build_final_rcparams()
    actual = sci_plot_style(
        style=["science", "no-latex"],
        fontsize=9,
    )._build_final_rcparams()

    assert actual == expected


def test_plotstyle_dpi_controls_savefig_not_figure_dpi():
    figure_dpi = mpl.rcParams["figure.dpi"]

    with PlotStyle("science", dpi=600):
        assert mpl.rcParams["savefig.dpi"] == 600
        assert mpl.rcParams["figure.dpi"] == figure_dpi


def test_plotstyle_figure_dpi_is_explicit_preview_control():
    with PlotStyle("science", figure_dpi=175):
        assert mpl.rcParams["figure.dpi"] == 175


def test_cap_interactive_dpi_only_lowers_high_dpi():
    fig = plt.figure(dpi=600)

    cap_interactive_dpi(fig, max_dpi=200, redraw=False)

    assert fig.get_dpi() == 200

    cap_interactive_dpi(fig, max_dpi=300, redraw=False)

    assert fig.get_dpi() == 200
    plt.close(fig)


def test_show_fig_caps_dpi_before_show(monkeypatch):
    fig = plt.figure(dpi=600)
    calls = []

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: calls.append((args, kwargs)))

    show_fig(fig, max_dpi=150, block=False)

    assert fig.get_dpi() == 150
    assert calls == [((), {"block": False})]
    plt.close(fig)


def test_finish_fig_saves_with_output_dpi_and_caps_screen_dpi(tmp_path, monkeypatch):
    fig, ax = plt.subplots(dpi=600)
    ax.plot([0, 1], [0, 1])
    calls = []

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: calls.append((args, kwargs)))

    out = tmp_path / "figure.png"
    returned = finish_fig(
        fig,
        out,
        show=True,
        dpi=600,
        screen_dpi=180,
        block=False,
    )

    assert returned is fig
    assert out.exists()
    assert fig.get_dpi() == 180
    assert calls == [((), {"block": False})]
    assert plt.fignum_exists(fig.number)
    plt.close(fig)


def test_finish_fig_can_close_after_save(tmp_path):
    fig = plt.figure()
    num = fig.number

    finish_fig(fig, tmp_path / "closed.png", close=True)

    assert not plt.fignum_exists(num)
