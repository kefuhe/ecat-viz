"""Independent style, CPT resource and import contracts."""
import io
import os
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
import numpy as np
import pytest

import ecat_viz as viz
from ecat_viz import cpt


def _run_isolated(code):
    env = dict(os.environ, PYTHONPATH=str(Path(viz.__file__).resolve().parents[1]),
               MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-c", code], check=True, env=env,
                   cwd=Path(sys.executable).parent)


def test_generic_import_never_loads_domain_packages():
    code = '''
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'csi', 'eqtools'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
import ecat_viz
from ecat_viz import PlotStyle, optimize_3d_plot, get_cmap
with PlotStyle('science'):
    get_cmap('cpt:precip3_16lev_change')
assert 'csi' not in sys.modules and 'eqtools' not in sys.modules
'''
    _run_isolated(code)


def test_explicit_local_path_and_rgb_default(tmp_path):
    path = tmp_path / 'example.cpt'
    path.write_text('0 0 0 0 1 255 255 255\n')
    cmap = viz.load_cpt(path)
    np.testing.assert_allclose(cmap([0.0, 1.0]), [[0, 0, 0, 1], [1, 1, 1, 1]])
    with pytest.raises(FileNotFoundError):
        cpt.get_cmap('unknown_resource.cpt')


def test_color_objects_and_names_do_not_register():
    before = set(mpl.colormaps)
    cmap = mpl.colormaps['viridis']
    assert viz.get_cmap(cmap) is cmap
    assert viz.get_cmap('viridis', samples=8).N == 8
    viz.get_cmap('cpt:precip3_16lev_change')
    assert set(mpl.colormaps) == before


@pytest.mark.parametrize('kwargs', [{'kind': 'bad'}, {'samples': -1}, {'samples': True}])
def test_friendly_cpt_errors(kwargs):
    with pytest.raises(ValueError):
        viz.get_cmap('cpt:gray', **kwargs)


def test_cpt_rgb_names_and_hsv_streams():
    np.testing.assert_allclose(viz.get_cmap('cpt:gray')([0.0, 1.0]),
                               [[0, 0, 0, 1], [1, 1, 1, 1]])
    text = io.StringIO('# COLOR_MODEL = HSV\n0 0 1 1 1 120 1 1\n')
    cmap = cpt.gmtColormap_openfile(text, name='hsv')
    np.testing.assert_allclose(cmap([0.0, 1.0]), [[1, 0, 0, 1], [0, 1, 0, 1]])


def test_all_bundled_cpts_open():
    names = viz.list_cmaps()
    assert len(names) == 84
    assert {'GMT_rainbow', 'GMT_sealand', 'GMT_topo'} <= set(names)
    for name in names:
        cmap = viz.get_cmap('cpt:' + name)
        assert np.isfinite(cmap(np.linspace(0, 1, 257))).all(), name


def test_refresh_restores_builtin_and_custom_styles_without_resetting_state(tmp_path):
    style = tmp_path / 'audit_custom.mplstyle'
    style.write_text('axes.linewidth: 1.5\n', encoding='utf-8')
    code = f'''
import matplotlib as mpl
import matplotlib.pyplot as plt
import ecat_viz as viz
viz.list_presets()
viz.register_style_directory({str(tmp_path)!r})
viz.register_preset('audit_custom', mplstyles=['audit_custom'],
                    rcparams={{'axes.grid': True}}, description='keep override')
viz.register_column_width('audit_width', 4.2)
# Resolve Matplotlib's lazy backend before snapshotting plain rcParams values.
# Otherwise dict(rcParams) resolves a sentinel during the comparison itself.
mpl.get_backend()
saved = mpl.rcParams.copy()
plt.style.reload_library()
assert 'eqtools-minimal' not in plt.style.library
viz.update_style_library()
assert 'eqtools-minimal' in plt.style.library
assert plt.style.library['audit_custom']['axes.linewidth'] == 1.5
assert viz.list_presets()['audit_custom'] == 'keep override'
assert viz.list_column_widths()['audit_width'] == 4.2
assert dict(mpl.rcParams) == dict(saved)
with viz.PlotStyle('audit_custom'):
    assert mpl.rcParams['axes.linewidth'] == 1.5
    assert mpl.rcParams['axes.grid']
assert dict(mpl.rcParams) == dict(saved)
'''
    _run_isolated(code)
