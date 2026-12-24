import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm
import numpy as np
import pytest

from ecat_viz import (
    plot_dataarray,
    plot_geotiff,
    plot_netcdf_grid,
    plot_raster,
    raster_limits,
)


def test_raster_limits_can_use_symmetric_robust_range():
    values = np.array([-1.0, 0.0, 1.0, 100.0])

    vmin, vmax = raster_limits(values, symmetric=True, percentile=75.0)

    assert vmin == pytest.approx(-vmax)
    assert vmax < 100.0


def test_plot_raster_saves_and_returns_artist(tmp_path):
    data = np.array([[-1.0, 0.0], [0.5, 1.0]])
    output = tmp_path / "raster.png"

    fig, ax, artist = plot_raster(
        data,
        symmetric=True,
        colorbar_label="LOS displacement (m)",
        title="quicklook",
        save=output,
        show=False,
    )

    assert output.exists()
    assert artist.get_clim()[0] == pytest.approx(-artist.get_clim()[1])
    assert ax.get_title() == "quicklook"
    assert fig is ax.figure
    plt.close(fig)


def test_plot_raster_rejects_ambiguous_boolean_save():
    with pytest.raises(ValueError, match="file path"):
        plot_raster(np.ones((2, 2)), save=True)


def test_plot_raster_requires_x_y_together():
    with pytest.raises(ValueError, match="supplied together"):
        plot_raster(np.ones((2, 2)), x=[0.0, 1.0])


def test_plot_raster_accepts_norm_without_automatic_limits():
    norm = CenteredNorm(vcenter=0.0)

    fig, _, artist = plot_raster(
        np.array([[-2.0, 0.0], [1.0, 3.0]]),
        norm=norm,
        colorbar=False,
        show=False,
    )

    assert artist.norm is norm
    plt.close(fig)


def test_plot_raster_rejects_norm_with_competing_scale_controls():
    with pytest.raises(ValueError, match="norm owns raster color scaling"):
        plot_raster(
            np.ones((2, 2)),
            norm=CenteredNorm(),
            symmetric=True,
            colorbar=False,
        )


def test_plot_dataarray_uses_lon_lat_coordinates():
    xr = pytest.importorskip("xarray")
    da = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("lat", "lon"),
        coords={"lat": [30.0, 31.0], "lon": [100.0, 101.0, 102.0]},
    )

    fig, ax, artist = plot_dataarray(da, colorbar=False, show=False)

    assert ax.get_xlabel() == "lon"
    assert ax.get_ylabel() == "lat"
    assert artist.get_array().shape == (2, 3)
    plt.close(fig)


def test_plot_netcdf_grid_reads_single_variable(tmp_path):
    xr = pytest.importorskip("xarray")
    da = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=("lat", "lon"),
        coords={"lat": [1.0, 2.0], "lon": [10.0, 11.0]},
        name="los",
    )
    path = tmp_path / "grid.nc"
    try:
        da.to_dataset().to_netcdf(path)
    except Exception as exc:
        pytest.skip(f"xarray NetCDF writer unavailable: {exc}")

    fig, ax, artist = plot_netcdf_grid(path, colorbar=False, show=False)

    assert ax.get_title() == "los"
    assert artist.get_array().shape == (2, 2)
    plt.close(fig)


def test_plot_netcdf_grid_requires_variable_for_multiple_data_vars(tmp_path):
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {
            "east": (("lat", "lon"), np.ones((2, 2))),
            "north": (("lat", "lon"), np.zeros((2, 2))),
        },
        coords={"lat": [1.0, 2.0], "lon": [10.0, 11.0]},
    )
    path = tmp_path / "multi.nc"
    try:
        ds.to_netcdf(path)
    except Exception as exc:
        pytest.skip(f"xarray NetCDF writer unavailable: {exc}")

    with pytest.raises(ValueError, match="multiple data variables"):
        plot_netcdf_grid(path, colorbar=False, show=False)


def test_plot_geotiff_reads_raster_bounds(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "grid.tif"
    transform = from_origin(100.0, 30.0, 0.1, 0.2)
    data = np.array([[1.0, 2.0, 3.0], [4.0, np.nan, 6.0]], dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        transform=transform,
        crs="EPSG:4326",
        nodata=np.nan,
    ) as dst:
        dst.write(data, 1)

    fig, ax, artist = plot_geotiff(path, colorbar=False, show=False)

    assert ax.get_title() == "grid"
    assert artist.get_extent() == pytest.approx([100.0, 100.3, 29.6, 30.0])
    plt.close(fig)


def test_plot_geotiff_geo_axis_formats_lon_lat_and_limits_ticks(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "geo_grid.tif"
    transform = from_origin(100.0, 30.0, 0.1, 0.2)
    data = np.array([[1.0, 2.0, 3.0], [4.0, np.nan, 6.0]], dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        transform=transform,
        crs="EPSG:4326",
        nodata=np.nan,
    ) as dst:
        dst.write(data, 1)

    fig, ax, _ = plot_geotiff(
        path,
        axis="geo",
        axis_max_major_ticks=4,
        colorbar_max_major_ticks=3,
        colorbar_label="LOS displacement (m)",
        tickfontsize=7,
        labelfontsize=8,
        show=False,
    )
    fig.canvas.draw()
    colorbar_ax = [candidate for candidate in fig.axes if candidate is not ax][0]

    assert ax.get_xlim() == pytest.approx((100.0, 100.3))
    assert ax.get_ylim() == pytest.approx((29.6, 30.0))
    assert ax.get_xlabel() == "Longitude"
    assert ax.get_ylabel() == "Latitude"
    assert any("E" in label.get_text() for label in ax.get_xticklabels())
    assert any("N" in label.get_text() for label in ax.get_yticklabels())
    assert len(ax.get_xticks()) <= 4
    assert len(ax.get_yticks()) <= 4
    assert len(colorbar_ax.get_yticks()) <= 3
    assert colorbar_ax.yaxis.label.get_text() == "LOS displacement (m)"
    plt.close(fig)


def test_plot_geotiff_geo_axis_warns_for_index_like_metadata(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.errors import NotGeoreferencedWarning

    path = tmp_path / "index_grid.tif"
    data = np.ones((2, 3), dtype="float32")
    with pytest.warns(NotGeoreferencedWarning):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype="float32",
        ) as dst:
            dst.write(data, 1)

    with pytest.warns(UserWarning, match="limited georeferencing"):
        fig, ax, _ = plot_geotiff(path, axis="geo", colorbar=False, show=False)

    plt.close(fig)


def test_plot_geotiff_geo_axis_warns_for_projected_crs(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "projected_grid.tif"
    data = np.ones((2, 3), dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        transform=from_origin(500000.0, 3000000.0, 30.0, 30.0),
        crs="EPSG:32648",
    ) as dst:
        dst.write(data, 1)

    with pytest.warns(UserWarning, match="projected CRS"):
        fig, _, _ = plot_geotiff(path, axis="geo", colorbar=False, show=False)

    plt.close(fig)
