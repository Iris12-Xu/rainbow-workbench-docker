"""阶段 07 的滴群和观察者工况，长度单位为米。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DropletLayer:
    z_m: float
    pitch_m: float
    bounds_xy_m: tuple[float, float, float, float]
    ellipse_center_and_radii_m: tuple[float, float, float, float]
    patches_xy_and_widths_m: tuple[tuple[float, float, float, float], ...]
    base_radius_m: float
    patch_radius_increment_m: float
    base_drop_count: int = 1
    patch_extra_drops: int = 0


@dataclass(frozen=True)
class ObserverSceneCase:
    foreground: DropletLayer
    background: DropletLayer
    camera_positions_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    camera_pitch_deg: float
    camera_fov_deg: tuple[float, float]
    aperture_radius_m: float


DEFAULT_CASE = ObserverSceneCase(
    foreground=DropletLayer(
        z_m=25.,
        pitch_m=.125,
        bounds_xy_m=(-31., 31., 0., 33.),
        ellipse_center_and_radii_m=(-1., 10., 31., 27.),
        patches_xy_and_widths_m=((-13., 16., 12., 11.), (14., 24., 11., 8.)),
        base_radius_m=.00045,
        patch_radius_increment_m=.00016,
        base_drop_count=2,
        patch_extra_drops=6,
    ),
    background=DropletLayer(
        z_m=30.,
        pitch_m=.25,
        bounds_xy_m=(-21., 18., 7., 35.),
        ellipse_center_and_radii_m=(-2., 20., 19., 16.),
        patches_xy_and_widths_m=((-4., 21., 10., 8.),),
        base_radius_m=.00039,
        patch_radius_increment_m=.00007,
    ),
    camera_positions_m=((0., 1.6, 0.), (8., 1.6, 4.)),
    camera_pitch_deg=27.,
    camera_fov_deg=(98., 62.),
    aperture_radius_m=.004,
)
