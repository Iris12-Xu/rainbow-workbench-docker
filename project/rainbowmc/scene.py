"""按单次散射和小瞳孔近似累加有限三维滴群的观察功率。"""

from dataclasses import dataclass

import numpy as np

from .observables.angular import annulus_solid_angle


@dataclass(frozen=True)
class Camera:
    position_m: tuple
    forward: tuple
    up: tuple
    fov_deg: tuple
    shape: tuple


@dataclass(frozen=True)
class Capture:
    spectral_power_w: np.ndarray
    visible: np.ndarray
    in_front: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    rho_deg: np.ndarray
    distance_m: np.ndarray
    pupil_cosine: np.ndarray
    aperture_half_angle_deg: np.ndarray


def _vector(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("位置和方向须为有限的三维向量")
    return vector


def _direction(value):
    vector = _vector(value)
    scale = np.abs(vector).max()
    if scale == 0.:
        raise ValueError("方向不可为零向量")
    scaled = vector/scale
    return scaled/np.linalg.norm(scaled)


def image_shape(shape):
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError("相机行列数须为正整数")
    return tuple(shape)


def _camera_frame(camera):
    direction = _direction(camera.forward)
    requested_up = _direction(camera.up)
    cross = np.cross(requested_up, direction)
    if np.linalg.norm(cross) <= 32*np.finfo(float).eps:
        raise ValueError("相机的朝向和上方须给出独立方向")
    right = _direction(cross)
    up = np.cross(direction, right)
    fov = np.asarray(camera.fov_deg, dtype=float)
    if fov.shape != (2,) or not np.all((fov > 0.) & (fov < 180.)):
        raise ValueError("相机水平与垂直视场须在 (0°, 180°)")
    extent = np.tan(np.deg2rad(fov)/2.)
    if np.any(extent == 0.):
        raise ValueError("相机视场小于浮点分辨率")
    return np.array([right, up, direction]), extent


def capture(drops, camera, *, sun_direction, aperture_m2, rho_edges_deg, radial_power, irradiance_w_m2,
            out=None):
    """累加 [波长节点, 路径, 行, 列] 接收功率，单位 W。

    drops 的列是三维位置、半径与对应滴数权重。径向响应是每箱占入射圆盘
    功率的总份额。辐照度是每个波长节点的积分权重，单位 W/m²。
    out 可提供连续、可写的 float64 输出缓冲区。
    """
    droplets = np.asarray(drops, dtype=float)
    if (droplets.ndim != 2 or droplets.shape[1] != 5 or not np.isfinite(droplets).all()
            or np.any(droplets[:, 3] <= 0.) or np.any(droplets[:, 4] < 0.)):
        raise ValueError("液滴须给出有限的三维位置、正半径与非负滴数")
    area = float(aperture_m2)
    if not np.isfinite(area) or area < 0.:
        raise ValueError("入瞳面积须为非负有限数值（m²）")
    solid_angle = annulus_solid_angle(rho_edges_deg)
    spectra = np.asarray(radial_power, dtype=float)
    irradiance = np.asarray(irradiance_w_m2, dtype=float)
    if (spectra.ndim != 3 or not spectra.shape[0] or not spectra.shape[1] or spectra.shape[-1] != len(solid_angle)
            or not np.isfinite(spectra).all() or np.any(spectra < 0.) or np.any(spectra.sum(axis=(1, 2)) > 1.+1e-12)
            or irradiance.shape != (spectra.shape[0],) or not np.isfinite(irradiance).all() or np.any(irradiance < 0.)):
        raise ValueError("需要非负的每波长径向箱功率与积分辐照度，每波长功率份额总和至多为 1")

    height, width = image_shape(camera.shape)
    shape = (*spectra.shape[:2], height, width)
    if out is None:
        out = np.empty(shape)
    elif (not isinstance(out, np.ndarray) or out.shape != shape or out.dtype != np.float64
          or not out.flags.c_contiguous or not out.flags.writeable):
        raise ValueError("场景输出缓冲区须为形状匹配、连续可写的 float64 数组")
    elif np.may_share_memory(out, spectra) or np.may_share_memory(out, irradiance):
        raise ValueError("场景输出缓冲区须独立于光谱输入")
    frame, extent = _camera_frame(camera)
    sun = _direction(sun_direction)
    displacement = droplets[:, :3]-_vector(camera.position_m)
    distance = np.linalg.norm(displacement, axis=1)
    if not (np.isfinite(distance) & (distance > droplets[:, 3])).all():
        raise ValueError("观察者须处在所有液滴以外且距离有限")
    sight = displacement/distance[:, None]
    rho = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(sight, sun), axis=1), sight @ sun))
    local = sight @ frame.T
    front = local[:, 2] > 0.
    with np.errstate(over="ignore"):
        projected = np.divide(local[:, :2], local[:, 2, None], out=np.zeros_like(local[:, :2]), where=front[:, None])
        u, v = np.clip(projected/extent, -2., 2.).T
    col_position, row_position = (u+1.)*width/2., (1.-v)*height/2.
    # 角度转为切平面坐标时，落在边界上的点可能向任一侧舍入。
    for position, size in ((col_position, width), (row_position, height)):
        nearest = np.rint(position)
        tie = abs(position-nearest) <= 8*np.finfo(float).eps*size
        position[tie] = nearest[tie]
    visible = front & (col_position >= 0.) & (col_position < width) & (row_position >= 0.) & (row_position < height)
    rows = np.full(len(droplets), -1, dtype=np.int64)
    columns = np.full_like(rows, -1)
    rows[visible] = row_position[visible].astype(np.int64)
    columns[visible] = col_position[visible].astype(np.int64)
    pixels = rows[visible]*width+columns[visible]
    pupil_cosine = np.maximum(0., local[:, 2])
    half_angle = np.rad2deg(np.arctan2(np.sqrt(area/np.pi), distance))

    bins = np.minimum(len(solid_angle)-1, np.searchsorted(rho_edges_deg, rho[visible], side="right")-1)
    # πa² 为滴的入射横截面，A cosγ/d² 为从该滴看到的小入瞳立体角。
    pupil_solid_angle = (np.sqrt(area)/distance[visible])**2*pupil_cosine[visible]
    cross_section = np.pi*droplets[visible, 3]**2*droplets[visible, 4]
    path_total = spectra.sum(axis=-1)
    for wavelength in range(spectra.shape[0]):
        for path in range(spectra.shape[1]):
            share = pupil_solid_angle*spectra[wavelength, path, bins]/solid_angle[bins]
            if np.any(share > (1.+1e-12)*path_total[wavelength, path]):
                raise ValueError("小入瞳近似超出适用范围，估算的接收份额大于出射功率")
            contribution = cross_section*irradiance[wavelength]*share
            out[wavelength, path] = np.bincount(pixels, weights=contribution,
                                              minlength=height*width).reshape(height, width)
    if not np.isfinite(out).all():
        raise FloatingPointError("场景绝对功率超出有限数值范围")
    return Capture(out, visible, front, rows, columns, rho, distance, pupil_cosine, half_angle)
