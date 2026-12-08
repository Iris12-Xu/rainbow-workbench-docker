"""只读加载单色或色散模拟输出，并按原始采样重放代表光线。"""

import json
from pathlib import Path

import numpy as np

from .conditions import check_index, check_order
from .output import branch_record, event_record
from .raytrace.disk_sampling import MAX_RAYS, SAMPLING_RULE, incident_rows, representative_ray_id
from .raytrace.sphere import incidence_frame, trace


def _contained_file(root, name):
    """拒绝绝对路径、父目录路径和指向运行目录外的链接。"""
    if not isinstance(name, (str, Path)):
        raise ValueError("运行清单的文件路径须为相对路径")
    relative = Path(name)
    if relative.root or relative.drive or ".." in relative.parts:
        raise ValueError(f"运行清单的文件路径须留在运行目录内：{name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"运行清单的文件路径须留在运行目录内：{name}")
    if not path.is_file():
        raise ValueError(f"运行目录缺少文件：{name}")
    return path


def _read_json(path):
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"不支持的模拟输出格式：{path.name}")
    return data


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for array in data.values():
        array.setflags(write=False)
    return data


class SceneData:
    """场景所用的物理数据和可选显示色。单色只有一个波长索引，值为 None。"""

    @classmethod
    def open(cls, root):
        root = Path(root).resolve()
        if not root.is_dir():
            raise ValueError(f"模拟运行目录不存在：{root}")
        summary = _read_json(_contained_file(root, "summary.json"))
        if summary.get("geometry", {}).get("type") != "sphere":
            raise ValueError("场景需要已完成的 sphere 或 spectrum 运行")
        try:
            max_order = summary["stop"]["max_order"]
            check_order(max_order)
            if "slices" in summary:
                entries = summary["slices"]
                wavelengths = tuple(float(entry["wavelength_nm"]) for entry in entries)
                indices = tuple(float(entry["refractive_index"]) for entry in entries)
                if (not wavelengths or not np.isfinite(wavelengths).all() or wavelengths[0] <= 0.
                        or not np.all(np.diff(wavelengths) > 0.)):
                    raise ValueError("波长清单必须为正数且严格递增")
                files = tuple(_contained_file(root, entry["far_field_file"]) for entry in entries)
            else:
                wavelengths, indices = (None,), (float(summary["refractive_index"]),)
                files = (_contained_file(root, "far_field.npz"),)
            for index in indices:
                check_index(index)
            direction = summary.get("incidence_direction")
            if direction is None:
                direction = summary["incidence_frame"]["k"]
            incidence_frame(direction)
        except (KeyError, TypeError) as exc:
            raise ValueError("运行摘要缺少有效的阶数、波长或入射信息") from exc

        scene = cls()
        scene.summary = summary
        scene.wavelengths_nm = wavelengths
        scene.orders = tuple(range(1, max_order + 1))
        scene.incidence_direction = tuple(map(float, direction))
        scene._indices = indices
        scene._files = files
        scene._cache = None
        scene._mono_rays = None
        scene._root = root
        scene._axes = None
        first = scene.fields(0)
        scene.rho_edges = first["rho_edges_deg"]
        scene.azimuth_edges = first["azimuth_edges_deg"]
        scene._axes = (scene.rho_edges, scene.azimuth_edges)
        scene.display_rgb = None
        if (root / "display_rgb.npz").exists():
            display = _read_npz(_contained_file(root, "display_rgb.npz"))
            scene._check_display(display)
            scene.display_rgb = display
        return scene

    def _wavelength_index(self, index):
        if (not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < len(self.wavelengths_nm)):
            raise IndexError(f"波长索引超出范围：{index}")
        return int(index)

    def _check_field(self, field, index):
        try:
            paths = ("external_reflection", "p0", *(f"p{p}" for p in self.orders))
            rho, phi = field["rho_edges_deg"], field["azimuth_edges_deg"]
            if not (np.array_equal(field["paths"], paths) and np.array_equal(field["channels"], ["S", "P"])):
                raise ValueError("远场文件的路径或偏振轴与摘要不一致")
            for edges, upper in ((rho, 180.), (phi, 360.)):
                if (edges.ndim != 1 or edges.size < 2 or edges[0] != 0. or edges[-1] != upper
                        or not np.all(np.diff(edges) > 0.)):
                    raise ValueError("远场角箱须严格递增并覆盖完整角域")
            if self._axes is not None and not all(np.array_equal(a, b) for a, b in zip((rho, phi), self._axes)):
                raise ValueError("各波长的远场角箱边界必须一致")
            num_paths, num_rho, num_phi = len(paths), len(rho) - 1, len(phi) - 1
            expected_shapes = {"power_sp": (num_paths, num_rho, num_phi, 2),
                               "axial_power_sp": (num_paths, num_rho, 2),
                               "radial_power_sp": (num_paths, num_rho, 2),
                               "path_power_sp": (num_paths, 2), "residual_power_sp": (2,),
                               "solid_angle_sr": (num_rho, num_phi)}
            for key, shape in expected_shapes.items():
                array = field[key]
                if array.shape != shape or not np.issubdtype(array.dtype, np.floating):
                    raise ValueError(f"远场字段 {key} 的维度或数据类型与角箱不符")
            if self.wavelengths_nm[index] is not None:
                if (field["wavelength_nm"].item() != self.wavelengths_nm[index]
                        or field["refractive_index"].item() != self._indices[index]):
                    raise ValueError("逐波长远场文件的波长或折射率与清单不一致")
        except (KeyError, TypeError) as exc:
            raise ValueError("远场文件缺少有效的角箱或功率字段") from exc

    def _check_display(self, display):
        try:
            by_order = (len(self.orders), len(self.rho_edges) - 1, 3)
            combined = by_order[1:]
            if not (np.array_equal(display["orders"], self.orders)
                    and np.array_equal(display["rho_edges_deg"], self.rho_edges)):
                raise ValueError("RGB 文件的虹级或虹角轴与远场不一致")
            for key, shape in (("srgb_by_order", by_order), ("xyz_by_order", by_order),
                               ("srgb_combined", combined), ("xyz_combined", combined)):
                if display[key].shape != shape or not np.isfinite(display[key]).all():
                    raise ValueError(f"RGB 字段 {key} 的维度或数值无效")
            exposure = display["exposure"].item()
            if not np.isfinite(exposure) or exposure < 0.:
                raise ValueError("RGB 曝光参数无效")
        except (KeyError, TypeError) as exc:
            raise ValueError("RGB 文件缺少有效的色彩字段") from exc

    def fields(self, wavelength_index):
        """返回指定波长的原始 NPZ 数组，只缓存最近访问的一片。"""
        index = self._wavelength_index(wavelength_index)
        if self._cache is None or self._cache[0] != index:
            field = _read_npz(self._files[index])
            self._check_field(field, index)
            self._cache = index, field
        return self._cache[1]

    def radial_sp(self, wavelength_index):
        """返回 [path, rho, S/P]，含加入轴上出射后的径向功率。"""
        return self.fields(wavelength_index)["radial_power_sp"]

    def replay_sampling(self):
        """读取可重放的原始入射向量和圆盘采样数。"""
        if "incidence_direction" not in self.summary:
            raise ValueError("旧运行缺少原始入射方向，请用原始参数重跑后再复算")
        sampling = self.summary.get("sampling", {})
        count = sampling.get("count")
        if (sampling.get("rule") != SAMPLING_RULE or sampling.get("seed") is not None
                or type(count) is not int or not 1 <= count <= MAX_RAYS):
            raise ValueError("运行缺少可复算的圆盘采样规则或光线数")
        return self.incidence_direction, count

    def _saved_ray(self, order):
        target = self.summary.get("representative_ray_ids", {}).get(f"p{order}")
        if target is None or not (self._root / "rays.json").exists():
            return None
        if self._mono_rays is None:
            data = _read_json(_contained_file(self._root, "rays.json"))
            try:
                self._mono_rays = {ray["ray_id"]: ray for ray in data["rays"]}
            except (KeyError, TypeError) as exc:
                raise ValueError("光路文件缺少有效的光线记录") from exc
        ray = self._mono_rays.get(target)
        if ray is None:
            return None
        events = ray["events"][:order + 2]
        if len(events) != order + 2 or any(e["sequence"] != pos for pos, e in enumerate(events)):
            raise ValueError("已保存的代表光路缺少指定虹级的界面事件")
        return {**ray, "events": events, "residual": {**events[-1]["reflected"], "status": "truncated_inside"}}

    def ray_events(self, wavelength_index, order):
        """读取或重放同批采样的代表光线，事件截至指定出射阶。"""
        index = self._wavelength_index(wavelength_index)
        if (not isinstance(order, (int, np.integer)) or isinstance(order, (bool, np.bool_))
                or order not in self.orders):
            raise ValueError(f"运行未保存第 {order} 级虹")
        order = int(order)
        if self.wavelengths_nm[index] is None:
            stored = self._saved_ray(order)
            if stored is not None:
                return stored
        direction, count = self.replay_sampling()
        m = self._indices[index]
        ray_id = representative_ray_id(m, order, count)
        area, phi, weights = incident_rows(np.array([ray_id]), count)
        events = list(trace(area, phi, m, direction=direction, max_order=order))
        return {"ray_id": ray_id, "impact_parameter_over_radius": float(np.sqrt(area[0])),
                "incident_azimuth_rad": float(phi[0]), "sample_weight": float(weights[0]),
                "events": [event_record(event, 0) for event in events],
                "residual": branch_record(events[-1].continuing, 0, "truncated_inside")}
