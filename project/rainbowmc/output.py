"""为运行结果写入 JSON、CSV，并序列化功率和光路记录。"""

import csv
import json

import numpy as np


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_summary(output, data):
    """先完整写入临时文件，再发布本次运行的完成标记。"""
    temporary = output / "summary.json.tmp"
    write_json(temporary, data)
    temporary.rename(output / "summary.json")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def branch_record(branch, row, status):
    direction = branch.direction[row]
    power = branch.power_sp[row]
    return {
        "status": status,
        "direction": direction.tolist() if np.isfinite(direction).all() else None,
        "power": float(power.sum()), "power_sp": power.tolist(),
    }


def event_record(event, row):
    entry = event.order is None
    tir = bool(event.tir[row])
    reflected_status = "external_reflection" if entry else "internal_reflection"
    transmitted_status = "entered" if entry else "exited"
    return {
        "sequence": event.sequence,
        "kind": "entry" if entry else "internal_interface",
        "internal_reflections_before": 0 if entry else event.order,
        "point": event.point[row].tolist(),
        "outward_normal": event.outward_normal[row].tolist(),
        "s_axis": event.s_axis[row].tolist(),
        "total_internal_reflection": tir,
        "incoming": branch_record(event.incoming, row, "incident" if entry else "inside"),
        "reflected": branch_record(event.reflected, row, reflected_status),
        "transmitted": branch_record(event.transmitted, row, "no_transmission" if tir else transmitted_status),
    }
