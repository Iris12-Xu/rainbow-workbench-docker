"""Read the official G173-03 table and project irradiance onto wavelength nodes."""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
from zipfile import BadZipFile, ZipFile

import numpy as np


SOURCE = "https://www.nlr.gov/grid/solar-resource/spectra-am1.5"
ARCHIVE_URL = "https://www.nlr.gov/media/docs/libraries/grid/zip/astmg173.zip?sfvrsn=1ef05e45_5"
DIRECT_COLUMN = "Direct+circumsolar W*m-2*nm-1"
PUBLISHED_TABLE_SHA256 = "b48a6635ce398f7e0fa392150d68b5793ed7f2a65d9e2406bec7e6be9fb20954"


def _axis(values):
    axis = np.asarray(values, dtype=float)
    if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
            or axis[0] <= 0 or not np.all(np.diff(axis) > 0)):
        raise ValueError("波长须为至少两个严格递增的正有限数值（nm）")
    return axis


def _irradiance(wavelengths, values):
    irradiance = np.asarray(values, dtype=float)
    if irradiance.shape != wavelengths.shape or not np.all(np.isfinite(irradiance) & (irradiance >= 0.)):
        raise ValueError("辐照度须为与波长等长的非负有限数值")
    return irradiance


def read_g173(path):
    raw = path.read_bytes()
    if path.suffix.lower() == ".zip":
        try:
            with ZipFile(BytesIO(raw)) as archive:
                files = [entry for entry in archive.infolist() if entry.filename.lower() == "astmg173.csv"]
                if len(files) != 1 or files[0].file_size > 2_000_000:
                    raise ValueError("下载包应恰好包含一份 ASTMG173.csv")
                table = archive.read(files[0])
        except BadZipFile as exc:
            raise ValueError("G173-03 下载包损坏") from exc
    else:
        table = raw
    rows = csv.reader(StringIO(table.decode("utf-8-sig")))
    title, header = next(rows, []), [field.strip() for field in next(rows, [])]
    if (not title or not title[0].startswith("ASTM G173-03")
            or header.count("Wvlgth nm") != 1 or header.count(DIRECT_COLUMN) != 1):
        raise ValueError("需要 G173-03 表中的纳米波长和 Direct+circumsolar 辐照度列")
    wave_column = header.index("Wvlgth nm")
    direct_column = header.index(DIRECT_COLUMN)
    samples = []
    for line, row in enumerate(rows, 3):
        if not any(field.strip() for field in row):
            continue
        try:
            samples.append((float(row[wave_column]), float(row[direct_column])))
        except (IndexError, ValueError) as exc:
            raise ValueError(f"G173-03 表第 {line} 行不是有效数值") from exc
    if len(samples) < 2:
        raise ValueError("太阳光谱表没有足够的波长数据")
    wave, values = np.array(samples, dtype=float).T
    wave = _axis(wave)
    table_sha = sha256(table).hexdigest()
    return wave, _irradiance(wave, values), {
        "standard": "ASTM G173-03", "source_page": SOURCE, "source_archive_url": ARCHIVE_URL,
        "input_name": path.name, "input_sha256": sha256(raw).hexdigest(), "table_sha256": table_sha,
        "matches_published_table": table_sha == PUBLISHED_TABLE_SHA256,
        "column": DIRECT_COLUMN, "irradiance_unit": "W m^-2 nm^-1", "title": title[0],
    }


def irradiance_weights(nodes_nm, source_nm, source_irradiance):
    """Integrate source irradiance times piecewise-linear nodal response basis."""
    nodes, source = _axis(nodes_nm), _axis(source_nm)
    values = _irradiance(source, source_irradiance)
    if nodes[0] < source[0] or nodes[-1] > source[-1]:
        raise ValueError("参考光谱未覆盖模拟波段")
    grid = np.union1d(nodes, source[(source > nodes[0]) & (source < nodes[-1])])
    dx = np.diff(grid)
    left = np.searchsorted(nodes, grid[:-1], side="right") - 1
    width = nodes[left+1] - nodes[left]
    a = np.clip((grid[:-1] - nodes[left]) / width, 0., 1.)
    b = np.clip((grid[1:] - nodes[left]) / width, 0., 1.)
    e = np.interp(grid, source, values)
    total = float(np.sum(dx * (.5*e[:-1] + .5*e[1:])))
    if not np.isfinite(total) or total <= 0.:
        raise ValueError("模拟波段的积分辐照度必须为正有限数值")
    # Exact integral of two linear functions on each common interval.
    def segment(h0, h1):
        return (dx/6) * (e[:-1]*(2*h0+h1) + e[1:]*(h0+2*h1))

    raw = np.bincount(left, segment(1-a, 1-b), minlength=len(nodes))
    raw += np.bincount(left+1, segment(a, b), minlength=len(nodes))
    if not np.isclose(raw.sum(), total, atol=0., rtol=1e-12):
        raise FloatingPointError("投影权重未闭合至源辐照度积分")
    return raw/total, total
