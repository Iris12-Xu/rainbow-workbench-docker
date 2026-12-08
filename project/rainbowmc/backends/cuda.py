"""CUDA 子午面后端的动态库接口及 GPU 环境探测。"""

import csv
from ctypes import CDLL, POINTER, byref, c_char_p, c_double, c_int, c_int32, c_uint8, c_void_p
import importlib.util
import shutil
import subprocess

import numpy as np

from .meridional import buffers


class CudaTrace:
    def __init__(self, library, precision, n, max_order):
        if type(n) is not int or not 1 <= n <= 2**31-1 or type(max_order) is not int or not 0 <= max_order <= 256:
            raise ValueError("CUDA 需要有效的光线数及 0–256 级内反射")
        if type(precision) is not int or precision not in (32, 64):
            raise ValueError("CUDA 精度须为 32 或 64 位")
        self.sample_shape = (3, n)
        real, integer, byte = POINTER(c_double), POINTER(c_int32), POINTER(c_uint8)
        self.library = CDLL(str(library.resolve()))
        self.library.hpc_create.argtypes = [POINTER(c_void_p), c_int, c_int, c_int]
        self.library.hpc_create.restype = c_int
        self.library.hpc_run.argtypes = [c_void_p, real, real, real, integer, byte, real]
        self.library.hpc_run.restype = c_int
        self.library.hpc_destroy.argtypes = [c_void_p]
        self.library.hpc_destroy.restype = None
        self.library.hpc_error.argtypes = [c_int]
        self.library.hpc_error.restype = c_char_p
        self.buffers = buffers(n, max_order)
        self.device_bytes = sum(arr.nbytes for arr in self.buffers)+8*(3*n+6)
        self.context = c_void_p()
        self._check(self.library.hpc_create(byref(self.context), n, max_order, precision))

    def _check(self, status):
        if status:
            description = self.library.hpc_error(status).decode()
            raise RuntimeError(f"CUDA 运行失败 ({status}) {description}")

    def run(self, samples, params):
        if not self.context:
            raise RuntimeError("CUDA 追迹器已关闭")
        for array, shape in ((samples, self.sample_shape), (params, (6,))):
            if (not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != np.float64
                    or not array.flags.c_contiguous or not array.flags.aligned):
                raise ValueError(f"CUDA 输入须为形状 {shape} 的连续、对齐 float64 数组")
        power, bins, hits = self.buffers
        real = POINTER(c_double)
        timing = (c_double*3)()
        self._check(self.library.hpc_run(self.context, samples.ctypes.data_as(real), params.ctypes.data_as(real),
                                        power.ctypes.data_as(real), bins.ctypes.data_as(POINTER(c_int32)),
                                        hits.ctypes.data_as(POINTER(c_uint8)), timing))
        return tuple(timing)

    prime = run

    def close(self):
        if self.context:
            self.library.hpc_destroy(self.context)
            self.context = c_void_p()


def gpu_environment():
    command = shutil.which("nvidia-smi")
    drivers = []
    if command:
        try:
            process = subprocess.run([command, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                                     check=True, capture_output=True, text=True, encoding="utf-8", timeout=8)
            drivers = [{"name": name.strip(), "driver": driver.strip(), "mib": memory.strip()}
                       for name, driver, memory in csv.reader(process.stdout.splitlines())]
        except (OSError, subprocess.SubprocessError, ValueError):
            drivers = []
    libraries = {name: importlib.util.find_spec(name) is not None for name in ("cupy", "torch", "numba", "pyopencl")}
    return {"detected": drivers, "python_backends_present": libraries,
            "cuda_compiler_present": shutil.which("nvcc") is not None, "ray_kernel_benchmark_performed": False}
