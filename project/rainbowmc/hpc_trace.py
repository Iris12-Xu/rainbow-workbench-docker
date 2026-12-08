"""兼容旧的球滴 CPU 后端导入路径。"""

from .backends.meridional import CpuTrace, buffers, parameters
from .backends.meridional import aggregate as _aggregate
