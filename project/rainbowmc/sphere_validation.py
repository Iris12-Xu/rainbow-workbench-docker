"""兼容旧的球滴理论验证导入路径。"""

import sys

from .experiments import sphere_validation

# 旧入口和 CLI 共用工况及验收配置。
sys.modules[__name__] = sphere_validation
