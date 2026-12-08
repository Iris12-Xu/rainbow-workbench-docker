"""在阶段 04 的固定圆盘样本上比较球滴正演后端。"""

from .backends.cuda import CudaTrace
from .experiments.hpc import CASES, CLOSURE_CAP, CONE_CAP, RADIAL_CAP, _score, configure, execute, main, run


if __name__ == "__main__":
    main()
