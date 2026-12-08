"""兼容旧的圆盘采样导入路径。"""

from .raytrace.disk_sampling import (BATCH_SIZE, MAX_RAYS, METHODS, SAMPLING_RULE, SOBOL_BITS, _sobol_uint,
                                    check_ray_count, incident_batches, incident_rows, representative_ray_id, sample_disk)
