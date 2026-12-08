"""兼容旧的球滴远场导入路径。"""

from .observables.far_field import MAX_ANGULAR_GRID_BYTES, _angular_bins, collect, run
from .output import branch_record as _branch_record
from .output import event_record as _event_record
from .raytrace.disk_sampling import (BATCH_SIZE, MAX_RAYS, SAMPLING_RULE, check_ray_count, incident_batches,
                                    incident_rows, representative_ray_id)
