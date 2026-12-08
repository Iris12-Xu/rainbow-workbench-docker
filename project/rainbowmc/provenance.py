"""实验报告中的源码版本。"""

from hashlib import sha256
from pathlib import Path
import subprocess


def source_revision():
    root = Path(__file__).resolve().parents[1]
    if not (root/".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None



def source_hashes(*paths):
    """登记实际参与实验的项目源码，使用仓库相对路径作为报告键。"""
    root = Path(__file__).resolve().parents[1]
    files = (Path(path).resolve() for path in paths)
    return {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files}
