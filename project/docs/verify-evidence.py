"""校验论文配套数据、图件和本地链接。"""

from hashlib import file_digest
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("paper-draft.md", "paper-radius-inversion.md", "results-index.md", "stage08-wave.md", "stage09-inverse.md")


def main():
    docs = ROOT / "docs"
    manifest = json.loads((docs / "evidence-manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("未知的论文证据清单版本")
    for relative, expected in manifest["assets"].items():
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"缺失文件或文件大小不一致：{relative}")
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"SHA-256 不匹配：{relative}")

    for document in DOCUMENTS:
        text = (docs / document).read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^()]+)\)", text):
            relative = link.split("#", 1)[0]
            if not relative or "://" in relative:
                continue
            target = (docs / relative).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                raise ValueError(f"{document}：无效的本地链接 {relative}")
            if target.is_relative_to(docs / "evidence"):
                if target.relative_to(ROOT).as_posix() not in manifest["assets"]:
                    raise ValueError(f"{document}：证据未登记 {relative}")
    print(f"已验证 {len(manifest['assets'])} 份配套证据和 {len(DOCUMENTS)} 份文档的本地链接")


if __name__ == "__main__":
    main()
