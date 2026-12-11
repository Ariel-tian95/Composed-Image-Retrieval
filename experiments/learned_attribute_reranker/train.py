"""在已生成缓存上训练属性状态转移重排序器。"""

from __future__ import annotations

import argparse
import json

from .data_interface import resolve_config_path
from .training import train_from_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="外部 JSON 配置")
    parser.add_argument("--resume", default=None, help="可选的 last.pt 断点")
    args = parser.parse_args()
    result = train_from_config_path(
        resolve_config_path(args.config), resume_from=args.resume
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
