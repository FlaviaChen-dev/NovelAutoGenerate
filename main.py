"""小说自动生成入口（项目根目录）。

用法：
    python main.py                                      # 打开图形界面
    python main.py "记忆与身份的代价" -n 5 -f both -o output   # 命令行生成
    python main.py --help

- 不带参数（或 ``--gui``）打开简约风格图形界面；带参数走命令行。
- 参数解析、调用编排模块（``pipeline.generate_novel``）与报错话术都在
  ``novelautogenerate.cli``；出错只给一句人话，不甩 traceback。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 直接 `python main.py` 时也能找到 src 下的包（未安装本工程时）
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novelautogenerate.cli import main  # noqa: E402  (需先补上 src 路径再导入)

if __name__ == "__main__":
    raise SystemExit(main())