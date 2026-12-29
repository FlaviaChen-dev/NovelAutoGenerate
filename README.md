# NovelAutoGenerate

小说自动生成程序：先由 LLM 规划全书大纲，再逐章扩写正文，最后整体导出成稿。

## 目录结构

```
.
├─ docs/                         # 项目介绍与开发文档
│  ├─ 项目介绍.md
│  └─ 开发文档.md
├─ src/
│  └─ novelautogenerate/         # 主包（uv_build 只打包这里）
│     ├─ __init__.py             # 导出的公开 API
│     ├─ __main__.py             # python -m novelautogenerate
│     ├─ cli.py                  # 命令行入口 main()：无参数开界面，带参数走命令行
│     ├─ config.py               # 写作侧配置：读 LLM_WRITER_* 环境变量，构造本地写作客户端
│     ├─ entry.py                # 入口层共用：输入校验（build_request）与一句人话报错（describe_error）
│     ├─ env.py                  # .env 自动加载：启动时向上找最近的 .env 写入环境变量
│     ├─ exporter.py             # 导出模块（Markdown / Word，python-docx 延迟导入）
│     ├─ gui.py                  # 图形界面（customtkinter 简约风格，launch_gui）
│     ├─ llm_client.py           # LLM 客户端（chat / chat_json，重试与 JSON 清洗）
│     ├─ pipeline.py             # 编排模块（规划大纲 -> 逐章扩写 -> 导出）
│     ├─ prompts.py              # 提示词模板
│     └─ schema.py               # 数据模型（NovelOutline / Chapter）
├─ tests/                        # unittest 测试
│  ├─ test_cli.py
│  ├─ test_config.py
│  ├─ test_entry.py
│  ├─ test_env.py
│  ├─ test_exporter.py
│  ├─ test_gui.py
│  ├─ test_llm_client.py
│  ├─ test_pipeline.py
│  ├─ test_prompts.py
│  ├─ test_public_api.py
│  └─ test_schema.py
├─ main.py                       # 直接运行入口：python main.py
├─ output/                       # 运行时产物（已 gitignore）
├─ .env.example                  # 环境变量模板（复制为 .env 后启动时自动加载）
├─ pyproject.toml
└─ uv.lock
```

## 环境要求

- Python ≥ 3.13（见 `.python-version`）
- [uv](https://docs.astral.sh/uv/)

## 快速开始

```bash
uv sync                          # 安装依赖（含 pydantic、openai、customtkinter）
uv sync --extra docx             # 需要导出 Word 时再装 python-docx；不装不影响 Markdown 导出

# 调用 LLM 需先配置模型（变量见 .env.example）：两种方式任选其一
cp .env.example .env             # 方式一：复制为 .env 并填写；启动时会自动加载
export LLM_API_KEY=sk-xxx        # 方式二：在 shell 里导出，优先于 .env（不会被它覆盖）
export LLM_MODEL=gpt-4o-mini
```

`.env` 查找规则：启动时从当前工作目录逐级向上找最近的一个，最多找到项目根（含 `.git` 或 `pyproject.toml` 的目录）为止；已在 shell 里导出的环境变量优先，不会被 `.env` 覆盖。PowerShell 复制模板用 `Copy-Item .env.example .env`。

### 用本地 Ollama 写正文（可选）

规划阶段（大纲 / 主题 / 梗概）必须走云端模型（要稳定的 JSON 输出）；逐章正文可以改由本机
[Ollama](https://ollama.com/) 生成，默认关闭，设一个开关即可启用：

```bash
# 1. 准备本地模型（只需一次）
ollama pull qwen3:14b
export OLLAMA_CONTEXT_LENGTH=8192   # Ollama 默认上下文仅 4096，长提示词会被静默截断

# 2. 云端规划模型照常设置
export LLM_API_KEY=sk-xxx
export LLM_MODEL=gpt-4o-mini

# 3. 打开本地写作开关（其余 LLM_WRITER_* 都有默认值，可不设）
export LLM_WRITER_ENABLED=true      # PowerShell: $env:LLM_WRITER_ENABLED="true"
uv run python main.py "记忆与身份的代价" -n 3 -f markdown
```

运行时会先打印两行确认模型：`规划模型：…` 与 `写作模型：…（与规划相同 / 与规划不同）`。

- 上面这些变量同样可以写进 `.env`（`.env.example` 里有对应注释），不必每次在 shell 里导出。
- 开关不设或 `LLM_WRITER_ENABLED=false` 时，写作与规划共用 `LLM_MODEL`，行为与旧版一致。
- 其余可调项：`LLM_WRITER_MODEL`（默认 `qwen3:14b`）、`LLM_WRITER_BASE_URL`（默认
  `http://localhost:11434/v1`）、`LLM_WRITER_API_KEY`（默认 `ollama`，Ollama 忽略）、
  `LLM_WRITER_TIMEOUT`（默认 `600` 秒）、`LLM_WRITER_DISABLE_THINK`（默认 `true`，请求附带
  `reasoning_effort="none"` 关掉 qwen3 的思考模式，写正文更快）。
- **速度预期**：实测 qwen3:14b 约 8 tok/s，每章 1~3 分钟，10 章约 15~25 分钟（云端约 1~2 分钟）；
  想省钱不是主要收益，离线和可以无限重跑才是。
- **Ollama 没开 / 本机不可用**时没有自动回落云端：该章的写作请求重试耗尽后记为失败、
  其余章节照常继续，需要回落云端请设 `LLM_WRITER_ENABLED=false`。

### 图形界面（推荐）

```bash
uv run python main.py            # 不带参数打开图形界面；也可用 --gui
```

界面上填四项：小说主题（必填）、章节数（默认 3）、导出格式（Markdown / Word / 都要）、输出目录（默认 `output`，可点「浏览…」选目录）。点「开始生成」后，进度实时显示在日志区；出错只弹一句中文说明，不显示 traceback。

### 命令行

```bash
uv run python main.py "记忆与身份的代价" -n 5 -f both -o output

# -n / --chapters  章节数，默认 3
# -f / --format    markdown | docx | both，默认 both
# -o / --output    输出目录，默认 output
# --debug          出错时额外打印完整堆栈（默认只给一句人话）
# --help           查看全部选项
```

退出码：`0` 成功、`1` 失败（含配置未完成、有章节没写成）、`2` 输入不合法、`130` 已取消。`uv run novelautogenerate` / `uv run python -m novelautogenerate` 与 `python main.py` 等价。

代码内调用（产出文件默认写入 `output/`）：

```python
from novelautogenerate import generate_novel

result = generate_novel("记忆与身份的代价", 3)  # 规划大纲 -> 逐章扩写 -> 导出 md / docx
print(result.markdown_path, result.docx_path, result.failures)

only_md = generate_novel("记忆与身份的代价", 3, formats=("markdown",))  # 只要 Markdown
```

## 测试

```bash
uv run python -m unittest discover -s tests -v
```

## 文档

- [项目介绍](docs/项目介绍.md)
- [开发文档](docs/开发文档.md)

