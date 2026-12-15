# 贡献指南

感谢你对 TurboLabel 的关注。本文面向提交代码、修改文档或发版的贡献者；如果你只是想使用程序，请看 [README](README.md) 与[使用手册](docs/知识库/TurboLabel知识库.md)。

## 开发环境

```bash
git clone https://github.com/jimkongHo/TurboLabel.git
cd TurboLabel
pip install -r requirements.txt          # 必需
pip install -r requirements-auto.txt     # 可选：AI 自动标注
python TurboLabel.py
```

项目没有安装步骤、没有构建系统，下载后直接运行脚本。主要模块与代码约定的完整说明见 [AGENTS.md](AGENTS.md)（面向 AI 助手，也适合快速了解代码结构），下面只列最常涉及的几条。

## 代码约定

- **语言**：界面文案、注释、文档字符串和提交信息均使用中文。
- **Qt 绑定**：只使用 PySide6（LGPL-3.0）。不要引入 PyQt6、QScintilla 等 GPL-3.0 或商业许可的依赖，它们与本项目 Apache-2.0 发布不兼容。
- **可选依赖延迟导入**：numpy、cv2、onnxruntime、torch、PIL 等较重或可选的依赖只在方法内部或 `try/except` 中导入，不在模块顶层导入。
- **数据格式**：标注文件保持 LabelMe 兼容，不改动 `imagePath`、`shapes[]`、`label`、`points` 等通用字段。
- **开源合规**：不要提交公司内网地址、厂商默认配置、非自由素材或模型权重文件；`resources/providers/` 下的第三方 Logo 需在 [NOTICE](NOTICE) 中声明。
- **冒烟测试**：`tests/smoke_*.py` 是独立脚本，在项目根目录执行 `python tests/smoke_xxx.py` 运行，不依赖测试框架；改动相关模块后请跑一遍。

## 更新记录（必填）

项目用 [CHANGELOG.md](CHANGELOG.md) 记录每一次修改，格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)：

- 版本号与 `update_checker.py` 中的 `APP_VERSION` 一致；尚未发布的改动统一写在最上方的「未发布」下。
- 分类固定为 **新增 / 变更 / 修复 / 性能**，没有内容的分类可省略。
- 一条记录只说一件事，写清楚「改了什么、影响哪里」。
- 每次修改代码（界面、功能、修复、性能、配置）都要在同一轮提交中追加对应条目；仅修改 `AGENTS.md`、`CHANGELOG.md` 或本文档时可以不记。

## 提交 Pull Request

1. 从 `main` 新建分支进行修改。
2. 同步更新 `CHANGELOG.md` 的「未发布」，必要时更新使用手册 `docs/知识库/TurboLabel知识库.md`。
3. 运行与改动相关的 `tests/smoke_*.py`，确认通过。
4. 提交 PR，描述中说明改动内容与验证方式。提交信息使用中文，一行说明改了什么。

## 版本管理与发版

日常提交：

| 场景 | 做法 |
|---|---|
| 提交前查看改动 | `git status`，`git diff 文件名` |
| 提交 | `git add -A` 然后 `git commit -m "说明"` |
| 查看历史 | `git log --oneline`，或直接阅读 `CHANGELOG.md` |
| 恢复文件 | `git restore 文件名`（放弃未提交修改）、`git checkout 提交号 -- 文件名`（回到某次提交） |

发版流程：

1. 在 `update_checker.py` 中修改 `APP_VERSION`（如 `v1.00.02`）。
2. 在 `CHANGELOG.md` 把「未发布」标题改成 `## v1.00.02 - 日期`，并在最上方新开一个空的「未发布」。
3. 提交并推送：`git add -A` → `git commit -m "发版 v1.00.02"` → `git push`。
4. 在 GitHub 上新建 Release：Tag 填 `v1.00.02`，正文粘贴 `CHANGELOG.md` 中该版本的条目，并把安装包（`.zip` / `.exe`）作为附件上传。程序「检查更新」会自动读取这个 Release，弹窗显示更新说明并直接下载附件。

打包：`pyinstaller TurboLabel.spec`，必须带上 `auto_labeling/configs` 与 `auto_labeling/catalog.json`，否则「AI 标注」面板的内置模型列表会缺失。

### 更新检查的工作方式

程序启动后默认从本项目的 GitHub Releases 检查新版本（仓库地址在 `update_checker.py` 的 `GITHUB_REPO`）：Release 的 Tag 作为版本号、正文作为更新说明、附件作为安装包；Release 没有附件时，弹窗提供「打开发布页面」按钮。

需要自建更新源（例如内网统一分发）时，可使用 `version.json`，优先级高于 GitHub：

| 方式 | 配置 |
|---|---|
| 环境变量 | `TURBOLABEL_UPDATE_MANIFEST` 指向 `version.json`（本地路径、共享盘或 https 地址均可） |
| 配置文件 | 程序目录下新建 `update_manifest.txt`，一行写入 `version.json` 的路径 |
| 指定 / 更换 GitHub 仓库 | 环境变量 `TURBOLABEL_GITHUB_REPO=用户名/仓库名` |

`version.json` 格式见 `version.json.example`。两种方式都没有配置时，程序不做启动检查，手动「检查更新」会给出配置提示。
