# TurboLabel
<img width="256" height="256" alt="up" src="https://github.com/user-attachments/assets/1db5f929-6af8-4b20-9326-15bcfb4cb262" />

开源的桌面标注与审核工具：直接读写 [LabelMe](https://github.com/wkentaro/labelme) 格式的 JSON 标注文件，集标注、审核抽检、批量修改、AI 辅助标注于一体，界面全中文。

- **标注 + 审核一体**：在同一界面画框、改轮廓、改标签，也能对整个目录抽检、判定、记录审核耗时并导出报告。
- **与 LabelMe 格式互通**：不改 `imagePath` / `shapes[]` / `imageData` 等通用字段，标注文件可以在其他 LabelMe 格式工具里继续使用。
- **AI 辅助**：交互式分割（SAM 2.1）、自动检测 / 分割（YOLO 系列）、视频跟踪、标签推荐、错误标签检测，以及可执行脚本的 AI 助理。
- **本地优先**：数据不出本机；模型权重在你确认后才在线下载，并保存在当前用户目录下，与程序目录解耦。

## 界面预览

标注主界面：左侧为工具列、标签列表与 AI 标注面板，右侧为标签管理、反馈窗口与对比结果。

![TurboLabel 标注主界面](docs/screenshots/main-window.png)

AI 助理：用自然语言描述需求，自动生成并执行脚本完成批量修改。

![TurboLabel AI 助理](docs/screenshots/ai-assistant.png)

## 快速开始

### 环境要求

- Windows 10 / 11（主要平台）。macOS / Linux 可以启动，但未适配、未测试。
- Python 3.10 或更高版本。

### 安装并运行

```bash
git clone https://github.com/jimkongHo/TurboLabel.git
cd TurboLabel
pip install -r requirements.txt
python TurboLabel.py
```

不需要编译或打包，装好依赖后直接运行脚本即可。

### 可选功能

以下功能需要额外的依赖，按需安装，不安装时主程序照常运行：

| 功能 | 安装命令 |
|---|---|
| AI 自动标注、交互式分割、视频跟踪（ONNX 推理，CPU） | `pip install -r requirements-auto.txt` |
| AI 助理（图片处理、多边形布尔运算） | `pip install -r requirements-agent.txt` |
| 错误标签机器检测（PyTorch） | `pip install -r requirements-ml.txt` |

模型权重不随仓库分发。首次使用 AI 标注时，在「AI 标注」面板中选择模型并点击下载即可，下载清单见 `auto_labeling/catalog.json`。

## 使用文档

- [TurboLabel 使用手册](docs/知识库/TurboLabel知识库.md)：按界面逐个说明每个按钮、菜单项与快捷键，程序内「帮助 → 帮助说明」展示的也是这份文档。
- [更新记录](CHANGELOG.md)

## 常见问题

**为什么启动后提示「检查更新」不可用？**
程序默认从本项目的 GitHub Releases 检查更新，仓库地址在 `update_checker.py` 的 `GITHUB_REPO` 中配置。如果你是 fork 后自用，可以设置环境变量 `TURBOLABEL_GITHUB_REPO=用户名/仓库名` 指向自己的仓库。

**企业内网如何统一分发更新？**
可以使用自建的 `version.json` 更新源（本地路径、共享盘或 https 地址均可），优先级高于 GitHub。通过环境变量 `TURBOLABEL_UPDATE_MANIFEST` 指向该文件，或在程序目录下新建 `update_manifest.txt` 并写入文件路径。格式见 [`version.json.example`](version.json.example)。

**模型可以离线使用吗？**
可以。把模型文件放到「AI 标注」面板显示的模型目录（默认在当前用户目录的 `turbolabel_data/models`）下即可，无需联网下载。

**打不开或界面显示异常？**
请确认使用的是 PySide6 6.6 及以上版本，并在 Windows 10 / 11 上运行；提交 Issue 时请附上 Python、PySide6 版本与报错信息。

## 第三方组件与模型权重

- 界面图标中各模型提供商 Logo 来自 [@lobehub/icons](https://github.com/lobehub/lobe-icons)（MIT License），版权归其原作者所有。
- 程序不随仓库分发任何模型权重，仅在用户确认后在线下载（下载清单见 `auto_labeling/catalog.json`，国内网络经 gh-proxy.com 镜像加速，GitHub 直连兜底；清单中已填写 sha256 的文件下载后会校验完整性）：
  - YOLO 系列权重（Ultralytics）采用 **AGPL-3.0** 许可，商用前请自行评估或向 Ultralytics 取得授权；
  - SAM 2.1 权重（Meta）为 Apache-2.0，BiRefNet 权重为 MIT。
  各模型的许可见 `auto_labeling/configs/*.json` 的 `license_note` 字段。清单中的 ONNX 权重文件来自各模型作者或开源项目（如 Ultralytics、X-AnyLabeling、BiRefNet）的 GitHub Releases，仅作为下载源引用，不涉及其代码。
- 跟踪标注的「SAM2 视频记忆」后端没有在线下载地址，需自行导出，步骤见 [docs/SAM2视频模型导出.md](docs/SAM2视频模型导出.md)。

## 如果这个项目帮到了你

你可以不花一分钱支持它：点个 Star、分享给朋友、提 Issue、补文档、发 PR。

如果确实想请作者喝杯咖啡，也可以自愿扫码赞赏。完全自愿，不影响项目免费使用，也不影响正常维护。

<p>
  <img width="128" height="128" alt="20261220-232254" src="https://github.com/user-attachments/assets/e9b63a61-8d34-4b64-a8c0-ddfa298f2330" />
  <img width="128" height="128" alt="20261220-232301" src="https://github.com/user-attachments/assets/9073831f-d76d-41cf-9762-77192b5f2796" />

  
</p>

谢谢你的支持。


## 参与贡献

发现问题或有改进建议，欢迎提交 [Issue](https://github.com/jimkongHo/TurboLabel/issues)；想贡献代码请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，其中说明了开发约定、更新记录（CHANGELOG）规则与发版流程。

## 许可证

本项目源代码采用 [Apache License 2.0](LICENSE) 开源，版权归 TurboLabel 贡献者所有（`Copyright 2026 TurboLabel contributors`）。

- 可自由使用、修改、分发与商用，需保留 `LICENSE` 与 `NOTICE` 文件，并在修改过的文件中注明。
- 包含明确的专利授权与专利 retaliation 条款。
- 程序运行时依赖的 PySide6（LGPL-3.0）、numpy、OpenCV、onnxruntime 等第三方库，以及用户自行下载的模型权重，均遵循其各自的许可证，不在本许可范围内；其中 YOLO 系列权重为 AGPL-3.0（见上节）。
- 「TurboLabel」名称及图标为项目所有者的标识，本许可证不授予其商标使用权。
