# 第三方许可证

TurboLabel 源代码采用 Apache License 2.0（见上级目录 `LICENSE`）。本目录列出随程序分发或运行时依赖的第三方组件及其许可证全文。

| 组件 | 许可证 | 用途 | 源码 | 全文 |
|---|---|---|---|---|
| PySide6 / Qt for Python | LGPL-3.0-only（亦可按 GPL-2.0 / GPL-3.0 使用；TurboLabel 按 LGPL-3.0 使用） | 界面框架 | https://download.qt.io/official_releases/QtForPython/ 与 https://code.qt.io/cgit/pyside/pyside-setup.git | `LGPL-3.0.txt` |
| Qt（PySide6 依赖的运行库） | LGPL-3.0 | GUI 运行时 | https://download.qt.io/official_releases/qt/ | `LGPL-3.0.txt` |
| numpy | BSD-3-Clause | 数值计算 | https://github.com/numpy/numpy | `numpy-LICENSE.txt` |
| OpenCV | Apache-2.0 | 图像处理 | https://github.com/opencv/opencv | `opencv-LICENSE.txt` |
| onnxruntime | MIT | ONNX 推理 | https://github.com/microsoft/onnxruntime | `onnxruntime-LICENSE.txt` |
| @lobehub/icons | MIT | 界面图标 | https://github.com/lobehub/lobe-icons | `lobehub-icons-LICENSE.txt` |

## 关于 PySide6 / Qt（LGPL-3.0）

- TurboLabel 以动态链接方式使用 PySide6 / Qt，不修改 Qt 库本身。
- 你有权按照 LGPL-3.0 第 4 条，用自己获取的、兼容版本的 Qt / PySide6 替换随发行包提供的那一份；TurboLabel 不做任何技术手段阻止这种替换。
- 对应版本的 Qt 源码可从上表「源码」列的地址获取。
- 第三方模型权重（YOLO / SAM 2.1 / BiRefNet 等）由用户自行下载，不在本目录范围内，详见 README「第三方组件与模型权重」。

## 说明

- 以源码方式运行时，上述库由用户自行 `pip install`，许可证义务由各库的分发方履行；本目录的全文仅供参考。
- 以 PyInstaller 打包分发时，`TurboLabel.spec` 会把本目录与 `LICENSE`、`NOTICE` 一并放入发行包，以满足「随程序附上许可证全文」的要求。
- 许可证全文均取自各项目官方仓库（PySide6 的许可表达式见其 PyPI 包元数据 `License-Expression: LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`；`LGPL-3.0.txt` 为 SPDX 收录的许可证标准全文），如上游更新请同步。
