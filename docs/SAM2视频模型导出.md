# SAM2 视频模型导出（跟踪标注「SAM2 视频记忆」后端）

跟踪标注提供三种后端：`lite`（检测 + 关联 + 逐帧分割）、`single`（单目标）、`sam2_video`（SAM 2 记忆链传播）。
前两种直接复用自动标注面板里可在线下载的 YOLO / SAM 2.1 ONNX 权重；`sam2_video` 后端需要把 SAM 2 的四个子模块分别导出为 ONNX，**没有在线下载地址，需自行导出**，本文说明流程与程序对导出产物的要求。

> 只用 `lite` / `single` 后端的用户无需阅读本文。

## 1. 导出产物

程序在模型数据目录下的 `sam2_video_tiny-r20261122` 文件夹中查找以下 6 个文件（模型数据目录即「AI 标注」面板里显示的模型目录）：

| 文件 | 说明 |
| --- | --- |
| `image_encoder.onnx` | 图像编码器：输入 1024×1024 图像，输出图像嵌入与高分辨率特征 |
| `memory_attention.onnx` | 记忆注意力：把记忆库条件化到当前帧的图像嵌入上 |
| `image_decoder.onnx` | 提示解码器：输入点 / 框提示，输出掩码、记忆编码所需特征与对象指针 |
| `memory_encoder.onnx` | 记忆编码器：由当前帧特征与掩码生成记忆特征、位置编码与时间编码 |
| `mem_aux.npz` | 辅助常量：`no_mem_embed`（首帧无记忆时的占位嵌入） |
| `manifest.json` | 以上文件的字节数与 sha256，程序加载时据此做完整性校验 |

程序启动该后端前会校验：`manifest.json` 存在、6 个文件齐全、sha256 与 manifest 一致，否则报错并提示重新导出，不会尝试联网下载。

## 2. 导出步骤

### 2.1 准备权重

下载 Meta 官方 SAM 2.1 tiny 检查点（`sam2.1_hiera_tiny.pt`），并安装 PyTorch 与 SAM 2 官方代码包：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

### 2.2 导出四个 ONNX 模块

使用开源导出脚本 `Aimol-l/SAM2Export` 仓库的 `export_onnx.py`（按其仓库说明安装依赖并运行，检查点指向 2.1 的 tiny 权重），导出完成后输出目录中应有：

```
image_encoder.onnx
memory_attention.onnx
image_decoder.onnx
memory_encoder.onnx
```

导出的输入 / 输出名称需与程序约定一致（`auto_labeling/tracking_backend.py` 的 `Sam2VideoBackend`）：

- `image_encoder`：输入 `image`；输出 `pix_feat`、`vision_feats`、`vision_pos_embed`、`high_res_feat0`、`high_res_feat1`
- `memory_attention`：输入 `current_vision_feat`、`current_vision_pos_embed`、`memory_0`、`memory_1`、`memory_pos_embed`；输出 `image_embed`
- `image_decoder`：输入 `point_coords`、`point_labels`、`image_embed`、`high_res_feats_0`、`high_res_feats_1`；输出 `pred_mask`、`mask_for_mem`、`obj_ptr`
- `memory_encoder`：输入 `mask_for_mem`、`pix_feat`；输出 `maskmem_features`、`maskmem_pos_enc`、`temporal_code`

若导出图的张量名称不同，需在导出脚本中改名，或修改 `tracking_backend.py` 中对应的键名。

### 2.3 补齐 mem_aux.npz 与 manifest.json

仓库自带收尾工具，在同一份检查点上完成剩余工作：

```bash
python tools/sam2_video_postprocess.py --checkpoint sam2.1_hiera_tiny.pt --outdir <export_onnx.py 的输出目录>
```

成功后会打印生成的 sha256，并在输出目录中新增 `mem_aux.npz` 与 `manifest.json`。

### 2.4 放入模型目录

把 2.2 与 2.3 得到的 6 个文件复制到模型数据目录下的 `sam2_video_tiny-r20261122` 文件夹：

```
<模型数据目录>/
└── sam2_video_tiny-r20261122/
    ├── image_encoder.onnx
    ├── memory_attention.onnx
    ├── image_decoder.onnx
    ├── memory_encoder.onnx
    ├── mem_aux.npz
    └── manifest.json
```

重新打开「AI 标注」面板，在跟踪标注的后端中选择「SAM2 视频记忆」即可。

## 3. 实现口径说明

记忆链口径对齐 SAM 2 官方 `sam2_base`（以 tiny 配置为实测契约）：

- 首帧（条件帧）：图像嵌入 = 视觉特征 + `no_mem_embed`（`directly_add_no_mem_embed = true`）；
- 后续帧：经 `memory_attention` 条件化，记忆库 = [条件帧记忆…, 最近若干非条件帧记忆…, 对象指针]，位置编码 = 记忆位置编码 + 时间编码，对象指针位置编码为全零（tiny 配置 `add_tpos_enc_to_obj_ptrs = false`）；
- 解码器每帧仍以上一帧的框作为框提示迭代收敛（导出图的提示 token 数在 trace 时被常量化的兼容口径），记忆条件化特征用于抑制漂移；
- 双向传播由调用方传入的帧序决定，每次传播开始前清空记忆库，首帧即条件帧。

## 4. 常见问题

- **提示「SAM2 视频版模型缺失 / 缺文件 / 校验失败」**：对应文件不存在或 sha256 与 `manifest.json` 不一致。重新运行 2.3 生成 manifest 并整体复制，不要单独替换某个 onnx。
- **只有 4 个 onnx，没有 mem_aux.npz**：没有运行 2.3 的收尾工具。
- **ONNX Runtime 报输入名不匹配**：导出脚本的张量命名与 2.2 的约定不一致，按 2.2 末尾处理。
- **想用 small / base+ / large 配置**：当前后端按 tiny 配置的记忆库参数（`NUM_MASKMEM = 7`、`MAX_OBJ_PTRS = 16`、时间编码维度等）实现，换配置需同步修改 `Sam2VideoBackend` 的常量与目录名。
