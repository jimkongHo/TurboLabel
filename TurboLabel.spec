# -*- mode: python ; coding: utf-8 -*-
# 生成命令：pyinstaller -D -w -i resources/icons/TurboLabel_256.ico --add-data "resources;resources"
#           --add-data "auto_labeling/configs;auto_labeling/configs"
#           --add-data "auto_labeling/catalog.json;auto_labeling" TurboLabel.py
# 使用：pyinstaller TurboLabel.spec
# 注意：exe 图标使用 resources/icons/TurboLabel_256.ico（图标目录已随 resources 一起打包）
#
# 打包务必带上 auto_labeling 的数据文件（configs/*.json + catalog.json），
# 否则「AI 自动标注」模型下拉只剩自定义/已登记模型，内置模型全部缺失。


a = Analysis(
    ['TurboLabel.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('resources', 'resources'),
        # 内置模型配置（模型下拉列表来源）
        ('auto_labeling/configs', 'auto_labeling/configs'),
        # 模型下载目录（权重 URL/文件名），缺了就没法「下载」内置模型
        ('auto_labeling/catalog.json', 'auto_labeling'),
        # 知识库（帮助说明 + AI 助理知识库问答的检索来源）
        ('docs/知识库', 'docs/知识库'),
        # 第三方许可证全文 + 本项目 LICENSE/NOTICE（分发 exe 时满足 LGPL「随程序附上许可证」要求）
        ('licenses', 'licenses'),
        ('LICENSE', '.'),
        ('NOTICE', '.'),
    ],
    hiddenimports=[
        # 懒加载的卫星包/面板（方法内 import，显式声明避免漏收集）
        'auto_labeling.manager', 'auto_labeling.base', 'auto_labeling.registry',
        'auto_labeling.downloader', 'auto_labeling.worker', 'auto_labeling.types',
        'auto_labeling.yolo_onnx', 'auto_labeling.yolo_sam2', 'auto_labeling.matting_onnx',
        'auto_labeling.sam2_adapter', 'auto_labeling.tracking',
        'auto_labeling.tracking_backend', 'auto_labeling.track_store',
        'auto_labeling.video_source',
        'auto_label_panel', 'track_panel', 'app_theme', 'contour_smooth',
        'agent_kb', 'kb_viewer',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='TurboLabel',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['resources/icons/TurboLabel_256.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='TurboLabel',
)