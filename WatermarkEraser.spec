# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_all

# 收集 packaging 包（pipeline_PowerPaint.py 依赖 from packaging import version）
# hiddenimports 只收集入口，不收集子模块和元数据，必须用 collect_all
_packaging_datas, _packaging_binaries, _packaging_hiddenimports = collect_all('packaging')

# 收集 diffusers 包（PowerPaint pipeline 依赖大量 diffusers 子模块）
# 仅用 hiddenimports 无法收集完整的 diffusers 包，必须用 collect_all
_diffusers_datas, _diffusers_binaries, _diffusers_hiddenimports = collect_all('diffusers')

# 收集 triton 包（torch -> torchvision -> triton，运行时动态发现 backends/*.py）
# PyInstaller 无法自动检测 triton/backends/nvidia/driver.py 等动态加载的文件
_triton_datas, _triton_binaries, _triton_hiddenimports = collect_all('triton')

# 收集 xformers 包（diffusers/models/attention_processor.py 导入 xformers）
# xformers 包含 C++ 扩展 DLL，必须用 collect_all 收集
_xformers_datas, _xformers_binaries, _xformers_hiddenimports = collect_all('xformers')

# 收集 transformers 包（PowerPaint pipeline 依赖 CLIP text_encoder/tokenizer）
# transformers 内部大量动态导入，必须用 collect_all
_transformers_datas, _transformers_binaries, _transformers_hiddenimports = collect_all('transformers')

# 收集 accelerate 包（enable_model_cpu_offload 依赖 accelerate.hooks.cpu_offload_with_hook）
# 没有 accelerate，enable_model_cpu_offload 会失败，导致模型常驻 GPU、显存累加
_accelerate_datas, _accelerate_binaries, _accelerate_hiddenimports = collect_all('accelerate')

# 收集 safetensors 包（_get_powerpaint_pipeline 中 import safetensors.torch 加载模型权重）
# safetensors 包含 C 扩展，必须用 collect_all 收集
_safetensors_datas, _safetensors_binaries, _safetensors_hiddenimports = collect_all('safetensors')

# 收集 huggingface_hub 包（diffusers/pipeline_utils.py 顶层 from huggingface_hub import ...）
# 没有 huggingface_hub，diffusers 无法导入，PowerPaint 引擎完全不可用
_huggingface_hub_datas, _huggingface_hub_binaries, _huggingface_hub_hiddenimports = collect_all('huggingface_hub')

a = Analysis(
    ['f:\\清除水印工具\\watermark_eraser.py'],
    pathex=[],
    binaries=_packaging_binaries + _diffusers_binaries + _triton_binaries + _xformers_binaries + _transformers_binaries + _accelerate_binaries + _safetensors_binaries + _huggingface_hub_binaries,
    datas=[
        # PowerPaint 官方 pipeline 源码
        ('f:\\清除水印工具\\powerpaint_src', 'powerpaint_src'),
        # PowerPaint 工具模块（TokenizerWrapper, EmbeddingLayerWithFixes）
        ('f:\\清除水印工具\\powerpaint_utils.py', 'powerpaint_src'),
        # 模型文件（MIGAN + PowerPaint）
        ('f:\\清除水印工具\\models', 'models'),
        # 应用图标（放在 exe 同目录，用于快捷方式和任务栏）
        ('f:\\清除水印工具\\图片处理.ico', '.'),
    ] + _packaging_datas + _diffusers_datas + _triton_datas + _xformers_datas + _transformers_datas + _accelerate_datas + _safetensors_datas + _huggingface_hub_datas,
    hiddenimports=[
        'PySide6.QtWidgets', 'PySide6.QtCore', 'PySide6.QtGui',
        'onnxruntime', 'cv2', 'numpy',
        'torch', 'diffusers', 'transformers', 'accelerate',
        'safetensors', 'huggingface_hub',
        # pipeline_PowerPaint.py 依赖
        'PIL',
        # diffusers 子模块（动态导入，PyInstaller 无法自动检测）
        'diffusers.pipelines.stable_diffusion',
        'diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint',
        'diffusers.pipelines.stable_diffusion.safety_checker',
        'diffusers.models.autoencoders.autoencoder_kl',
        'diffusers.models.unets.unet_2d_condition',
        # transformers 子模块
        'transformers.models.clip',
        'transformers.models.clip.tokenization_clip',
        'transformers.models.clip.modeling_clip',
        'transformers.models.clip.image_processing_clip',
    ] + _packaging_hiddenimports + _diffusers_hiddenimports + _triton_hiddenimports + _xformers_hiddenimports + _transformers_hiddenimports + _accelerate_hiddenimports + _safetensors_hiddenimports + _huggingface_hub_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['f:\\清除水印工具\\runtime_hook_add_dll.py'],
    excludes=['matplotlib', 'scipy', 'pandas', 'tkinter', 'IPython', 'sklearn', 'pyarrow', 'nltk', 'boto3', 'botocore', 'av', 'numba', 'llvmlite', 'soundfile', 'bcrypt', 'nacl', 'hf_xet'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='WatermarkEraser',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    icon='f:\\清除水印工具\\图片处理.ico',
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='WatermarkEraser',
)
