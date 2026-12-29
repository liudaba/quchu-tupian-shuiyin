import sys
import os
import time
import threading
import numpy as np
import cv2
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QComboBox,
    QGroupBox, QStatusBar, QSplitter, QToolBar, QSizePolicy,
    QMessageBox, QScrollArea, QDialog, QFrame, QDoubleSpinBox
)
from PySide6.QtCore import Qt, QSize, Signal, QThread, QTimer, QPoint
from PySide6.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor,
    QAction, QCursor, QDragEnterEvent, QDropEvent
)
from PySide6.QtWidgets import QLineEdit

# ─────────────────── AI 模型管理器 ───────────────────

_MODEL_SESSION = None
_MODEL_LOADING = False
_MIGAN_LOAD_FAILED = False  # 加载失败标记
_MODEL_LOCK = threading.Lock()  # 保护模型加载的线程锁

# MIGAN 模型配置
_MIGAN_MODEL_FILE = "migan_pipeline_v2.onnx"

# PowerPaint V1 模型配置
_POWERPAINT_PIPELINE = None
_POWERPAINT_LOADING = False
_POWERPAINT_LOAD_FAILED = False  # 加载失败标记，避免每次消除都重试耗时的失败加载
_POWERPAINT_LOCK = threading.Lock()  # 保护模型加载/释放
_POWERPAINT_INFER_LOCK = threading.Lock()  # 保护推理串行化，防止并发 GPU 访问
_APP_CLOSING = False  # 全局关闭标志，推理中检查此标志提前退出
_EXIT_THREAD_REFS = []  # 退出时仍在线程运行的 QThread 引用，防止 GC 回收运行中的线程导致崩溃
_POWERPAINT_MODEL_DIR = "powerpaint_v1"  # 模型目录名


def _powerpaint_available():
    """检测 PowerPaint V1 模型是否可用（检查模型目录是否存在且包含必要文件）"""
    model_dir = os.path.join(_get_app_dir(), "models", _POWERPAINT_MODEL_DIR)
    if not os.path.isdir(model_dir):
        return False
    # 检查是否存在 model_index.json 或 config.json（diffusers 格式标志文件）
    for flag_file in ("model_index.json", "config.json"):
        if os.path.isfile(os.path.join(model_dir, flag_file)):
            return True
    return False


def _get_powerpaint_pipeline():
    """获取 PowerPaint V1 推理 Pipeline（懒加载，全局单例，线程安全）

    PowerPaint V1 基于 Stable Diffusion Inpainting Pipeline，
    通过 task-specific tokens (P_obj, P_ctxt, P_shape) 实现多功能修复：
    - P_ctxt: 纯净消除模式（根据上下文智能填充，适合去水印/去物体）
    - P_obj: 智能填充模式（根据提示词生成指定内容）

    核心机制：
    1. 使用 TokenizerWrapper 注册 P_obj/P_ctxt/P_shape 多向量占位符
    2. 使用 EmbeddingLayerWithFixes 加载训练好的 task-specific embeddings
    3. 使用官方 PowerPaintPipeline 支持 promptA/promptB 双提示词和 tradeoff
    """
    global _POWERPAINT_PIPELINE, _POWERPAINT_LOADING, _POWERPAINT_LOAD_FAILED
    while True:
        with _POWERPAINT_LOCK:
            if _POWERPAINT_PIPELINE is not None:
                return _POWERPAINT_PIPELINE
            if _POWERPAINT_LOAD_FAILED:
                return None
            if not _POWERPAINT_LOADING:
                _POWERPAINT_LOADING = True
                break
        # 其他线程正在加载：等待加载完成，而不是返回 None 导致静默降级到弱引擎
        time.sleep(0.05)

    # 诊断日志：记录 PowerPaint 加载过程中的每一步，便于排查不可用原因
    _pp_log_lines = []
    def _pp_log(msg):
        _pp_log_lines.append(msg)

    try:
        import torch
        import sys as _sys

        _pp_log(f"_get_app_dir()={_get_app_dir()}")
        _pp_log(f"sys.frozen={getattr(_sys, 'frozen', False)}")
        _pp_log(f"sys._MEIPASS={getattr(_sys, '_MEIPASS', 'N/A')}")

        model_dir = os.path.join(_get_app_dir(), "models", _POWERPAINT_MODEL_DIR)
        _pp_log(f"model_dir={model_dir}, exists={os.path.isdir(model_dir)}")
        if not os.path.isdir(model_dir):
            _pp_log("model_dir 不存在，返回 None")
            return None

        # 将 powerpaint_src 目录加入 Python 路径，以便导入官方 pipeline
        pp_src = os.path.join(_get_app_dir(), "powerpaint_src")
        _pp_log(f"pp_src={pp_src}, exists={os.path.isdir(pp_src)}")
        if pp_src not in _sys.path:
            _sys.path.insert(0, pp_src)

        _pp_log("开始导入 PowerPaintPipeline...")
        from powerpaint.pipelines.pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
        _pp_log("PowerPaintPipeline 导入成功")
        from powerpaint_utils import TokenizerWrapper, EmbeddingLayerWithFixes
        _pp_log("TokenizerWrapper 导入成功")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        _pp_log(f"device={device}, dtype={dtype}")

        # 加载官方 PowerPaint Pipeline（包含 9 通道 UNet）
        _pp_log("开始 from_pretrained...")
        pipeline = PowerPaintPipeline.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _pp_log("from_pretrained 完成")
        # 先将 pipeline 移到目标设备，后续注册 embedding 需要在 GPU 上操作
        pipeline = pipeline.to(device)
        _pp_log(f"pipeline.to({device}) 完成")

        # ── 注册 PowerPaint V1 的 task-specific tokens ──
        # 每个 token 使用 10 个向量表示，以增强表达能力
        placeholder_tokens = ["P_obj", "P_ctxt", "P_shape"]
        num_vectors_per_token = 10

        # 用 TokenizerWrapper 替换标准 tokenizer
        tokenizer_wrapper = TokenizerWrapper(from_pretrained=os.path.join(model_dir, "tokenizer"))
        for token in placeholder_tokens:
            tokenizer_wrapper.add_placeholder_token(token, num_vec_per_token=num_vectors_per_token)
        pipeline.tokenizer = tokenizer_wrapper

        # ── 加载 PowerPaint 微调后的 text_encoder 权重 ──
        # ⚠️ 关键修复：from_pretrained 加载 text_encoder 时，由于 safetensors 中
        # 的 key 是 "wrapped.weight" 和 "trainable_embeddings.P_obj" 等非标准名称，
        # transformers 库会忽略这些 key，导致 embedding 层被随机初始化！
        # 这就是智能填充功能无法工作的根本原因：模型完全无法理解任何提示词。
        #
        # 官方 app.py 的做法是：
        #   1. 先从 runwayml/stable-diffusion-inpainting 加载基础 pipeline
        #   2. 再用 load_model(pipe.text_encoder, "text_encoder/text_encoder.safetensors") 覆盖
        # 但 load_model 使用 safetensors 的 key 直接赋值，能正确处理 wrapped.weight。
        #
        # 我们的修复策略：
        #   1. 先 resize token_embeddings 以容纳新 token
        #   2. 手动加载 safetensors 中的 wrapped.weight 到 embedding 层
        #   3. 再替换为 EmbeddingLayerWithFixes
        #   4. 加载 trainable_embeddings (P_obj, P_ctxt, P_shape)
        import safetensors.torch
        te_path = os.path.join(model_dir, "text_encoder", "model.safetensors")
        if not os.path.isfile(te_path):
            # 尝试另一个文件名
            te_path = os.path.join(model_dir, "text_encoder", "text_encoder.safetensors")
        _pp_log(f"te_path={te_path}, exists={os.path.isfile(te_path)}")

        if os.path.isfile(te_path):
            te_state_dict = safetensors.torch.load_file(te_path)
            _pp_log(f"te_state_dict keys: {list(te_state_dict.keys())[:10]}...")

            # 步骤1：先 resize embedding 以容纳新 token
            pipeline.text_encoder.resize_token_embeddings(len(tokenizer_wrapper.wrapped))

            # 步骤2：加载 wrapped.weight（PowerPaint 微调后的基础 embedding 权重）
            # 这是 SD1.5 的 49408 个 token 的 embedding，经过 PowerPaint 微调。
            # from_pretrained 忽略了这个 key，所以必须手动加载。
            wrapped_weight_key = "text_model.embeddings.token_embedding.wrapped.weight"
            if wrapped_weight_key in te_state_dict:
                wrapped_weight = te_state_dict[wrapped_weight_key].to(dtype).to(device)
                # resize 后的 embedding 可能比 wrapped_weight 大（因为添加了新 token），
                # 需要将 wrapped_weight 复制到新的 embedding 中
                current_weight = pipeline.text_encoder.text_model.embeddings.token_embedding.weight.data
                min_rows = min(wrapped_weight.shape[0], current_weight.shape[0])
                current_weight[:min_rows] = wrapped_weight[:min_rows]

            # 步骤3：替换为 EmbeddingLayerWithFixes
            embedding_layer = pipeline.text_encoder.text_model.embeddings.token_embedding
            embedding_wrapper = EmbeddingLayerWithFixes(embedding_layer)
            pipeline.text_encoder.text_model.embeddings.token_embedding = embedding_wrapper

            # 步骤4：加载 trainable_embeddings（P_obj, P_ctxt, P_shape 的专属 embedding）
            trainable_keys = [k for k in te_state_dict if "trainable_embeddings" in k]
            for key in trainable_keys:
                token_name = key.split(".")[-1]  # e.g. "P_obj", "P_ctxt", "P_shape"
                embedding_wrapper.trainable_embeddings[token_name] = torch.nn.Parameter(
                    te_state_dict[key].to(dtype).to(device)
                )

            # 步骤5：将每个 task token 的 embedding 注册为 external_embedding
            for token_name in placeholder_tokens:
                if token_name in embedding_wrapper.trainable_embeddings:
                    info = tokenizer_wrapper.get_token_info(token_name)
                    full_emb = embedding_wrapper.trainable_embeddings[token_name].data
                    emb_info = {
                        "name": token_name,
                        "start": info["start"],
                        "end": info["end"],
                        "embedding": full_emb,
                    }
                    embedding_wrapper.add_embeddings(emb_info)

            # 步骤6：加载 text_encoder 其余层的微调权重
            # from_pretrained 可能已正确加载了 encoder layers 等标准层，
            # 但为了确保完整性，手动覆盖所有非 embedding 的标准 key
            te_model_sd = pipeline.text_encoder.state_dict()
            loaded_count = 0
            for key, value in te_state_dict.items():
                # 跳过已处理的 embedding 相关 key
                if "wrapped.weight" in key or "trainable_embeddings" in key:
                    continue
                # 只加载标准 CLIP text_encoder 的 key
                if key in te_model_sd:
                    try:
                        te_model_sd[key] = value.to(dtype).to(device)
                        loaded_count += 1
                    except Exception:
                        pass
            if loaded_count > 0:
                pipeline.text_encoder.load_state_dict(te_model_sd, strict=False)
        else:
            # 没有 safetensors 文件，使用默认初始化（效果会差很多）
            pipeline.text_encoder.resize_token_embeddings(len(tokenizer_wrapper.wrapped))
            embedding_layer = pipeline.text_encoder.text_model.embeddings.token_embedding
            embedding_wrapper = EmbeddingLayerWithFixes(embedding_layer)
            pipeline.text_encoder.text_model.embeddings.token_embedding = embedding_wrapper

        # 内存与速度优化
        pipeline.enable_attention_slicing()
        # A3: VAE 强制 fp16 —— from_pretrained 后个别子模块（如 post_quant_conv）
        # 可能残留 fp32，统一转 fp16 可减显存并避免 fp16 UNet 输出与 fp32 VAE 的隐式转换
        if device == "cuda":
            try:
                pipeline.vae.to(torch.float16)
            except Exception:
                pass
        # VAE slicing 减少显存占用（部分 diffusers 版本不支持）
        try:
            pipeline.enable_vae_slicing()
        except AttributeError:
            pass
        # VAE 切片解码：大图分块解码，进一步压低 VAE 解码峰值显存
        try:
            pipeline.vae.enable_slicing()
        except Exception:
            pass
        # xformers 可将注意力计算加速 2-3 倍
        try:
            pipeline.enable_xformers_memory_efficient_attention()
        except Exception:
            pass  # xformers 未安装时静默跳过

        # 显存管理策略：模型常驻 GPU，不使用 enable_model_cpu_offload
        # 原因：enable_model_cpu_offload 每次推理都将 ~3.4GB 的 unet 在 CPU↔GPU 间搬运，
        # 额外增加 15-20 秒开销，导致推理极慢（"像蜗牛"）
        # 正确做法：模型常驻 GPU，推理后只清理中间张量（_release_gpu_memory）
        # 显存不会累加，因为 PyTorch 推理时中间张量在 no_grad 下会自动回收
        _pp_log("模型常驻 GPU 策略（不使用 enable_model_cpu_offload）")
        if device == "cuda":
            # 确保模型在 GPU 上（from_pretrained 可能已加载到 GPU）
            # 不调用 enable_model_cpu_offload()，避免 CPU↔GPU 搬运开销
            pass
        elif device == "cpu":
            try:
                pipeline.enable_sequential_cpu_offload()
            except Exception:
                pass

        _pp_log("PowerPaint V1 加载成功！")

        with _POWERPAINT_LOCK:
            _POWERPAINT_PIPELINE = pipeline
            return _POWERPAINT_PIPELINE
    except Exception as e:
        import traceback
        tb_text = traceback.format_exc()
        _POWERPAINT_LOAD_FAILED = True  # 标记失败，等待中的调用者直接返回 None
        _pp_log(f"异常: {e}\n{tb_text}")
        # 将错误写入日志文件（打包后 console=False，stderr 不可见）
        try:
            log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_PP_error.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(f"PowerPaint V1 加载失败:\n{tb_text}\n")
                f.write(f"\n诊断日志:\n" + "\n".join(_pp_log_lines) + "\n")
        except Exception:
            pass
        # 清理部分加载的资源，避免 GPU 显存泄漏
        # 如果 pipeline 已创建但后续步骤失败，需要手动释放
        try:
            del pipeline
        except NameError:
            pass  # pipeline 未创建，无需清理
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return None
    finally:
        # 无论成功或失败，都写入诊断日志（成功时也记录，便于排查）
        try:
            log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_PP_diagnostic.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(_pp_log_lines) + "\n")
        except Exception:
            pass
        with _POWERPAINT_LOCK:
            _POWERPAINT_LOADING = False


def _get_app_dir():
    """获取应用程序所在目录（兼容 PyInstaller 打包和源码运行）"""
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包后，数据文件在 _internal 子目录下
        # sys._MEIPASS 指向 _internal 目录
        return sys._MEIPASS
    else:
        # 源码运行，使用脚本所在目录
        return os.path.dirname(os.path.abspath(__file__))


def _release_gpu_memory(force_sync=False):
    """释放 GPU 显存：垃圾回收 + CUDA 缓存清理

    每次消除任务完成后调用，防止显存随消除次数累加。
    不会卸载模型本身（模型保留在显存中供下次使用），
    只清理推理过程中产生的中间张量和 CUDA 缓存碎片。

    force_sync: 仅在程序关闭时设为 True，强制同步 CUDA 确保所有操作完成
    """
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            if force_sync:
                torch.cuda.synchronize()
    except ImportError:
        pass


def _release_powerpaint():
    """释放常驻的 PowerPaint Pipeline（切换到轻量引擎或显存紧张时调用）

    返回 True 表示成功释放了一个已加载的 Pipeline。
    推理进行中（锁被占用）时跳过，避免干扰运行中的推理。
    """
    global _POWERPAINT_PIPELINE, _POWERPAINT_LOAD_FAILED
    # 非阻塞获取推理锁：推理中不释放（下次再试）
    if not _POWERPAINT_INFER_LOCK.acquire(blocking=False):
        return False
    try:
        with _POWERPAINT_LOCK:
            pipeline = _POWERPAINT_PIPELINE
            _POWERPAINT_PIPELINE = None
            _POWERPAINT_LOAD_FAILED = False  # 允许之后重新加载
    finally:
        _POWERPAINT_INFER_LOCK.release()
    if pipeline is None:
        return False
    try:
        del pipeline
    except Exception:
        pass
    _release_gpu_memory()
    return True


def _release_migan_session():
    """释放常驻的 MIGAN ONNX 会话（会话可在秒级重建，释放代价低）"""
    global _MODEL_SESSION, _MIGAN_LOAD_FAILED
    with _MODEL_LOCK:
        session = _MODEL_SESSION
        _MODEL_SESSION = None
        _MIGAN_LOAD_FAILED = False  # 允许之后重新加载
    if session is None:
        return False
    try:
        del session
    except Exception:
        pass
    _release_gpu_memory()
    return True


_NVML_INIT_DONE = False


def _get_gpu_stats():
    """读取 GPU 温度（°C）与空闲显存（MB）

    优先 pynvml（无子进程开销），未安装时回退 nvidia-smi。
    失败返回 (None, None)。
    """
    global _NVML_INIT_DONE
    try:
        import pynvml
        if not _NVML_INIT_DONE:
            pynvml.nvmlInit()
            _NVML_INIT_DONE = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        temp = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return temp, int(mem.free // (1024 * 1024))
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        t, m = out.stdout.strip().split(",", 1)
        # nvidia-smi 的温度输出可能带小数（如 "51.40"），统一按 float 解析
        return int(float(t.strip())), int(float(m.strip()))
    except Exception:
        return None, None


def _detect_old_photo_damage(image):
    """自动检测老照片损伤区域，生成修复用 mask

    检测策略（多通道融合，参照社区最佳实践）：
    1. 亮度异常检测：划痕/折痕通常比周围区域更亮或更暗
    2. 局部方差检测：损伤区域的纹理方差与正常区域不同
    3. 边缘密度检测：划痕是细长的高频边缘特征
    4. 颜色异常检测：霉斑/水渍表现为局部颜色偏移

    参数：
        image: BGR 格式图像 (numpy array)

    返回：
        mask: 灰度 mask，255=检测到的损伤区域，0=正常区域
    """
    h, w = image.shape[:2]
    if h < 16 or w < 16:
        return np.zeros((h, w), dtype=np.uint8)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((h, w), dtype=np.uint8)

    # ── 1. 亮度异常检测：检测划痕和折痕 ──
    # 划痕通常表现为局部亮度突变（白色划痕或深色折痕）
    # 使用中值滤波作为"无损伤"参考，差值大的区域即为损伤
    median_ref = cv2.medianBlur(gray, 21)
    diff = cv2.absdiff(gray, median_ref)
    # 自适应阈值：根据差值分布动态确定阈值
    # 正常区域的差值较小，损伤区域差值较大
    mean_diff = np.mean(diff)
    std_diff = max(np.std(diff), 1.0)
    scratch_thresh = min(mean_diff + 2.5 * std_diff, 60)
    _, scratch_mask = cv2.threshold(diff, scratch_thresh, 255, cv2.THRESH_BINARY)

    # ── 2. 局部方差检测：检测霉斑、水渍、磨损区域 ──
    # 损伤区域的局部方差通常异常（霉斑方差高，磨损方差低）
    # 使用向量化操作替代 Python for 循环，大幅提升性能
    block_size = 16
    # 计算积分图，用于快速计算局部均值和方差
    gray_f = gray.astype(np.float32)
    # 局部均值：使用 boxFilter 快速计算
    local_mean = cv2.boxFilter(gray_f, -1, (block_size, block_size), normalize=True)
    # 局部方差 = E[X^2] - E[X]^2
    local_sq_mean = cv2.boxFilter(gray_f * gray_f, -1, (block_size, block_size), normalize=True)
    var_map = np.maximum(local_sq_mean - local_mean * local_mean, 0)
    # 全局方差统计
    valid_mask = var_map > 0
    if np.any(valid_mask):
        mean_var = np.mean(var_map[valid_mask])
        std_var = max(np.std(var_map[valid_mask]), 1.0)
    else:
        mean_var = 0
        std_var = 1.0
    # 高方差区域（霉斑/污渍）或极低方差区域（严重磨损/褪色）
    high_var_thresh = mean_var + 2.0 * std_var
    low_var_thresh = max(mean_var - 2.0 * std_var, 0)
    var_mask = np.where(
        (var_map > high_var_thresh) | (var_map < low_var_thresh),
        255, 0
    ).astype(np.uint8)

    # ── 3. 边缘密度检测：检测细长划痕 ──
    # 使用拉普拉斯算子检测高频边缘
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    abs_lap = np.abs(laplacian).astype(np.float32)
    # 形态学操作：只保留细长结构（划痕），去除大面积纹理
    # 先用细长核做闭运算连接断裂的划痕
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    # 水平和垂直分别检测
    edge_mask = np.zeros_like(gray, dtype=np.float32)
    for kernel in [kernel_h, kernel_v]:
        closed = cv2.morphologyEx(abs_lap, cv2.MORPH_CLOSE, kernel)
        # 高阈值只保留强边缘（划痕）
        edge_thresh = np.mean(closed) + 3.0 * max(np.std(closed), 1.0)
        edge_thresh = min(edge_thresh, 80)
        _, em = cv2.threshold(closed, edge_thresh, 255, cv2.THRESH_BINARY)
        edge_mask = np.maximum(edge_mask, em.astype(np.float32))
    edge_mask = edge_mask.astype(np.uint8)

    # ── 4. 颜色异常检测：检测霉斑、水渍（颜色偏移） ──
    # 霉斑通常偏绿/偏蓝，水渍偏黄/偏棕
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    color_mask = np.zeros((h, w), dtype=np.uint8)
    # 霉斑：高饱和度 + 偏绿/偏蓝色调
    mold_mask = ((s_ch > 60) & ((h_ch < 30) | (h_ch > 130))) & (v_ch < 200)
    # 水渍/黄斑：高饱和度 + 偏黄色调
    stain_mask = (s_ch > 50) & (h_ch > 15) & (h_ch < 35) & (v_ch < 180)
    color_mask[mold_mask | stain_mask] = 255

    # ── 5. 多通道融合 ──
    # 至少2个通道检测到的区域才认为是损伤（降低误检率）
    vote = scratch_mask.astype(np.int32) // 255 + \
           var_mask.astype(np.int32) // 255 + \
           edge_mask.astype(np.int32) // 255 + \
           color_mask.astype(np.int32) // 255
    # 至少2票的像素认为是损伤
    combined = np.where(vote >= 2, 255, 0).astype(np.uint8)

    # 但对于亮度异常和颜色异常，单独1票也足够可信（它们是强信号）
    combined = np.maximum(combined, np.minimum(scratch_mask, 255))
    combined = np.maximum(combined, np.minimum(color_mask, 255))

    # ── 6. 后处理：去除噪点、连接断裂区域 ──
    # 去除小噪点（面积 < 20 像素的连通域）
    # 使用向量化操作替代 Python for 循环，提升大图性能
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    if num_labels > 1:
        # 构建小面积区域的掩码（向量化）
        areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景（label=0）
        small_labels = np.where(areas < 20)[0] + 1  # +1 因为跳过了背景
        if len(small_labels) > 0:
            # 构建查找表：小面积 label → 0，其他保持不变
            lookup = np.arange(num_labels, dtype=np.int32)
            lookup[small_labels] = 0
            combined = lookup[labels].astype(np.uint8)
            # 重新二值化
            combined = np.where(combined > 0, np.uint8(255), np.uint8(0))

    # 轻微膨胀，确保损伤边缘完全覆盖
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.dilate(combined, kernel_dilate, iterations=1)

    # 高斯模糊使 mask 边缘过渡平滑，避免修复后出现硬边
    combined = cv2.GaussianBlur(combined, (5, 5), 0)
    _, combined = cv2.threshold(combined, 30, 255, cv2.THRESH_BINARY)

    # ── 7. 限制 mask 面积比例，避免误检导致全图被修复 ──
    mask_ratio = np.count_nonzero(combined) / (h * w)
    if mask_ratio > 0.5:
        # 误检过多，只保留最强的信号
        # 重新用更严格的阈值
        _, combined = cv2.threshold(diff, scratch_thresh + 10, 255, cv2.THRESH_BINARY)
        combined = cv2.dilate(combined, kernel_dilate, iterations=1)
        if np.count_nonzero(combined) / (h * w) > 0.4:
            # 仍然太多，可能这张照片损伤太严重，用全图 mask
            combined = np.full((h, w), 255, dtype=np.uint8)

    return combined


def _get_migan_session():
    """获取 MIGAN ONNX 推理会话（懒加载，全局单例，线程安全）"""
    global _MODEL_SESSION, _MODEL_LOADING, _MIGAN_LOAD_FAILED
    while True:
        with _MODEL_LOCK:
            if _MODEL_SESSION is not None:
                return _MODEL_SESSION
            if _MIGAN_LOAD_FAILED:
                return None
            if not _MODEL_LOADING:
                _MODEL_LOADING = True
                break
        # 其他线程正在加载：等待加载完成，而不是返回 None 导致静默降级
        time.sleep(0.05)
    try:
        import onnxruntime as ort
        model_path = os.path.join(_get_app_dir(), "models", _MIGAN_MODEL_FILE)
        if not os.path.isfile(model_path):
            _MIGAN_LOAD_FAILED = True
            return None
        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append(("CUDAExecutionProvider", {
                "device_id": 0,
                "gpu_mem_limit": int(2 * 1024 * 1024 * 1024),  # 2GB 上限，避免与 PowerPaint 争抢显存
                "arena_extend_strategy": "kNextPowerOfTwo",  # 2的幂次分配，减少碎片
                "cudnn_conv_algo_search": "HEURISTIC",  # 启发式选算法：EXHAUSTIVE 穷举测速会造成开局温度/负载尖峰
            }))
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.log_severity_level = 3  # 抑制 Memcpy 警告
        session = ort.InferenceSession(model_path, providers=providers, sess_options=sess_options)
        with _MODEL_LOCK:
            _MODEL_SESSION = session
            return _MODEL_SESSION
    except Exception as e:
        import traceback
        traceback.print_exc()
        _MIGAN_LOAD_FAILED = True
        return None
    finally:
        with _MODEL_LOCK:
            _MODEL_LOADING = False


def _migan_available():
    """检测 MIGAN 模型是否可用"""
    model_path = os.path.join(_get_app_dir(), "models", _MIGAN_MODEL_FILE)
    return os.path.isfile(model_path)


def _migan_inpaint(image, mask):
    """使用 MIGAN AI 模型进行图像修复

    核心策略：
    1. 将完整图像+反转mask传给 MIGAN ONNX Pipeline
    2. Pipeline 内部自动裁剪、推理、后处理、粘贴回原图
    3. 外部只取 mask 区域及附近过渡带的 AI 结果，其余强制保留原图
       这确保了：无论 Pipeline 内部如何处理，非修复区域像素零损失
    """
    session = _get_migan_session()
    if session is None:
        return None

    h, w = image.shape[:2]
    if h < 8 or w < 8:
        return None

    # 检查 mask 是否有内容
    if not np.any(mask):
        return None

    # ── mask 预处理 ──
    # 1. 轻微膨胀 mask（约3像素），确保完全覆盖要移除的物体边缘
    #    用户手动画笔可能遗漏边缘像素，膨胀可弥补这一误差
    #    MIGAN pipeline 内部的 max_pool2d 膨胀只影响混合过渡带，
    #    不影响模型实际修复的区域，因此外部膨胀是必要的
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)

    # 2. 确保 mask 严格二值（0 或 255，无中间值）
    mask_clean = np.where(mask_dilated > 0, np.uint8(255), np.uint8(0))

    # MIGAN ONNX Pipeline 的 mask 约定：255=保留(已知区域), 0=修复(未知区域)
    # 我们的 mask: 255=要修复, 0=保留，所以需要反转
    mask_inverted = 255 - mask_clean

    # 准备输入：image 为 (1,3,H,W) uint8 BGR→RGB，mask 为 (1,1,H,W) uint8
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_nchw = np.transpose(img_rgb, (2, 0, 1))[np.newaxis].astype(np.uint8)
    mask_nchw = mask_inverted[np.newaxis, np.newaxis].astype(np.uint8)

    feed = {"image": img_nchw, "mask": mask_nchw}
    output = session.run(None, feed)[0]

    # ── 推理后立即释放 ONNX Runtime 的 GPU 显存 ──
    # ONNX Runtime CUDA EP 的显存不会自动归还给 PyTorch 缓存池，
    # 需要显式清理，否则显存会随消除次数累加
    del feed, img_nchw, mask_nchw
    _release_gpu_memory()

    # 输出为 (1,3,H,W) uint8 RGB
    result = output[0]
    result = np.transpose(result, (1, 2, 0))
    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)

    # 验证输出通道数：确保为 3 通道 RGB
    if len(result.shape) == 2:
        # 灰度图转 RGB
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)
    elif result.shape[2] == 4:
        # RGBA 转 RGB
        result = result[:, :, :3]
    elif result.shape[2] == 1:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)

    # 验证输出尺寸与输入一致
    if result.shape[0] != h or result.shape[1] != w:
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)

    # 转回 BGR
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    # ── 关键步骤：只取 mask 区域的 AI 结果，其余保留原图 ──
    # MIGAN pipeline 对大图可能在远离 mask 的区域也产生微小变化，
    # 这在连续修复时会累积误差。因此用原图作为基底，只替换 mask 区域。
    #
    # 混合策略：
    # - mask 中心区域（距离 >= feather_width）：100% AI 结果
    # - mask 边缘过渡带（0 < 距离 < feather_width）：AI 结果与原图渐变混合
    # - mask 外区域（距离 = 0）：100% 原图
    #
    # 这样既利用了 AI 修复能力，又保证了非修复区域零损失
    dist = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 5)
    # 过渡带宽度：mask 边缘附近渐变混合到原图
    feather_width = max(3.0, min(h, w) / 100.0)
    # alpha: 1 = AI 结果, 0 = 原图
    alpha = np.clip(dist / feather_width, 0, 1)
    # mask 区域内至少 70% AI 结果，边缘渐变混合到原图
    alpha = np.where(mask_clean > 0, np.maximum(alpha, 0.7), alpha)
    alpha_3 = cv2.merge([alpha, alpha, alpha])

    blended = result_bgr.astype(np.float32) * alpha_3 + image.astype(np.float32) * (1 - alpha_3)
    output_img = np.clip(blended, 0, 255).astype(np.uint8)

    # ── 矩匹配色差校正 ──
    # MIGAN 修复区域可能存在与周围环境的色差，需要校正
    mask_orig = mask  # 原始 mask（未膨胀）
    env_band_width = max(5, int(min(h, w) / 80))
    env_outer = cv2.dilate(mask_orig, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (env_band_width * 2 + 1, env_band_width * 2 + 1)))
    env_band = cv2.subtract(env_outer, mask_orig)

    if np.any(env_band) and np.any(mask_orig):
        output_f = output_img.astype(np.float32)
        for c in range(3):
            env_pixels = image[env_band > 0, c].astype(np.float32)
            ai_pixels = output_f[mask_orig > 0, c]
            if len(env_pixels) > 10 and len(ai_pixels) > 10:
                env_mean = env_pixels.mean()
                env_std = max(env_pixels.std(), 1.0)
                ai_mean = ai_pixels.mean()
                ai_std = max(ai_pixels.std(), 1.0)
                mask_region = mask_orig > 0
                channel_data = output_f[:, :, c]
                corrected = (channel_data[mask_region] - ai_mean) * (env_std / ai_std) + env_mean
                # 70% 校正 + 30% 保留原始，避免过度校正导致纹理丢失
                original = channel_data[mask_region].copy()
                channel_data[mask_region] = corrected * 0.7 + original * 0.3
        output_img = np.clip(output_f, 0, 255).astype(np.uint8)

    return output_img


# ── 中文提示词翻译字典 ──
# PowerPaint 基于 Stable Diffusion 1.5 训练，只理解英文提示词。
# 用户输入中文提示词（如"一只可爱的猫咪"）时，模型完全无法理解，
# 导致生成结果与提示词无关。此字典将常见中文提示词翻译为英文。
# 参照社区最佳实践（CSDN/Reddit 多篇实战总结）：
# - 翻译后的英文提示词应包含具体的视觉描述
# - 不要使用抽象概念，要描述颜色、纹理、姿态等可验证的视觉特征
# - 翻译后自动追加质量增强词，提升生成效果
_CN_TO_EN_DICT = {
    # ── 动物 ──
    "猫": "cat", "猫咪": "cute cat", "小猫": "kitten", "小狗": "puppy", "狗": "dog",
    "兔子": "rabbit", "鸟": "bird", "鱼": "fish", "蝴蝶": "butterfly",
    "马": "horse", "鹿": "deer", "狐狸": "fox", "熊猫": "panda",
    "老虎": "tiger", "狮子": "lion", "大象": "elephant", "猴子": "monkey",
    "蛇": "snake", "龙": "dragon", "鹦鹉": "parrot", "猫头鹰": "owl",
    "海豚": "dolphin", "企鹅": "penguin", "松鼠": "squirrel", "仓鼠": "hamster",
    # ── 物品 ──
    "花": "flower", "花瓶": "vase with flowers", "树": "tree", "草": "grass",
    "云": "cloud", "太阳": "sun", "月亮": "moon", "星星": "stars",
    "书": "book", "杯子": "cup", "瓶子": "bottle", "碗": "bowl",
    "椅子": "chair", "桌子": "table", "沙发": "sofa", "床": "bed",
    "灯": "lamp", "蜡烛": "candle", "钟": "clock", "镜子": "mirror",
    "伞": "umbrella", "帽子": "hat", "眼镜": "glasses", "手表": "watch",
    "手机": "smartphone", "相机": "camera", "吉他": "guitar", "钢琴": "piano",
    "汽车": "car", "自行车": "bicycle", "飞机": "airplane", "船": "boat",
    "房子": "house", "城堡": "castle", "桥": "bridge", "塔": "tower",
    # ── 食物 ──
    "蛋糕": "cake", "面包": "bread", "苹果": "apple", "香蕉": "banana",
    "咖啡": "coffee cup", "茶": "tea cup", "酒": "wine glass", "冰淇淋": "ice cream",
    "披萨": "pizza", "汉堡": "hamburger", "寿司": "sushi", "面条": "noodles",
    "水果": "fruit", "巧克力": "chocolate", "饼干": "cookies",
    # ── 人物 ──
    "女孩": "girl", "男孩": "boy", "女人": "woman", "男人": "man",
    "老人": "old person", "小孩": "child", "婴儿": "baby",
    "公主": "princess", "王子": "prince", "天使": "angel",
    "武士": "samurai", "骑士": "knight", "仙女": "fairy",
    # ── 场景 ──
    "天空": "sky", "海洋": "ocean", "山": "mountain", "湖": "lake",
    "森林": "forest", "沙漠": "desert", "雪": "snow", "雨": "rain",
    "彩虹": "rainbow", "瀑布": "waterfall", "日落": "sunset", "日出": "sunrise",
    "花园": "garden", "海滩": "beach", "城市": "city", "村庄": "village",
    # ── 颜色（单字，必须放在属性前面，确保"红花"中"红"能被匹配） ──
    "红": "red", "蓝": "blue", "绿": "green", "黄": "yellow",
    "白": "white", "黑": "black", "紫": "purple", "粉": "pink",
    "橙": "orange", "金": "golden", "灰": "gray", "棕": "brown",
    "青": "cyan", "银": "silver",
    # ── 颜色（双字） ──
    "红色": "red", "蓝色": "blue", "绿色": "green", "黄色": "yellow",
    "白色": "white", "黑色": "black", "金色": "golden", "紫色": "purple",
    "粉色": "pink", "橙色": "orange", "灰色": "gray", "棕色": "brown",
    "青色": "cyan", "银色": "silver",
    # ── 大小/数量 ──
    "大": "large big", "小": "small little tiny", "一": "a",
    "一只": "a", "一朵": "a", "一个": "a", "一棵": "a", "一条": "a",
    "一把": "a", "一杯": "a", "一片": "a", "一座": "a",
    # ── 风格/属性 ──
    "可爱": "cute adorable", "毛茸茸": "fluffy furry",
    "漂亮": "beautiful", "美丽": "beautiful", "好看": "good-looking",
    "坐": "sitting", "站": "standing", "跑": "running", "飞": "flying",
    "睡觉": "sleeping", "微笑": "smiling",
    "木质": "wooden", "石头": "stone", "金属": "metal",
    "大理石": "marble", "玻璃": "glass", "丝绸": "silk",
    "复古": "vintage retro", "现代": "modern", "古典": "classical",
    "卡通": "cartoon style", "写实": "realistic photorealistic",
    # ── 常见组合短语（优先匹配长词组） ──
    "小红花": "small red flower, red petals, vibrant red",
    "小黄花": "small yellow flower, yellow petals, bright yellow",
    "小蓝花": "small blue flower, blue petals, vivid blue",
    "小白花": "small white flower, white petals, pure white",
    "一朵小红花": "a small red flower, red petals, vibrant red color",
    "一朵小黄花": "a small yellow flower, yellow petals, bright yellow color",
    "一朵花": "a beautiful flower, colorful petals",
    "一只可爱的猫咪": "a cute cat, fluffy fur, big eyes, adorable",
    "一只小狗": "a small dog, cute puppy",
    "蓝天白云": "blue sky with white clouds",
    "绿草地": "green grass meadow",
    "红花": "red flower, red petals",
    "黄花": "yellow flower, yellow petals",
    "蓝花": "blue flower, blue petals",
    "白花": "white flower, white petals",
    "红玫瑰": "red rose, red petals, romantic",
    "白玫瑰": "white rose, white petals, elegant",
    "红苹果": "red apple, shiny red skin",
    "青苹果": "green apple, fresh green skin",
}

# 注意：官方 app.py 中 fill 模式的 prompt 不追加任何质量词
# 追加 "well-lit, natural, coherent with surroundings" 等词会分散
# 模型对用户 prompt 的注意力，导致生成结果不遵照提示词
_FILL_QUALITY_SUFFIX = ""


def _translate_prompt_to_english(prompt):
    """将中文提示词翻译为英文

    PowerPaint 基于 SD1.5 训练，只理解英文。用户输入中文时，
    需要翻译为英文才能让模型正确理解。

    策略：
    1. 检测提示词是否包含中文字符
    2. 如果是纯英文，直接返回
    3. 如果包含中文：
       a. 先尝试完整匹配翻译字典
       b. 使用贪心最长匹配逐段翻译
       c. 将颜色词提到最前面强调（SD模型对前置词更敏感）
       d. 如果无法翻译，保留原文并添加提示
    """
    if not prompt or not prompt.strip():
        return prompt

    prompt = prompt.strip()

    # 检测是否包含中文字符
    has_chinese = any('\u4e00' <= ch <= '\u9fff' for ch in prompt)

    if not has_chinese:
        # 纯英文提示词，直接返回
        return prompt

    # 尝试完整匹配
    if prompt in _CN_TO_EN_DICT:
        return _CN_TO_EN_DICT[prompt] + _FILL_QUALITY_SUFFIX

    # ── 贪心最长匹配翻译 ──
    # 从左到右扫描，每次匹配字典中最长的词组
    # 这比 str.replace 更准确，不会出现"一朵花"抢先匹配导致"红"丢失的问题
    result_tokens = []  # 翻译后的英文片段列表
    color_tokens = []   # 颜色相关的翻译片段（需要前置强调）
    i = 0
    n = len(prompt)

    # 按长度降序排列字典 key，贪心匹配时优先尝试长词组
    sorted_keys = sorted(_CN_TO_EN_DICT.keys(), key=len, reverse=True)

    while i < n:
        matched = False
        # 跳过空白和中文助词
        if prompt[i] in ' \t\n':
            i += 1
            continue
        # 跳过中文助词（的、了、吗等）
        if prompt[i] in '了吗呢啊呀吧在一和与及从到被把让给的':
            i += 1
            continue

        # 尝试从当前位置匹配最长的词组
        for cn_word in sorted_keys:
            if prompt[i:i + len(cn_word)] == cn_word:
                en_word = _CN_TO_EN_DICT[cn_word]
                # 检测是否为颜色词（颜色词需要前置强调）
                is_color = cn_word in (
                    "红", "蓝", "绿", "黄", "白", "黑", "紫", "粉", "橙", "金", "灰", "棕", "青", "银",
                    "红色", "蓝色", "绿色", "黄色", "白色", "黑色", "金色", "紫色", "粉色", "橙色", "灰色", "棕色", "青色", "银色",
                    "小红花", "小黄花", "小蓝花", "小白花",
                    "红花", "黄花", "蓝花", "白花",
                    "红玫瑰", "白玫瑰", "红苹果", "青苹果",
                    "一朵小红花", "一朵小黄花",
                )
                if is_color:
                    color_tokens.append(en_word)
                else:
                    result_tokens.append(en_word)
                i += len(cn_word)
                matched = True
                break

        if not matched:
            # 当前字符无法翻译
            ch = prompt[i]
            if '\u4e00' <= ch <= '\u9fff':
                # 中文字符无法翻译，跳过
                i += 1
            else:
                # 非中文字符（英文、数字、标点），保留
                # 收集连续的非中文片段
                j = i
                while j < n and not ('\u4e00' <= prompt[j] <= '\u9fff'):
                    j += 1
                result_tokens.append(prompt[i:j].strip())
                i = j

    # ── 组装最终提示词 ──
    # 关键优化：颜色词前置！
    # SD 模型对提示词前部的词更敏感（cross-attention 权重前高后低）
    # "red flower" 比 "flower red" 更容易生成红色花朵
    # 社区经验：将最重要的视觉属性（颜色）放在最前面
    all_tokens = color_tokens + result_tokens
    translated = ', '.join(t for t in all_tokens if t.strip())

    if translated:
        return translated + _FILL_QUALITY_SUFFIX

    # 无法翻译，保留原文但添加英文提示让模型尝试理解
    return prompt + " (please generate as described)"


def _pp_infer_log(msg):
    """PowerPaint 推理诊断日志，写入用户主目录下的日志文件"""
    try:
        log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_infer_debug.log")
        with open(log_path, "a", encoding="utf-8") as f:
            from datetime import datetime
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


# ─────────────── C13: PowerPaint 推理各阶段拆分（纯搬移，行为不变） ───────────────

def _pp_prepare_inputs(image, mask, mode, v_expansion, h_expansion, interrupted_check):
    """Step 1-2：缩放原图 / outpaint 扩展画布 / mask 预处理 / 边缘镜像填充"""
    from PIL import Image as PILImage
    h, w = image.shape[:2]

    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = PILImage.fromarray(img_rgb)

    if mode == "outpaint" and (v_expansion > 1.0 or h_expansion > 1.0):
        # outpainting: 短边=512
        if w < h:
            pil_image = pil_image.resize((512, int(h / w * 512)), PILImage.BILINEAR)
        else:
            pil_image = pil_image.resize((int(w / h * 512), 512), PILImage.BILINEAR)
    else:
        # 非 outpainting: 短边=640
        if w < h:
            pil_image = pil_image.resize((640, int(h / w * 640)), PILImage.BILINEAR)
        else:
            pil_image = pil_image.resize((int(w / h * 640), 640), PILImage.BILINEAR)

    # 记录缩放后的尺寸，用于 padding 裁剪和最终 resize
    resized_w, resized_h = pil_image.size  # PIL size: (width, height)

    _outpaint = False
    need_pad = False  # 边缘镜像填充标志，非 outpaint 分支可能设置
    pad_pixels = 0
    h_pad, w_pad = 0, 0
    # 后处理中使用，默认使用原始 mask；非 outpaint 分支会重新赋值
    mask_clean = mask.copy()

    if interrupted_check() or _APP_CLOSING:
        _pp_infer_log("Step2 前被中断，返回")
        return None

    if mode == "outpaint" and (v_expansion > 1.0 or h_expansion > 1.0):
        _outpaint = True
        o_W, o_H = pil_image.size  # PIL size: (width, height)
        c_W = int(h_expansion * o_W)
        c_H = int(v_expansion * o_H)

        # 扩展画布：灰色填充 + 原图居中
        expand_img = np.ones((c_H, c_W, 3), dtype=np.uint8) * 127
        original_img = np.array(pil_image)  # RGB numpy array
        y_off = int((c_H - o_H) / 2.0)
        x_off = int((c_W - o_W) / 2.0)
        expand_img[y_off:y_off + o_H, x_off:x_off + o_W, :] = original_img

        # 扩展 mask：3通道 RGB，blurry_gap=10
        blurry_gap = 10
        expand_mask = np.ones((c_H, c_W, 3), dtype=np.uint8) * 255
        if v_expansion == 1.0 and h_expansion != 1.0:
            expand_mask[y_off:y_off + o_H,
                        x_off + blurry_gap:x_off + o_W - blurry_gap, :] = 0
        elif v_expansion != 1.0 and h_expansion != 1.0:
            expand_mask[y_off + blurry_gap:y_off + o_H - blurry_gap,
                        x_off + blurry_gap:x_off + o_W - blurry_gap, :] = 0
        elif v_expansion != 1.0 and h_expansion == 1.0:
            expand_mask[y_off + blurry_gap:y_off + o_H - blurry_gap,
                        x_off:x_off + o_W, :] = 0

        # 官方：替换 image 和 mask
        pil_image = PILImage.fromarray(expand_img)
        pil_mask = PILImage.fromarray(expand_mask)
    else:
        # 非 outpaint: 使用用户涂抹的 mask
        # ⚠️ 关键修复：mask 必须先缩放到与 pil_image 相同的尺寸，
        # 再做膨胀/模糊/阈值化，否则 mask 和 image 尺寸不匹配
        mask_pil = PILImage.fromarray(mask)
        mask_pil = mask_pil.resize((resized_w, resized_h), PILImage.NEAREST)
        mask_resized = np.array(mask_pil.convert("L"))

        # mask 预处理：膨胀 + 模糊 + 阈值化（在缩放后的尺寸上操作）
        mask_area = np.count_nonzero(mask_resized)
        img_area = mask_resized.shape[0] * mask_resized.shape[1]
        mask_ratio = mask_area / img_area if img_area > 0 else 0
        if mask_ratio < 0.05:
            dilate_size = 5
        elif mask_ratio > 0.20:
            dilate_size = 2
        else:
            dilate_size = 3
        # C10: 按 mask 周边边缘复杂度自适应——周边环带（膨胀10px）梯度方差大
        # 说明纹理密集/线条复杂，水印边缘易残留，适当加大膨胀与羽化
        try:
            _ring_dilated = cv2.dilate(mask_resized, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (21, 21)))
            _ring_band = cv2.subtract(_ring_dilated, mask_resized)
            _edge_complex = False
            if np.any(_ring_band):
                _gray_env = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2GRAY)
                _grad_env = np.abs(cv2.Laplacian(_gray_env, cv2.CV_32F))
                _gvals = _grad_env[_ring_band > 0]
                if _gvals.size > 0:
                    _edge_complex = float(_gvals.var()) > 800.0
        except Exception:
            _edge_complex = False
        if _edge_complex:
            dilate_size = min(dilate_size + 1, 7)
        _blur_k = 5 if _edge_complex else 3  # 复杂边缘羽化 +2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size * 2 + 1, dilate_size * 2 + 1))
        mask_dilated = cv2.dilate(mask_resized, kernel, iterations=1)
        mask_dilated = cv2.GaussianBlur(mask_dilated, (_blur_k, _blur_k), 0)
        mask_clean = np.where(mask_dilated > 30, np.uint8(255), np.uint8(0))
        pil_mask = PILImage.fromarray(mask_clean)

        # 边缘镜像填充（仅当 mask 触及边缘时）
        # 注意：必须在缩放后的图像上做 padding，否则会绕过缩放导致推理尺寸过大
        need_pad = False
        # 自适应 padding 大小：约为短边的 5%，最少 16 像素，最多 48 像素
        pad_pixels = max(16, min(48, int(min(resized_h, resized_w) * 0.05)))
        if np.any(mask_clean[:pad_pixels, :]) or np.any(mask_clean[-pad_pixels:, :]) or \
           np.any(mask_clean[:, :pad_pixels]) or np.any(mask_clean[:, -pad_pixels:]):
            need_pad = True

        if need_pad:
            # 在缩放后的 pil_image 上做 padding，而非原始 img_rgb
            img_resized_rgb = np.array(pil_image)  # 缩放后的 RGB numpy
            img_rgb_padded = cv2.copyMakeBorder(img_resized_rgb, pad_pixels, pad_pixels,
                                                 pad_pixels, pad_pixels,
                                                 cv2.BORDER_REFLECT_101)
            # mask 也需要先缩放到与 pil_image 相同的尺寸再 padding
            mask_resized = np.array(pil_mask.convert("L"))  # 缩放后的灰度 mask
            mask_padded = cv2.copyMakeBorder(mask_resized, pad_pixels, pad_pixels,
                                              pad_pixels, pad_pixels,
                                              cv2.BORDER_CONSTANT, value=0)
            pil_image = PILImage.fromarray(img_rgb_padded)
            pil_mask = PILImage.fromarray(mask_padded)
            h_pad, w_pad = img_rgb_padded.shape[:2]
        else:
            # 未做 padding，h_pad/w_pad 为缩放后的图像尺寸
            h_pad, w_pad = resized_h, resized_w

    return (pil_image, pil_mask, mask_clean, resized_w, resized_h,
            _outpaint, need_pad, pad_pixels, h_pad, w_pad)


def _pp_build_prompts(mode, prompt, negative_prompt):
    """Step 4: add_task —— 构造 promptA/B, negative_promptA/B（官方 add_task 逻辑）"""
    if mode in ("remove", "outpaint"):
        # object-removal / image-outpainting: 严格遵循官方
        pos_prefix = "empty scene blur " + prompt.strip()
        # 负提示词：排除对象和低质量特征，引导模型生成干净的背景
        neg_base = "worst quality, low quality, normal quality"
        neg_prefix = negative_prompt.strip() + ", " + neg_base if negative_prompt.strip() else neg_base
        promptA = pos_prefix + " P_ctxt"
        promptB = pos_prefix + " P_ctxt"
        negative_promptA = neg_prefix + " P_obj"
        negative_promptB = neg_prefix + " P_obj"

    elif mode == "restore":
        # 老照片修复：不能用 "empty scene blur"（会让模型倾向于生成空白/模糊区域）
        pos_prefix = "high quality, detailed, clear " + prompt.strip()
        neg_base = "worst quality, blurry, artifacts, scratches, spots, stains, damaged, noise"
        neg_prefix = negative_prompt.strip() + ", " + neg_base if negative_prompt.strip() else neg_base
        promptA = pos_prefix + " P_ctxt"
        promptB = pos_prefix + " P_ctxt"
        negative_promptA = neg_prefix + " P_obj"
        negative_promptB = neg_prefix + " P_obj"

    elif mode == "shape":
        pos_prefix = prompt.strip() if prompt.strip() else "a natural object"
        neg_prefix = negative_prompt.strip() + ", worst quality, low quality, normal quality, bad quality, blurry " if negative_prompt.strip() else "worst quality, low quality, normal quality, bad quality, blurry "
        promptA = pos_prefix + " P_shape"
        promptB = pos_prefix + " P_ctxt"
        negative_promptA = neg_prefix + "P_shape"
        negative_promptB = neg_prefix + "P_ctxt"

    else:  # mode == "fill"
        # 中文提示词自动翻译为英文
        translated_prompt = _translate_prompt_to_english(prompt)
        pos_prefix = translated_prompt.strip() if translated_prompt.strip() else "a natural object"
        neg_prefix = negative_prompt.strip() + ", worst quality, low quality, normal quality, bad quality, blurry " if negative_prompt.strip() else "worst quality, low quality, normal quality, bad quality, blurry "
        promptA = pos_prefix + " P_obj"
        promptB = pos_prefix + " P_obj"
        negative_promptA = neg_prefix + "P_obj"
        negative_promptB = neg_prefix + "P_obj"

    return promptA, promptB, negative_promptA, negative_promptB


def _pp_select_params(mode, mask_ratio_8):
    """Step 5 参数选择：返回 (pp_strength, n_steps, g_scale)

    推理参数：社区优化值（官方默认 45 步，但 25 步已足够且速度提升约 44%）
    A2: 8对齐后按最终 mask 面积占比自适应步数 —— 占比 <2% 的小涂抹降为 20 步
    """
    _small_area = mask_ratio_8 < 0.02
    if mode == "outpaint":
        pp_strength = 1.0
        n_steps = 25  # 社区优化：从 45 降至 25，速度提升约 44%
        g_scale = 7.5
    elif mode == "fill":
        pp_strength = 1.0
        n_steps = 20 if _small_area else 25
        g_scale = 8.0  # 官方默认7.5，提高至8.0增强对prompt的遵循度（9.0过高易产生伪影）
    elif mode == "remove":
        pp_strength = 1.0
        n_steps = 20 if _small_area else 25
        g_scale = 7.5
    elif mode == "restore":
        # ⚠️ 关键修复：strength 必须为 1.0（strength<1.0 时去噪步数不足，输出模糊）
        pp_strength = 1.0
        n_steps = 30  # 老照片修复需要更多步数恢复细节
        g_scale = 8.0
    elif mode == "shape":
        pp_strength = 1.0
        n_steps = 20 if _small_area else 25
        g_scale = 7.5
    else:
        pp_strength = 1.0
        n_steps = 20 if _small_area else 25
        g_scale = 7.5
    return pp_strength, n_steps, g_scale


def _pp_finalize_result(output_rgb, image, mask, mode, _outpaint,
                        need_pad, pad_pixels, resized_w, resized_h,
                        w, h, v_expansion, h_expansion, one_click_restore,
                        w_pad=0, h_pad=0):
    """Step 7: 后处理 —— resize 回原尺寸 / 回贴精化 / 色差校正 / 锐化，返回 BGR 结果"""
    # outpaint: 官方无特殊后处理，直接返回混合结果
    # 只需将结果转回 BGR 并拉伸回原始分辨率
    if _outpaint:
        output_img = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
        # 将结果拉伸回原始分辨率下的扩展尺寸
        target_w = int(w * h_expansion)
        target_h = int(h * v_expansion)
        if output_img.shape[1] != target_w or output_img.shape[0] != target_h:
            output_img = cv2.resize(output_img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        # outpaint 色差校正：扩展区域与原图边界可能存在色差
        out_mask = np.zeros((target_h, target_w), dtype=np.uint8)
        y_off_orig = int((target_h - h) / 2.0)
        x_off_orig = int((target_w - w) / 2.0)
        out_mask[:y_off_orig, :] = 255  # 上方扩展
        out_mask[y_off_orig + h:, :] = 255  # 下方扩展
        out_mask[:, :x_off_orig] = 255  # 左侧扩展
        out_mask[:, x_off_orig + w:] = 255  # 右侧扩展

        if np.any(out_mask) and np.count_nonzero(out_mask) < target_h * target_w * 0.8:
            env_band_width = max(5, int(min(target_h, target_w) / 80))
            env_outer = cv2.dilate(out_mask, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (env_band_width * 2 + 1, env_band_width * 2 + 1)))
            env_band = cv2.subtract(env_outer, out_mask)

            if np.any(env_band):
                output_f = output_img.astype(np.float32)
                for c in range(3):
                    env_pixels = output_f[:, :, c][env_band > 0]
                    ai_pixels = output_f[:, :, c][out_mask > 0]
                    if len(env_pixels) > 10 and len(ai_pixels) > 10:
                        env_mean = env_pixels.mean()
                        env_std = max(env_pixels.std(), 1.0)
                        ai_mean = ai_pixels.mean()
                        ai_std = max(ai_pixels.std(), 1.0)
                        mask_region = out_mask > 0
                        channel_data = output_f[:, :, c]
                        corrected = (channel_data[mask_region] - ai_mean) * (env_std / ai_std) + env_mean
                        # 70% 校正 + 30% 保留原始，避免过度校正导致纹理丢失
                        original = channel_data[mask_region].copy()
                        channel_data[mask_region] = corrected * 0.7 + original * 0.3
                output_img = np.clip(output_f, 0, 255).astype(np.uint8)

        return output_img

    # 非 outpaint: resize 回原始尺寸 + 色差校正 + 锐化
    # 如果做了边缘镜像填充，先裁剪
    if need_pad:
        if output_rgb.shape[1] != w_pad or output_rgb.shape[0] != h_pad:
            output_rgb = cv2.resize(output_rgb, (w_pad, h_pad), interpolation=cv2.INTER_LINEAR)
        # 裁剪掉 padding，恢复到缩放后的尺寸（resized_w x resized_h）
        output_rgb = output_rgb[pad_pixels:pad_pixels + resized_h, pad_pixels:pad_pixels + resized_w]
    elif output_rgb.shape[1] != w or output_rgb.shape[0] != h:
        output_rgb = cv2.resize(output_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    result_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

    # resize 回原始尺寸（缩放 + padding 裁剪后，result_bgr 可能与原始尺寸不同）
    # 使用 LANCZOS4 高质量插值，避免放大时产生锯齿和模糊
    if result_bgr.shape[1] != w or result_bgr.shape[0] != h:
        result_bgr = cv2.resize(result_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # B5: 回贴精化（仅当推理在降采样图上进行时需要）
    if (resized_w < w - 8 or resized_h < h - 8) and np.any(mask):
        try:
            mask_u8 = np.where(mask > 0, np.uint8(255), np.uint8(0))
            dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
            feather_width = max(3.0, min(h, w) / 100.0)
            alpha = np.clip(dist / feather_width, 0, 1)
            # mask 区域内至少 70% AI 结果，边缘渐变混合到原图
            alpha = np.where(mask_u8 > 0, np.maximum(alpha, 0.7), alpha)
            alpha_3 = cv2.merge([alpha, alpha, alpha]).astype(np.float32)

            src_f = result_bgr.astype(np.float32)
            if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
                refined = cv2.ximgproc.guidedFilter(
                    image.astype(np.float32), src_f, 8, 1e-3)
            else:
                refined = cv2.bilateralFilter(result_bgr, 9, 30, 7).astype(np.float32)

            # 仅过渡带（0<alpha<1）使用精化结果，mask 内部/外部不受影响
            band = (alpha > 0.02) & (alpha < 0.98)
            if np.any(band):
                src_f[band] = refined[band]
            blended = src_f * alpha_3 + image.astype(np.float32) * (1 - alpha_3)
            result_bgr = np.clip(blended, 0, 255).astype(np.uint8)
        except Exception:
            pass  # 精化失败时保留原有回贴结果

    # 矩匹配校正色差（fill 模式跳过）
    # ⚠️ 使用原始尺寸的 mask（函数参数 mask），因为 result_bgr 和 image 都是原始尺寸
    if mode != "fill":
        mask_orig = mask  # 原始尺寸的 mask
        env_band_width = max(5, int(min(h, w) / 80))
        env_outer = cv2.dilate(mask_orig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (env_band_width*2+1, env_band_width*2+1)))
        env_band = cv2.subtract(env_outer, mask_orig)

        if np.any(env_band) and np.any(mask_orig):
            result_f = result_bgr.astype(np.float32)
            for c in range(3):
                env_pixels = image[env_band > 0, c].astype(np.float32)
                ai_pixels = result_f[mask_orig > 0, c]
                if len(env_pixels) > 10 and len(ai_pixels) > 10:
                    env_mean = env_pixels.mean()
                    env_std = max(env_pixels.std(), 1.0)
                    ai_mean = ai_pixels.mean()
                    ai_std = max(ai_pixels.std(), 1.0)
                    mask_region = mask_orig > 0
                    channel_data = result_f[:, :, c]
                    corrected = (channel_data[mask_region] - ai_mean) * (env_std / ai_std) + env_mean
                    # 70% 校正 + 30% 保留原始，避免过度校正导致纹理丢失
                    original = channel_data[mask_region].copy()
                    channel_data[mask_region] = corrected * 0.7 + original * 0.3
            result_bgr = np.clip(result_f, 0, 255).astype(np.uint8)

    # 老照片修复额外后处理
    if mode == "restore":
        mask_orig = mask
        if one_click_restore:
            # 锐化：Unsharp Mask，增强修复区域的细节（一键修复锐化强度略低）
            gaussian = cv2.GaussianBlur(result_bgr, (0, 0), 0.9)
            sharpened = cv2.addWeighted(result_bgr, 1.4, gaussian, -0.4, 0)
            alpha_s = np.where(mask_orig > 0, 0.5, 0.0).astype(np.float32)
            alpha_s3 = cv2.merge([alpha_s, alpha_s, alpha_s])
            result_bgr = np.clip(
                sharpened.astype(np.float32) * alpha_s3 + result_bgr.astype(np.float32) * (1 - alpha_s3),
                0, 255).astype(np.uint8)
        else:
            gaussian = cv2.GaussianBlur(result_bgr, (0, 0), 0.8)
            sharpened = cv2.addWeighted(result_bgr, 1.3, gaussian, -0.3, 0)
            alpha_s = np.where(mask_orig > 0, 0.4, 0.0).astype(np.float32)
            alpha_s3 = cv2.merge([alpha_s, alpha_s, alpha_s])
            result_bgr = np.clip(
                sharpened.astype(np.float32) * alpha_s3 + result_bgr.astype(np.float32) * (1 - alpha_s3),
                0, 255).astype(np.uint8)

    elif mode in ("remove", "shape"):
        # remove/shape 模式：中度锐化修复区域，增强细节
        mask_orig = mask
        gaussian = cv2.GaussianBlur(result_bgr, (0, 0), 0.7)
        sharpened = cv2.addWeighted(result_bgr, 1.25, gaussian, -0.25, 0)
        alpha_s = np.where(mask_orig > 0, 0.35, 0.0).astype(np.float32)
        alpha_s3 = cv2.merge([alpha_s, alpha_s, alpha_s])
        result_bgr = np.clip(
            sharpened.astype(np.float32) * alpha_s3 + result_bgr.astype(np.float32) * (1 - alpha_s3),
            0, 255).astype(np.uint8)

    return result_bgr


def _powerpaint_inpaint(image, mask, mode="remove", prompt="", negative_prompt="",
                        fitting_degree=1.0, v_expansion=1.0, h_expansion=1.0,
                        one_click_restore=False, interruption_check=None):
    """使用 PowerPaint V1 模型进行图像修复

    严格逐行对齐官方 app.py 的 predict 方法和 add_task 函数：
    https://github.com/open-mmlab/PowerPaint/blob/main/app.py

    官方 predict 流程（V1 版本）：
    1. 缩放原图（outpainting 短边=512，其他短边=640）
    2. outpainting: 创建扩展画布 + 扩展 mask
    3. 8对齐
    4. add_task: 构造 promptA/B, negative_promptA/B
    5. pipeline 推理
    6. 官方混合: GaussianBlur mask + alpha blend

    支持模式：
    - "remove":   纯净消除（P_ctxt），无痕移除水印/物体
    - "fill":     文本引导填充（P_obj），生成指定内容
    - "shape":    形状引导填充（P_shape + P_ctxt），按mask形状生成
    - "outpaint": 图像扩展（P_ctxt），扩展图像边界
    - "restore":  老照片修复（P_ctxt + 低strength），修复划痕/破损

    返回：修复后的 BGR 图像，失败返回 None
    """
    pipeline = _get_powerpaint_pipeline()
    if pipeline is None:
        _pp_infer_log("pipeline 为 None，返回")
        return None

    # 中断检查辅助函数
    def _interrupted():
        return interruption_check is not None and interruption_check()

    h, w = image.shape[:2]
    if h < 8 or w < 8:
        _pp_infer_log(f"图像太小 {w}x{h}，返回")
        return None

    if not np.any(mask) and mode != "outpaint":
        _pp_infer_log("mask 为空且非 outpaint 模式，返回")
        return None

    try:
        import torch
        from PIL import Image as PILImage, ImageFilter

        # 初始化 mask_clean（后处理中使用），默认使用原始 mask
        # 非 outpaint 分支会重新赋值为缩放后处理过的版本
        mask_clean = mask.copy()

        # C13: Step 1-2 已拆分到 _pp_prepare_inputs（缩放/outpaint 画布/mask 预处理/填充）
        prep = _pp_prepare_inputs(image, mask, mode, v_expansion, h_expansion, _interrupted)
        if prep is None:
            _pp_infer_log("Step1-2 阶段被中断，返回")
            return None
        (pil_image, pil_mask, mask_clean, resized_w, resized_h,
         _outpaint, need_pad, pad_pixels, h_pad, w_pad) = prep

        # ══════════════════════════════════════════════════════════════
        # Step 3: 8对齐（官方 app.py predict）
        # 官方代码：
        #   img = np.array(input_image["image"].convert("RGB"))
        #   W = int(np.shape(img)[0] - np.shape(img)[0] % 8)  # 高度8对齐
        #   H = int(np.shape(img)[1] - np.shape(img)[1] % 8)  # 宽度8对齐
        #   input_image["image"] = input_image["image"].resize((H, W))
        #   input_image["mask"] = input_image["mask"].resize((H, W))
        # 注意：PIL resize 参数是 (width, height)
        # ══════════════════════════════════════════════════════════════
        img_np_for_size = np.array(pil_image.convert("RGB"))
        H_8 = int(img_np_for_size.shape[1] - img_np_for_size.shape[1] % 8)  # 宽度8对齐
        W_8 = int(img_np_for_size.shape[0] - img_np_for_size.shape[0] % 8)  # 高度8对齐

        pil_image_8 = pil_image.convert("RGB").resize((H_8, W_8), PILImage.BILINEAR)
        pil_mask_8 = pil_mask.convert("RGB").resize((H_8, W_8), PILImage.NEAREST)

        # ══════════════════════════════════════════════════════════════
        # Step 4: add_task - 构造 promptA/B, negative_promptA/B
        # 官方代码：
        #   if control_type == "object-removal" or control_type == "image-outpainting":
        #       pos_prefix = "empty scene blur " + prompt
        #       neg_prefix = negative_prompt
        #       promptA = pos_prefix + " P_ctxt"
        #       promptB = pos_prefix + " P_ctxt"
        #       negative_promptA = neg_prefix + " P_obj"
        #       negative_promptB = neg_prefix + " P_obj"
        #   elif control_type == "shape-guided":
        #       pos_prefix = prompt
        #       neg_prefix = negative_prompt + ", worst quality, ..."
        #       promptA = pos_prefix + " P_shape"
        #       promptB = pos_prefix + " P_ctxt"
        #       negative_promptA = neg_prefix + "P_shape"
        #       negative_promptB = neg_prefix + "P_ctxt"
        #   else:  # text-guided
        #       pos_prefix = prompt
        #       neg_prefix = negative_prompt + ", worst quality, ..."
        #       promptA = pos_prefix + " P_obj"
        #       promptB = pos_prefix + " P_obj"
        #       negative_promptA = neg_prefix + "P_obj"
        #       negative_promptB = neg_prefix + "P_obj"
        # ══════════════════════════════════════════════════════════════
        # C13: Step 4 已拆分到 _pp_build_prompts（官方 add_task 逻辑）
        promptA, promptB, negative_promptA, negative_promptB = _pp_build_prompts(
            mode, prompt, negative_prompt)

        # ══════════════════════════════════════════════════════════════
        # Step 5: pipeline 推理
        # 官方代码（V1 版本）：
        #   result = self.pipe(
        #       promptA=promptA, promptB=promptB,
        #       tradoff=fitting_degree, tradoff_nag=fitting_degree,
        #       negative_promptA=negative_promptA, negative_promptB=negative_promptB,
        #       image=input_image["image"].convert("RGB"),
        #       mask=input_image["mask"].convert("RGB"),
        #       width=H, height=W,  # 8对齐后的宽高
        #       guidance_scale=scale,
        #       num_inference_steps=ddim_steps,
        #   ).images[0]
        #
        # ⚠️ 官方 V1 不传 strength（默认1.0）和 generator
        # ══════════════════════════════════════════════════════════════
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # C13: 步数/引导强度选择已拆分到 _pp_select_params（A2: 按面积自适应步数）
        _final_mask_l = np.array(pil_mask_8.convert("L"))
        _mask_ratio_8 = (np.count_nonzero(_final_mask_l > 127) / _final_mask_l.size) if _final_mask_l.size else 0
        pp_strength, n_steps, g_scale = _pp_select_params(mode, _mask_ratio_8)

        # 推理前中断检查：如果用户已请求关闭，不再启动推理
        if _interrupted():
            _pp_infer_log("推理前被中断，返回")
            return None

        _pp_infer_log(f"开始推理: mode={mode}, size={H_8}x{W_8}, steps={n_steps}, strength={pp_strength}")

        # 设置中断标志，pipeline 去噪循环每步检查此标志
        # 已修改 pipeline_PowerPaint.py 在循环中添加了 _interrupt 检查
        pipeline._interrupt = False

        with _POWERPAINT_INFER_LOCK:
            with torch.inference_mode():
                try:
                    result = pipeline(
                        promptA=promptA,
                        promptB=promptB,
                        tradoff=fitting_degree,
                        tradoff_nag=fitting_degree,
                        negative_promptA=negative_promptA,
                        negative_promptB=negative_promptB,
                        image=pil_image_8,
                        mask=pil_mask_8,
                        width=H_8,
                        height=W_8,
                        guidance_scale=g_scale,
                        num_inference_steps=n_steps,
                        strength=pp_strength,
                    )
                except Exception as infer_err:
                    # 推理被中断时可能抛出异常，静默处理
                    if _interrupted() or _APP_CLOSING:
                        _pp_infer_log(f"推理异常且被中断: {infer_err}")
                        return None
                    _pp_infer_log(f"推理异常（非中断）: {infer_err}")
                    raise

        # 推理被中断（_interrupt 被设置后循环提前退出，result 可能不完整）
        if getattr(pipeline, '_interrupt', False):
            _pp_infer_log("推理被 _interrupt 中断")
            return None

        # 推理完成后检查是否被中断
        if _interrupted() or _APP_CLOSING:
            _pp_infer_log("推理完成后被中断")
            return None

        _pp_infer_log("推理成功，开始后处理")

        output_pil = result.images[0]

        # 彻底释放推理产生的所有中间张量
        del result
        # 清理 pipeline 内部可能残留的 latents 等中间变量
        if hasattr(pipeline, '_callback_tensor_inputs'):
            pipeline._callback_tensor_inputs = None

        _release_gpu_memory()

        # ══════════════════════════════════════════════════════════════
        # Step 6: 官方混合
        # 官方代码：
        #   m_img = input_image["mask"].convert("RGB").filter(GaussianBlur(radius=3))
        #   m_img = np.asarray(m_img) / 255.0
        #   img_np = np.asarray(input_image["image"].convert("RGB")) / 255.0
        #   ours_np = np.asarray(result) / 255.0
        #   ours_np = ours_np * m_img + (1 - m_img) * img_np
        #
        # ⚠️ 关键：img_np 和 m_img 都是8对齐后的版本！
        # 官方在8对齐后更新了 input_image["image"] 和 input_image["mask"]，
        # 所以混合时用的是8对齐后的图像，尺寸与 result 完全一致。
        # ══════════════════════════════════════════════════════════════
        m_img = np.asarray(pil_mask_8.filter(ImageFilter.GaussianBlur(radius=3))).astype(np.float32) / 255.0
        img_np = np.asarray(pil_image_8).astype(np.float32) / 255.0
        ours_np = np.asarray(output_pil).astype(np.float32) / 255.0

        # 官方混合公式
        blended = ours_np * m_img + (1 - m_img) * img_np
        output_rgb = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

        # C13: Step 7 后处理已拆分到 _pp_finalize_result（回贴精化/色差校正/锐化）
        return _pp_finalize_result(
            output_rgb, image, mask, mode,
            _outpaint, need_pad, pad_pixels, resized_w, resized_h,
            w, h, v_expansion, h_expansion, one_click_restore,
            w_pad, h_pad)

    except Exception as e:
        import traceback
        tb_text = traceback.format_exc()
        # 将推理异常写入日志文件（打包后 console=False，stderr 不可见）
        try:
            log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_infer_error.log")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n=== PowerPaint 推理异常 ===\n")
                f.write(f"mode={mode}, prompt={prompt}\n")
                f.write(f"异常: {e}\n{tb_text}\n")
        except Exception:
            pass
        return None


# ─────────────────── 工具函数 ───────────────────

def cv2_to_qpixmap(cv_img):
    """将 OpenCV 图像转换为 QPixmap（确保数据生命周期安全）"""
    if cv_img is None:
        return QPixmap()
    if len(cv_img.shape) == 2:
        h, w = cv_img.shape
        data = np.ascontiguousarray(cv_img)
        q_img = QImage(data.data, w, h, w, QImage.Format_Grayscale8)
    else:
        h, w, ch = cv_img.shape
        if ch == 4:
            # BGRA → RGBA
            rgba = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGBA)
            data = np.ascontiguousarray(rgba)
            q_img = QImage(data.data, w, h, ch * w, QImage.Format_RGBA8888)
        else:
            # BGR → RGB（也处理 ch=1 等异常情况）
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            data = np.ascontiguousarray(rgb)
            q_img = QImage(data.data, w, h, data.shape[2] * w, QImage.Format_RGB888)
    # 必须拷贝，否则 numpy 数组被回收后 QImage 数据失效
    return QPixmap.fromImage(q_img.copy())


def fit_pixmap(pixmap, size):
    if pixmap.isNull():
        return pixmap
    return pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


# ─────────────────── PS 级消除算法 ───────────────────

def _prefer_migan_for_small_mask(image, mask):
    """auto 模式下涂抹面积很小时优先用 MIGAN

    MIGAN 是单次前向（秒级完成），PowerPaint 需要 25-30 步 SD 推理
    （GPU 满载 15-60 秒）。小面积水印两者效果相近，
    优先 MIGAN 可大幅降低 GPU 满载时长与发热。
    """
    if mask is None or not np.any(mask):
        return False
    h, w = image.shape[:2]
    nonzero = int(np.count_nonzero(mask))
    # 面积占比 ≤5% 且不超过 12 万像素 → 视为小面积涂抹
    return nonzero <= h * w * 0.05 and nonzero <= 120_000


def ps_eraser(image, mask, engine="auto", pp_mode="remove", pp_prompt="",
              pp_negative_prompt="", pp_fitting_degree=1.0,
              pp_v_expansion=1.0, pp_h_expansion=1.0,
              one_click_restore=False, interruption_check=None):
    """
    PS 级消除笔算法 v6：
    引擎优先级：PowerPaint V1 > MIGAN > 传统算法
    PowerPaint：语义理解能力强，支持5种修复模式，无痕修复
    MIGAN：语义级理解，效果接近 PS
    传统算法：多轮修复 + Poisson 融合 + 色彩/纹理校正

    参数：
        image: BGR 格式图像
        mask: 灰度 mask，255=修复区域
        engine: 引擎选择
            - "auto": 自动选择（PowerPaint > MIGAN > 传统）
            - "powerpaint": 强制使用 PowerPaint V1
            - "migan": 强制使用 MIGAN
            - "traditional": 强制使用传统算法
        pp_mode: PowerPaint 修复模式
            - "remove": 纯净消除（去水印/去物体）
            - "fill": 文本引导填充（生成指定内容）
            - "shape": 形状引导填充（按mask形状生成）
            - "outpaint": 图像扩展（扩展边界）
            - "restore": 老照片修复（修复划痕/破损）
        pp_prompt: PowerPaint 提示词（fill/shape模式使用）
        pp_negative_prompt: PowerPaint 负提示词（可选）
        pp_fitting_degree: 形状拟合度 0.0-1.0（shape模式使用）
        pp_v_expansion: 垂直扩展比例（outpaint模式使用）
        pp_h_expansion: 水平扩展比例（outpaint模式使用）

    返回：
        (result_image, engine_name) 元组
    """
    if not np.any(mask) and pp_mode != "outpaint":
        return image, "无操作"

    # 中断检查辅助函数
    def _check_interrupted():
        return interruption_check is not None and interruption_check()

    # ── auto：小面积涂抹优先 MIGAN（单次前向，GPU 负载远低于 SD 多步推理） ──
    if engine == "auto" and _prefer_migan_for_small_mask(image, mask):
        if _check_interrupted():
            return image, "已中断"
        try:
            ai_result = _migan_inpaint(image, mask)
        except Exception:
            import traceback
            traceback.print_exc()
            ai_result = None
        if ai_result is not None:
            _release_gpu_memory()
            return ai_result, "MIGAN AI（小面积快速消除）"
        # MIGAN 不可用则继续走 PowerPaint / 传统算法流程

    # ── PowerPaint V1 优先 ──
    if engine in ("auto", "powerpaint"):
        if _check_interrupted():
            return image, "已中断"
        try:
            pp_result = _powerpaint_inpaint(
                image, mask, mode=pp_mode, prompt=pp_prompt,
                negative_prompt=pp_negative_prompt,
                fitting_degree=pp_fitting_degree,
                v_expansion=pp_v_expansion,
                h_expansion=pp_h_expansion,
                one_click_restore=one_click_restore,
                interruption_check=interruption_check)
        except Exception as pp_ex:
            import traceback
            tb_text = traceback.format_exc()
            # 将异常写入日志文件（打包后 console=False，stderr 不可见）
            try:
                log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_ps_eraser_error.log")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"\n=== ps_eraser PowerPaint 异常 ===\n")
                    f.write(f"mode={pp_mode}, engine={engine}\n")
                    f.write(f"异常: {pp_ex}\n{tb_text}\n")
            except Exception:
                pass
            pp_result = None
        if pp_result is not None:
            # PowerPaint 推理完成（_powerpaint_inpaint 内部已释放 GPU 显存）
            return pp_result, "PowerPaint V1"
        # PowerPaint 不可用
        _pp_infer_log(f"PowerPaint 返回 None，回退到 MIGAN/传统算法 (engine={engine}, interrupted={_check_interrupted()})")
        if engine == "powerpaint":
            if _check_interrupted():
                return image, "已中断"
            # 用户明确选择 PowerPaint，但模型不可用
            # 回退到 MIGAN（如果可用），否则用传统算法
            try:
                ai_result = _migan_inpaint(image, mask)
            except Exception:
                import traceback
                traceback.print_exc()
                ai_result = None
            if ai_result is not None:
                _release_gpu_memory()
                return ai_result, "MIGAN AI（PowerPaint 不可用）"
            return _traditional_eraser(image, mask), "传统算法（PowerPaint 不可用）"

    # ── MIGAN 回退（仅 auto 或 migan 模式） ──
    if engine in ("auto", "migan"):
        if _check_interrupted():
            return image, "已中断"
        try:
            ai_result = _migan_inpaint(image, mask)
        except Exception:
            import traceback
            traceback.print_exc()
            ai_result = None
        if ai_result is not None:
            _release_gpu_memory()
            return ai_result, "MIGAN AI"
        # MIGAN 不可用
        if engine == "migan":
            return _traditional_eraser(image, mask), "传统算法（MIGAN 不可用）"

    # ── 传统修复回退 ──
    return _traditional_eraser(image, mask), "传统算法"


def _traditional_eraser(image, mask):
    """
    传统消除算法（AI 不可用时的回退方案）
    参数已按最优值硬编码：method=NS, radius=7, feather=5
    """
    radius = 7
    feather = 5

    h_img, w_img = image.shape[:2]

    # ── 1. 裁剪到涂抹区域 ──
    pad = radius * 6 + 40
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return image
    y_min = max(0, int(coords[0].min()) - pad)
    y_max = min(h_img, int(coords[0].max()) + pad + 1)
    x_min = max(0, int(coords[1].min()) - pad)
    x_max = min(w_img, int(coords[1].max()) + pad + 1)

    crop_h, crop_w = y_max - y_min, x_max - x_min
    if crop_h < 8 or crop_w < 8:
        return image

    crop_img = image[y_min:y_max, x_min:x_max].copy()
    crop_mask = mask[y_min:y_max, x_min:x_max].copy()
    # 保存原始 mask 副本，用于锐化步骤（锐化只应用于原始涂抹区域，避免羽化边界伪影）
    crop_mask_original = crop_mask.copy()

    # 根据裁剪区域大小选择修复方法：
    # NS (Navier-Stokes): 质量更好，适合大面积修复，但速度较慢
    # TELEA: 速度更快（2-3x），适合小面积修复，质量稍差
    # 大区域优先质量用 NS，小区域优先速度用 TELEA
    method = 1 if crop_h * crop_w > 800 * 800 else 0  # 0=TELEA, 1=NS

    # ── 2. 距离变换自适应羽化 ──
    if feather > 0:
        crop_mask = _adaptive_feather(crop_mask, feather)

    # ── 3. 多轮渐进式修复（由粗到细）──
    result = _multipass_inpaint(crop_img, crop_mask, method, radius)

    # ── 4. Poisson 无缝融合 ──
    result = _seamless_blend(crop_img, result, crop_mask)

    # ── 5. 局部色彩校正 ──
    result = _local_color_correct(result, crop_img, crop_mask)

    # ── 6. 局部纹理方差匹配 ──
    result = _texture_match(result, crop_img, crop_mask)

    # ── 7. 微锐化（仅在原始 mask 区域内，不含羽化扩展区域）──
    gaussian = cv2.GaussianBlur(result, (0, 0), 0.8)
    sharpened = cv2.addWeighted(result, 1.15, gaussian, -0.15, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    # 只在原始 mask 区域应用锐化，避免羽化边界产生锐化伪影
    result[crop_mask_original > 0] = sharpened[crop_mask_original > 0]

    # ── 8. 粘贴回原图（仅替换 mask 区域，保留非 mask 区域零损失）──
    out = image.copy()
    # 使用原始 mask（非羽化后）做距离变换混合
    # 羽化扩展区域的修复结果质量较低（仅用于过渡），不应在最终混合中占主导
    # 使用原始 mask 确保锐化效果不被过渡带混合削弱
    dist = cv2.distanceTransform(crop_mask_original, cv2.DIST_L2, 5)
    feather_width = max(3.0, min(crop_h, crop_w) / 100.0)
    alpha = np.clip(dist / feather_width, 0, 1)
    alpha = np.where(crop_mask_original > 0, np.maximum(alpha, 0.7), alpha)
    # 羽化扩展区域也需要混合（使用较小的 alpha），确保无缝过渡
    # 在羽化扩展但不在原始 mask 内的区域，使用渐变 alpha
    expand_mask = cv2.subtract(crop_mask, crop_mask_original)
    if np.any(expand_mask):
        dist_expand = cv2.distanceTransform(expand_mask, cv2.DIST_L2, 5)
        alpha_expand = np.clip(dist_expand / (feather_width * 0.5), 0, 0.3)  # 扩展区域最多 30% AI 结果
        alpha = np.maximum(alpha, alpha_expand)
    alpha_3 = cv2.merge([alpha, alpha, alpha])
    blended = result.astype(np.float32) * alpha_3 + crop_img.astype(np.float32) * (1 - alpha_3)
    out[y_min:y_max, x_min:x_max] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _adaptive_feather(mask, feather):
    """距离变换自适应羽化 - 用距离变换扩展 mask 边缘，使修复区域略大于涂抹区域"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    feather_dist = max(1, feather * 2)
    # 将距离变换转为 0-255 范围
    alpha = np.clip(dist / feather_dist, 0, 1)
    result = (alpha * 255).astype(np.uint8)
    # cv2.inpaint 需要二值 mask，保留所有 > 0 的像素（仅去除孤立噪点）
    _, result = cv2.threshold(result, 1, 255, cv2.THRESH_BINARY)
    return result


def _multipass_inpaint(image, mask, method, base_radius):
    """多轮渐进式修复 - 由粗到细，大图减少轮数避免耗时过长"""
    result = image.copy()
    current_mask = mask.copy()

    # 根据图像面积决定修复轮数：大图减少轮数，避免耗时过长
    area = image.shape[0] * image.shape[1]
    if area > 2000 * 2000:  # 超大图（4K+）
        radii = [base_radius, max(3, base_radius // 2)]  # 2 轮
    elif area > 1000 * 1000:  # 大图
        radii = [base_radius * 2, max(3, base_radius // 2)]  # 2 轮（减少1轮加速）
    else:  # 中小图
        radii = [base_radius * 2, base_radius, max(3, base_radius // 2)]  # 3 轮

    inpaint_flag = cv2.INPAINT_TELEA if method == 0 else cv2.INPAINT_NS

    for r in radii:
        r = max(3, int(r))
        if not np.any(current_mask):
            break
        result = cv2.inpaint(result, current_mask, r, inpaint_flag)
        # 每轮修复后，收缩 mask（距离变换腐蚀）
        dist = cv2.distanceTransform(current_mask, cv2.DIST_L2, 5)
        shrink = max(2, r // 2)
        current_mask = np.where(dist > shrink, 255, 0).astype(np.uint8)

    # 最终一轮：用完整 mask 做精细修复（包括羽化扩展区域）
    if np.any(mask):
        result = cv2.inpaint(result, mask, max(3, base_radius), inpaint_flag)

    return result


def _seamless_blend(original, inpainted, mask):
    """Poisson 无缝融合 - 消除修复区域边界的不自然过渡"""
    try:
        border = 3
        inner_mask = mask.copy()
        inner_mask[:border, :] = 0
        inner_mask[-border:, :] = 0
        inner_mask[:, :border] = 0
        inner_mask[:, -border:] = 0

        if not np.any(inner_mask):
            return inpainted

        moments = cv2.moments(inner_mask)
        if moments["m00"] == 0:
            return inpainted
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        cx = max(1, min(cx, inner_mask.shape[1] - 2))
        cy = max(1, min(cy, inner_mask.shape[0] - 2))

        # seamlessClone 要求中心点必须在 mask 白色区域内
        # 如果质心不在 mask 内，寻找最近的 mask 像素作为中心
        if inner_mask[cy, cx] == 0:
            mask_coords = np.where(inner_mask > 0)
            if len(mask_coords[0]) == 0:
                return inpainted
            distances = (mask_coords[0] - cy) ** 2 + (mask_coords[1] - cx) ** 2
            nearest_idx = np.argmin(distances)
            cy, cx = int(mask_coords[0][nearest_idx]), int(mask_coords[1][nearest_idx])

        blended = cv2.seamlessClone(
            inpainted, original, inner_mask, (cx, cy), cv2.NORMAL_CLONE
        )
        return blended
    except cv2.error:
        return inpainted


def _local_color_correct(result, original, mask):
    """局部色彩校正 - 用 GaussianBlur 近似局部统计，处理渐变场景"""
    h, w = mask.shape[:2]
    mask_bool = mask > 0

    if not np.any(mask_bool):
        return result

    # 膨胀 mask 获取周围环境像素
    kernel_size = 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(mask, kernel, iterations=3)
    border_band = cv2.subtract(dilated, mask)

    if not np.any(border_band):
        return result

    # 用引导滤波生成局部均值图，实现空间渐变色彩校正
    corrected = result.astype(np.float32)

    # 对每个通道分别处理
    for c in range(3):
        # 周围环境的局部均值
        border_img = np.where(border_band > 0, original[:, :, c].astype(np.float32), 0)
        border_count = np.where(border_band > 0, 1.0, 0.0)

        # 用大核均值滤波近似局部统计
        ksize = max(31, min(h, w) // 4)
        if ksize % 2 == 0:
            ksize += 1
        local_mean_env = cv2.GaussianBlur(border_img, (ksize, ksize), 0)
        local_count = cv2.GaussianBlur(border_count, (ksize, ksize), 0)

        # 避免除零
        valid = local_count > 0.01
        env_pixels = original[border_band > 0, c]
        fallback_env = float(np.mean(env_pixels)) if len(env_pixels) > 0 else 128.0
        local_mean_env[valid] /= local_count[valid]
        local_mean_env[~valid] = fallback_env

        # 修复区域的局部均值
        mask_img = np.where(mask_bool, result[:, :, c].astype(np.float32), 0)
        mask_count = np.where(mask_bool, 1.0, 0.0)
        local_mean_res = cv2.GaussianBlur(mask_img, (ksize, ksize), 0)
        local_count_res = cv2.GaussianBlur(mask_count, (ksize, ksize), 0)

        valid_res = local_count_res > 0.01
        res_pixels = result[mask_bool, c]
        fallback_res = float(np.mean(res_pixels)) if len(res_pixels) > 0 else 128.0
        local_mean_res[valid_res] /= local_count_res[valid_res]
        local_mean_res[~valid_res] = fallback_res

        # 局部色彩偏移
        offset = local_mean_env - local_mean_res

        # 用较小的核平滑偏移量，避免过度模糊
        # ksize 是用于局部统计的大核，偏移量平滑应使用小核保留空间细节
        smooth_ksize = max(7, min(h, w) // 16)
        if smooth_ksize % 2 == 0:
            smooth_ksize += 1
        offset_smooth = cv2.GaussianBlur(offset, (smooth_ksize, smooth_ksize), 0)

        # 混合：50% 局部校正 + 50% 保留原始
        # Poisson 融合已做梯度匹配，校正强度不宜过大，避免过度校正
        channel = corrected[:, :, c]
        channel[mask_bool] = channel[mask_bool] * 0.5 + (channel[mask_bool] + offset_smooth[mask_bool]) * 0.5
        corrected[:, :, c] = channel

    # 过渡带平滑
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3) / 255.0
    alpha_3 = cv2.merge([alpha, alpha, alpha])
    corrected = corrected * alpha_3 + result.astype(np.float32) * (1 - alpha_3)

    return np.clip(corrected, 0, 255).astype(np.uint8)


def _texture_match(result, original, mask):
    """局部纹理方差匹配 - 让修复区域的纹理粗糙度匹配周围环境"""
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return result

    h, w = mask.shape[:2]

    # 计算周围环境的局部方差
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 局部均值
    ksize = max(7, min(h, w) // 16)
    if ksize % 2 == 0:
        ksize += 1
    local_mean_orig = cv2.GaussianBlur(gray_orig, (ksize, ksize), 0)
    local_mean_res = cv2.GaussianBlur(gray_result, (ksize, ksize), 0)

    # 局部方差
    local_sq_orig = cv2.GaussianBlur(gray_orig ** 2, (ksize, ksize), 0)
    local_sq_res = cv2.GaussianBlur(gray_result ** 2, (ksize, ksize), 0)
    var_orig = np.maximum(local_sq_orig - local_mean_orig ** 2, 1.0)
    var_res = np.maximum(local_sq_res - local_mean_res ** 2, 1.0)

    # 在 mask 区域内调整纹理：将修复结果的方差缩放到与周围环境一致
    # 对高频细节进行增益调整
    ratio = np.sqrt(var_orig / var_res)
    ratio = np.clip(ratio, 0.5, 2.0)  # 限制增益范围，避免过度放大

    # 只在 mask 区域内应用
    ratio_map = np.where(mask_bool, ratio, 1.0)
    # 平滑 ratio 避免突变
    ratio_map = cv2.GaussianBlur(ratio_map, (ksize, ksize), 0)

    # 对结果图像的高频成分进行增益
    result_f = result.astype(np.float32)
    for c in range(3):
        channel = result_f[:, :, c]
        local_mean_ch = cv2.GaussianBlur(channel, (ksize, ksize), 0)
        high_freq = channel - local_mean_ch
        channel = local_mean_ch + high_freq * ratio_map
        result_f[:, :, c] = channel

    # 过渡带混合
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 5) / 255.0
    alpha_3 = cv2.merge([alpha, alpha, alpha])
    result_f = result_f * alpha_3 + result.astype(np.float32) * (1 - alpha_3)

    return np.clip(result_f, 0, 255).astype(np.uint8)


def _laplacian_blend(original, inpainted, mask, levels=4):
    """Laplacian 金字塔多尺度混合 - 实现无缝过渡"""
    try:
        h, w = original.shape[:2]
        min_dim = 2 ** levels
        if h < min_dim or w < min_dim:
            return inpainted

        alpha = mask.astype(np.float32) / 255.0
        for _ in range(3):
            alpha = cv2.GaussianBlur(alpha, (0, 0), 5)
            alpha = np.clip(alpha, 0, 1)

        alpha_3 = cv2.merge([alpha, alpha, alpha])

        orig_f = original.astype(np.float32)
        inp_f = inpainted.astype(np.float32)

        gp_orig = [orig_f]
        gp_inp = [inp_f]
        gp_alpha = [alpha_3]

        for i in range(levels):
            orig_f = cv2.pyrDown(orig_f)
            inp_f = cv2.pyrDown(inp_f)
            alpha_f = cv2.pyrDown(alpha_3)
            # 确保 alpha 与图像尺寸一致（pyrDown 可能因奇偶性导致 1 像素偏差）
            if alpha_f.shape[:2] != orig_f.shape[:2]:
                alpha_f = cv2.resize(alpha_f, (orig_f.shape[1], orig_f.shape[0]))
            gp_orig.append(orig_f)
            gp_inp.append(inp_f)
            gp_alpha.append(alpha_f)

        blended = gp_inp[-1] * gp_alpha[-1] + gp_orig[-1] * (1 - gp_alpha[-1])

        for i in range(levels - 1, -1, -1):
            blended = cv2.pyrUp(blended, dstsize=(gp_orig[i].shape[1], gp_orig[i].shape[0]))
            blended = blended * gp_alpha[i] + gp_orig[i] * (1 - gp_alpha[i])

        return np.clip(blended, 0, 255).astype(np.uint8)
    except cv2.error:
        return inpainted


# ─────────────────── 后台线程 ───────────────────

class EraserWorker(QThread):
    """消除笔后台修复线程"""
    # 注意：不能命名为 finished/error 之外的 finished——会遮蔽 QThread 内建的
    # finished 信号，导致 Qt 内部线程收尾逻辑与自定义信号冲突。
    result_ready = Signal(object, str)  # (result_image, actual_engine_name)
    failed = Signal(str)

    def __init__(self, image, mask, engine="auto", pp_mode="remove", pp_prompt="",
                 pp_negative_prompt="", pp_fitting_degree=1.0,
                 pp_v_expansion=1.0, pp_h_expansion=1.0,
                 one_click_restore=False):
        super().__init__()
        self.image = image
        self.mask = mask
        self.engine = engine
        self.pp_mode = pp_mode
        self.pp_prompt = pp_prompt
        self.pp_negative_prompt = pp_negative_prompt
        self.pp_fitting_degree = pp_fitting_degree
        self.pp_v_expansion = pp_v_expansion
        self.pp_h_expansion = pp_h_expansion
        self.one_click_restore = one_click_restore

    def run(self):
        try:
            result, engine_name = ps_eraser(self.image, self.mask,
                                            engine=self.engine,
                                            pp_mode=self.pp_mode,
                                            pp_prompt=self.pp_prompt,
                                            pp_negative_prompt=self.pp_negative_prompt,
                                            pp_fitting_degree=self.pp_fitting_degree,
                                            pp_v_expansion=self.pp_v_expansion,
                                            pp_h_expansion=self.pp_h_expansion,
                                            one_click_restore=self.one_click_restore,
                                            interruption_check=self.isInterruptionRequested)
            # 检查是否被请求中断，避免将过期结果发送到 UI
            if not self.isInterruptionRequested():
                self.result_ready.emit(result, engine_name)
        except Exception as e:
            if not self.isInterruptionRequested():
                import traceback
                self.failed.emit(f"{e}\n\n详细信息:\n{traceback.format_exc()}")
        finally:
            # 仅在异常时清理（正常路径已在 ps_eraser/_powerpaint_inpaint 中清理）
            # 关闭时不释放：closeEvent 中 _cleanup_models 已释放模型
            if not _APP_CLOSING:
                _release_gpu_memory()



# ─────────────────── 图像编辑标签 ───────────────────

class ImageLabel(QLabel):
    """可交互图像标签 - PS 风格消除笔"""
    image_changed = Signal()
    stroke_finished = Signal()
    color_picked = Signal(int, int, int)  # R, G, B
    brush_size_changed = Signal(int)  # C11: Ctrl+滚轮调节画笔大小后通知滑块同步

    MAX_UNDO = 30
    MAX_UNDO_MEMORY_MB = 800  # undo 栈内存上限（MB），防止大图耗尽内存

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("QLabel { background-color: #1e1e2e; border: 2px dashed #45475a; border-radius: 8px; }")
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)  # C11: 接收空格键平移

        self.original_pixmap = QPixmap()
        self._scaled_pixmap = QPixmap()
        self._scaled_cache_key = None
        self._overlay_pixmap = None
        self.mask = None
        self._mask_dirty = False  # mask 是否有内容，避免每次 np.any 扫描全图
        self.current_image = None
        self.drawing = False
        self._erasing = False  # C11: 右键橡皮擦模式
        self._space_panning = False  # C11: 空格按住平移
        self.brush_size = 20
        self.last_point = None
        self.image_scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self._img_w = 0
        self._img_h = 0
        self._cursor_over_image = False
        self._undo_stack = []
        self._redo_stack = []
        self._drop_file = None  # 初始化拖拽文件属性
        self._processing = False  # 主窗口处理中时禁止涂抹
        self._picking_color = False  # 拾色器模式
        self._update_pending = False  # 节流：是否有待处理的显示更新
        self._picker_cursor = QCursor(Qt.CrossCursor)  # 默认十字光标，防止未初始化时 AttributeError
        self._zoom_level = 1.0  # 缩放级别：1.0=适应窗口，>1.0=放大，<1.0=缩小
        self._pan_offset = QPoint(0, 0)  # 平移偏移（缩放后拖拽用）
        self._panning = False  # 是否正在平移
        self._pan_start = QPoint(0, 0)  # 平移起始点
        self._image_rev = 0  # 图像版本号：图像内容变化时递增，用于缩放缓存失效
        self._scaled_pixmap = QPixmap()  # 缓存的缩放后图像（避免每帧重复缩放）
        self._scaled_cache_key = None  # 缓存键：(图像版本, 目标尺寸, 缩放质量)
        self._overlay_pixmap = None  # 缓存的 mask 叠加层（避免每帧深拷贝显示图像）
        # B7: 增量重绘——涂抹时基底层（整幅 mask）只渲染一次，
        # 当前笔画只渲染包围盒内的增量层，避免每次 mousemove 全量 resize+RGBA
        self._committed_overlay = None
        self._active_overlay = None
        self._active_bbox = None  # 当前笔画包围盒（图像坐标 x0,y0,x1,y1）
        # 笔画结束延迟发射：双击的第二击不会触发 mousePressEvent，
        # 但第一击的 press/release 已发出。延迟 300ms 发射 stroke_finished，
        # 双击或快速连续笔画可取消/合并，避免双击重置缩放时误触发微小消除
        self._stroke_timer = QTimer(self)
        self._stroke_timer.setSingleShot(True)
        self._stroke_timer.setInterval(300)
        self._stroke_timer.timeout.connect(self._emit_stroke_finished)
        # B8: 两阶段缩放——交互中（缩放/平移/涂抹）用 FastTransformation，
        # 300ms 无操作后自动触发一次 SmoothTransformation 高质量重渲染
        self._smooth_render_timer = QTimer(self)
        self._smooth_render_timer.setSingleShot(True)
        self._smooth_render_timer.setInterval(300)
        self._smooth_render_timer.timeout.connect(self._render_smooth)
        self._update_brush_cursor()

    def set_image(self, cv_img):
        self.original_pixmap = cv2_to_qpixmap(cv_img)
        if self.original_pixmap.isNull():
            return
        # 使用 cv_img.shape 获取尺寸，而非 pixmap.width/height
        # QPixmap 尺寸可能受设备像素比（DPR）影响，与 numpy 数组不一致
        self._img_h, self._img_w = cv_img.shape[:2]
        self.current_image = cv_img.copy()
        self.mask = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
        self._mask_dirty = False
        self._committed_overlay = None  # B7: mask 已重建，基底层失效
        self._active_bbox = None
        self._image_rev += 1
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._stroke_timer.stop()
        self._push_undo()
        self._zoom_level = 1.0  # 重置缩放
        self._pan_offset = QPoint(0, 0)  # 重置平移
        self._update_display()

    def _push_undo(self):
        if self.current_image is None:
            return
        # B6: 只存 numpy 快照，QPixmap 在 undo/redo 时按需重建
        # （原来每帧额外存 h*w*4 的 QPixmap 副本，大图下 undo 栈内存翻倍以上）
        self._undo_stack.append(self.current_image.copy())
        # 动态限制 undo 栈大小：根据图像尺寸和内存上限计算最大帧数
        # 每帧约占: numpy(h*w*3) 字节；只算 numpy 后同等内存下帧数更多
        frame_bytes = self.current_image.nbytes
        max_frames = max(10, int(self.MAX_UNDO_MEMORY_MB * 1024 * 1024 / max(frame_bytes, 1)))
        max_frames = min(max_frames, self.MAX_UNDO * 2)
        while len(self._undo_stack) > max_frames:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self):
        if len(self._undo_stack) > 1:
            self._redo_stack.append(self._undo_stack.pop())
            state = self._undo_stack[-1]
            self.current_image = state
            self.original_pixmap = cv2_to_qpixmap(state)
            # 更新图像尺寸记录（outpaint 后撤销可能恢复不同尺寸的图像）
            self._img_h, self._img_w = self.current_image.shape[:2]
            self._image_rev += 1  # 使缩放缓存失效
            # 确保 mask 尺寸与当前图像匹配
            h, w = self.current_image.shape[:2]
            if self.mask is None or self.mask.shape != (h, w):
                self.mask = np.zeros((h, w), dtype=np.uint8)
            else:
                self.mask.fill(0)
            self._mask_dirty = False
            self._committed_overlay = None  # B7: mask 已重建，基底层失效
            self._active_bbox = None
            self._update_display()
            self.image_changed.emit()
            return True
        return False

    def redo(self):
        if self._redo_stack:
            state = self._redo_stack.pop()
            self._undo_stack.append(state)
            self.current_image = state
            self.original_pixmap = cv2_to_qpixmap(state)
            # 更新图像尺寸记录（outpaint 后重做可能恢复不同尺寸的图像）
            self._img_h, self._img_w = self.current_image.shape[:2]
            self._image_rev += 1  # 使缩放缓存失效
            # 确保 mask 尺寸与当前图像匹配
            h, w = self.current_image.shape[:2]
            if self.mask is None or self.mask.shape != (h, w):
                self.mask = np.zeros((h, w), dtype=np.uint8)
            else:
                self.mask.fill(0)
            self._mask_dirty = False
            self._committed_overlay = None  # B7: mask 已重建，基底层失效
            self._active_bbox = None
            self._update_display()
            self.image_changed.emit()
            return True
        return False

    def can_undo(self):
        return len(self._undo_stack) > 1

    def can_redo(self):
        return len(self._redo_stack) > 0

    def _update_display(self):
        if self.original_pixmap.isNull():
            return
        size = self.size()
        if size.width() < 2 or size.height() < 2:
            return  # 窗口太小，跳过更新
        # 解析计算适应窗口的基准尺寸，避免每帧对原图做一次多余的缩放
        win_w, win_h = size.width(), size.height()
        img_ratio = self._img_w / self._img_h if self._img_h > 0 else 1.0
        if win_w / win_h > img_ratio:
            base_h = win_h
            base_w = max(1, int(win_h * img_ratio))
        else:
            base_w = win_w
            base_h = max(1, int(win_w / img_ratio))
        # 应用缩放级别：zoom_level=1.0 时适应窗口，>1.0 时放大
        target_w = int(base_w * self._zoom_level)
        target_h = int(base_h * self._zoom_level)
        # 限制最大缩放尺寸，防止内存溢出
        max_dim = 4096
        if target_w > max_dim or target_h > max_dim:
            ratio = min(max_dim / target_w, max_dim / target_h)
            target_w = int(target_w * ratio)
            target_h = int(target_h * ratio)
        target_w = max(10, target_w)
        target_h = max(10, target_h)
        # B8: 涂抹中/平移中/刚结束缩放平移时用快速缩放，静止后平滑重渲染
        interactive = self.drawing or self._panning or self._smooth_render_timer.isActive()
        transform = Qt.FastTransformation if interactive else Qt.SmoothTransformation
        # 缓存缩放结果：仅在图像内容/目标尺寸/缩放质量变化时才重新缩放原图。
        # 之前每帧对原图缩放两次并深拷贝 QPixmap，是大图涂抹卡顿的主因
        cache_key = (self._image_rev, target_w, target_h, transform)
        if self._scaled_cache_key != cache_key:
            self._scaled_pixmap = self.original_pixmap.scaled(
                target_w, target_h, Qt.KeepAspectRatio, transform)
            self._scaled_cache_key = cache_key
        scaled = self._scaled_pixmap
        # image_scale: 逻辑坐标到图像像素的映射比例
        # pos.x() 是 widget 逻辑坐标，scaled.width() 也是逻辑像素
        # _img_w 是图像的物理像素数，所以 scale = 逻辑像素 / 物理像素
        self.image_scale = scaled.width() / self._img_w if self._img_w > 0 else 1.0
        # 居中偏移 + 平移偏移
        self.offset_x = (win_w - scaled.width()) // 2 + self._pan_offset.x()
        self.offset_y = (win_h - scaled.height()) // 2 + self._pan_offset.y()

        # B7: 涂抹中只渲染增量层；笔画结束/其他变更才全量重渲染叠加层
        self._active_overlay = None
        if self.mask is not None and self._mask_dirty:
            if self.drawing:
                # 基底层：笔画开始后渲染一次（尺寸变化时重渲染）
                if (self._committed_overlay is None or
                        self._committed_overlay.width() != scaled.width() or
                        self._committed_overlay.height() != scaled.height()):
                    self._committed_overlay = self._render_mask_overlay(scaled)
                # 增量层：只渲染当前笔画包围盒区域
                self._active_overlay = self._render_active_stroke_overlay()
                self._overlay_pixmap = self._committed_overlay
            else:
                self._overlay_pixmap = self._render_mask_overlay(scaled)
                self._committed_overlay = None
        else:
            self._overlay_pixmap = None
            self._committed_overlay = None

        # 使用 update() 触发 paintEvent 重绘，而非 setPixmap()
        self.update()

    def _render_active_stroke_overlay(self):
        """B7: 只渲染当前笔画包围盒区域的叠加层（显示分辨率），返回增量 pixmap"""
        if self._active_bbox is None or self.mask is None:
            return None
        x0, y0, x1, y1 = self._active_bbox
        x0 = max(0, min(x0, self._img_w))
        x1 = max(0, min(x1, self._img_w))
        y0 = max(0, min(y0, self._img_h))
        y1 = max(0, min(y1, self._img_h))
        if x1 <= x0 or y1 <= y0:
            return None
        sub = self.mask[y0:y1, x0:x1]
        # 图像坐标 → 显示坐标
        dx0 = int(x0 * self.image_scale)
        dy0 = int(y0 * self.image_scale)
        dw = max(1, int(x1 * self.image_scale) - dx0)
        dh = max(1, int(y1 * self.image_scale) - dy0)
        sub_small = cv2.resize(sub, (dw, dh), interpolation=cv2.INTER_NEAREST)
        overlay = np.zeros((dh, dw, 4), dtype=np.uint8)
        overlay[sub_small > 0] = [50, 205, 50, 90]  # 与全量叠加层同色
        overlay_data = np.ascontiguousarray(overlay)
        overlay_img = QImage(overlay_data.data, dw, dh, dw * 4, QImage.Format_RGBA8888)
        return QPixmap.fromImage(overlay_img.copy())

    def _render_mask_overlay(self, scaled):
        """在显示分辨率下渲染 mask 叠加层（半透明绿色）"""
        disp_w, disp_h = scaled.width(), scaled.height()
        # 将 mask 缩放到显示分辨率
        mask_small = cv2.resize(self.mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
        # 用 numpy 创建 RGBA 叠加层：mask 区域为半透明绿色，其余透明
        overlay = np.zeros((disp_h, disp_w, 4), dtype=np.uint8)
        overlay[mask_small > 0] = [50, 205, 50, 90]  # 绿色，alpha≈35%
        # 确保 numpy 数组内存连续且不被提前回收
        overlay_data = np.ascontiguousarray(overlay)
        overlay_img = QImage(
            overlay_data.data, disp_w, disp_h, disp_w * 4,
            QImage.Format_RGBA8888
        )
        # 必须 copy，因为 numpy 数组可能被回收
        return QPixmap.fromImage(overlay_img.copy())

    def _request_display_update(self):
        """节流显示更新：涂抹时每帧最多刷新一次，避免卡顿"""
        if self._update_pending:
            return
        self._update_pending = True
        # 使用 16ms（约 60fps）作为目标帧间隔
        QTimer.singleShot(16, self._do_delayed_update)

    def _do_delayed_update(self):
        self._update_pending = False
        # 防止窗口关闭后仍触发更新
        if not self.original_pixmap.isNull():
            self._update_display()

    def _render_smooth(self):
        """B8: 交互（缩放/平移）结束后用高质量平滑缩放重渲染一次"""
        if not self.original_pixmap.isNull():
            self._update_display()

    def _update_brush_cursor(self):
        size = self.brush_size * 2 + 2
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(50, 205, 50, 220), 2)
        painter.setPen(pen)
        painter.drawEllipse(1, 1, self.brush_size * 2, self.brush_size * 2)
        pen_inner = QPen(QColor(0, 0, 0, 120), 1)
        painter.setPen(pen_inner)
        painter.drawEllipse(1, 1, self.brush_size * 2, self.brush_size * 2)
        painter.end()
        self._brush_cursor = QCursor(pixmap, self.brush_size + 1, self.brush_size + 1)
        # 画笔光标已更新，同步当前光标状态
        self._update_cursor_for_state()

    def paintEvent(self, event):
        """重写 paintEvent：自己绘制图像，避免 setPixmap 重置光标导致闪烁。

        QLabel.setPixmap() 内部会触发 Qt 光标状态重置，在涂抹时频繁调用
        会导致画笔光标与默认箭头光标之间频繁切换。改为在 paintEvent 中直接
        绘制缓存的 _scaled_pixmap 与 mask 叠加层，绕过 setPixmap。
        """
        # 先调用基类 paintEvent 绘制背景/边框/文字（由 stylesheet 控制）
        super().paintEvent(event)
        # 在基类绘制的内容之上叠加显示图像与 mask 叠加层（两层分开绘制，
        # 避免涂抹时每帧对显示图像做 QPixmap 深拷贝）
        pm = self._scaled_pixmap
        if pm is not None and not pm.isNull():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawPixmap(self.offset_x, self.offset_y, pm)
            overlay = self._overlay_pixmap
            if overlay is not None and not overlay.isNull():
                painter.drawPixmap(self.offset_x, self.offset_y, overlay)
            # B7: 叠加当前笔画的增量层（包围盒区域，偏移到显示坐标）
            active = self._active_overlay
            if active is not None and not active.isNull() and self._active_bbox is not None:
                x0, y0 = self._active_bbox[0], self._active_bbox[1]
                painter.drawPixmap(
                    self.offset_x + int(x0 * self.image_scale),
                    self.offset_y + int(y0 * self.image_scale),
                    active)
            painter.end()

    def _create_picker_cursor(self):
        """创建拾色器光标（十字准心）"""
        size = 21
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(255, 255, 255, 220), 2)
        painter.setPen(pen)
        painter.drawLine(10, 2, 10, 8)
        painter.drawLine(10, 12, 10, 18)
        painter.drawLine(2, 10, 8, 10)
        painter.drawLine(12, 10, 18, 10)
        pen2 = QPen(QColor(0, 0, 0, 180), 1)
        painter.setPen(pen2)
        painter.drawLine(10, 2, 10, 8)
        painter.drawLine(10, 12, 10, 18)
        painter.drawLine(2, 10, 8, 10)
        painter.drawLine(12, 10, 18, 10)
        painter.end()
        self._picker_cursor = QCursor(pixmap, 10, 10)

    def start_color_picking(self):
        """进入拾色器模式"""
        if self.original_pixmap.isNull():
            return
        self._picking_color = True
        self._create_picker_cursor()
        self._update_cursor_for_state()

    def _is_pos_over_image(self, pos):
        if self.original_pixmap.isNull():
            return False
        img_w = int(self._img_w * self.image_scale)
        img_h = int(self._img_h * self.image_scale)
        return (self.offset_x <= pos.x() < self.offset_x + img_w and
                self.offset_y <= pos.y() < self.offset_y + img_h)

    def _widget_to_image_coords(self, pos):
        x = (pos.x() - self.offset_x) / self.image_scale
        y = (pos.y() - self.offset_y) / self.image_scale
        # 边界检查，防止越界坐标
        x = max(0, min(int(x), self._img_w - 1))
        y = max(0, min(int(y), self._img_h - 1))
        return x, y

    def _paint_mask(self, pos, value=255):
        if self.mask is None or self.original_pixmap.isNull():
            return
        ix, iy = self._widget_to_image_coords(pos)
        r = max(1, int(self.brush_size / self.image_scale))
        prev = self.last_point  # B7: 记录上一点，用于把连线段也纳入包围盒
        cv2.circle(self.mask, (ix, iy), r, value, -1)
        if prev is not None:
            cv2.line(self.mask, prev, (ix, iy), value, max(1, r * 2))
        self.last_point = (ix, iy)
        # B7: 扩展当前笔画包围盒（笔刷半径 + 线段范围 + 2px 余量）
        pad = r + 2
        bx0 = max(0, ix - pad)
        by0 = max(0, iy - pad)
        bx1 = min(self._img_w, ix + pad + 1)
        by1 = min(self._img_h, iy + pad + 1)
        if prev is not None:
            bx0 = min(bx0, prev[0] - pad)
            by0 = min(by0, prev[1] - pad)
            bx1 = max(bx1, prev[0] + pad + 1)
            by1 = max(by1, prev[1] + pad + 1)
        if self._active_bbox is None:
            self._active_bbox = (bx0, by0, bx1, by1)
        else:
            ax0, ay0, ax1, ay1 = self._active_bbox
            self._active_bbox = (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1))
        self._mask_dirty = True
        self._request_display_update()

    def mousePressEvent(self, event):
        # C11: 空格按住 + 左键拖拽平移
        if event.button() == Qt.LeftButton and self._space_panning:
            self._panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        # 中键按下：开始平移（缩放后拖拽移动图像）
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if self.original_pixmap.isNull():
            return
        if event.button() == Qt.LeftButton:
            # 拾色器模式
            if self._picking_color:
                pos = event.position().toPoint()
                if self._is_pos_over_image(pos):
                    ix, iy = self._widget_to_image_coords(pos)
                    if self.current_image is not None:
                        pixel = self.current_image[iy, ix]
                        # 确保像素值可解包为 BGR 三通道
                        if len(pixel) >= 3:
                            b, g, r = int(pixel[0]), int(pixel[1]), int(pixel[2])
                        else:
                            # 灰度图：R=G=B=灰度值
                            v = int(pixel) if np.ndim(pixel) == 0 else int(pixel[0])
                            r = g = b = v
                        self.color_picked.emit(r, g, b)
                else:
                    # 点击图像外区域，取消拾色器
                    self.color_picked.emit(-1, -1, -1)
                # 无论是否成功拾取，都退出拾色器模式
                self._picking_color = False
                self._update_cursor_for_state()
                return
            # 消除笔模式
            if not self._processing:
                # 取消待发射的笔画结束信号（快速连续笔画会被合并到当前笔画，
                # mask 尚未清零，两笔会一起消除）
                self._stroke_timer.stop()
                self.drawing = True
                self.last_point = None
                self._committed_overlay = None  # B7: 新笔画，基底层待重建
                self._active_bbox = None
                self._paint_mask(event.position().toPoint())
        elif event.button() == Qt.RightButton:
            # 右键取消拾色器模式
            if self._picking_color:
                self._picking_color = False
                self.color_picked.emit(-1, -1, -1)  # 发送取消信号
                self._update_cursor_for_state()
            # C11: 右键橡皮擦——擦除已涂抹的 mask（与左键涂抹同一笔画流程）
            elif not self._processing and self._is_pos_over_image(event.position().toPoint()):
                self._stroke_timer.stop()
                self._erasing = True
                self.last_point = None
                self._committed_overlay = None  # B7: 新笔画，基底层待重建
                self._active_bbox = None
                self._paint_mask(event.position().toPoint(), value=0)

    def _update_cursor_for_state(self):
        """根据当前状态统一设置光标，避免多处重复代码导致不一致"""
        if self._panning:
            self.setCursor(Qt.ClosedHandCursor)
            return
        # C11: 空格按住时显示平移光标
        if self._space_panning:
            self.setCursor(Qt.OpenHandCursor)
            return
        if not self._cursor_over_image or self.original_pixmap.isNull():
            self.unsetCursor()
            return
        if self._processing:
            self.setCursor(Qt.WaitCursor)
        elif self._picking_color:
            self.setCursor(self._picker_cursor)
        else:
            self.setCursor(self._brush_cursor)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()

        # 拖拽平移（中键或空格+左键）
        if self._panning:
            want_pan = (event.buttons() & Qt.MiddleButton) or \
                       (self._space_panning and (event.buttons() & Qt.LeftButton))
            if want_pan:
                dx = pos.x() - self._pan_start.x()
                dy = pos.y() - self._pan_start.y()
                self._pan_offset.setX(self._pan_offset.x() + dx)
                self._pan_offset.setY(self._pan_offset.y() + dy)
                self._pan_start = pos
                self._update_display()
                self._smooth_render_timer.start()  # B8: 平移结束 300ms 后平滑重渲染
                event.accept()
                return
            else:
                # 按键已释放但 _panning 未重置（边缘情况）
                self._panning = False

        # 更新鼠标是否在图像上方，并始终同步光标状态
        # 必须每次都调用 _update_cursor_for_state，因为 Qt 内部事件
        # （如 repaint、layout 变化）可能在 mouseMoveEvent 之间重置光标
        over = self._is_pos_over_image(pos)
        self._cursor_over_image = over
        self._update_cursor_for_state()

        # 左键涂抹：仅在图像区域内绘制，避免拖出边界时沿边框画线
        if self.drawing and (event.buttons() & Qt.LeftButton):
            if self._is_pos_over_image(pos):
                self._paint_mask(pos)
            else:
                # 拖出边界：暂停绘制并重置连线起点，
                # 重新进入图像时不会画出一条横穿空白区的长线
                self.last_point = None

        # C11: 右键橡皮擦拖拽擦除
        if self._erasing and (event.buttons() & Qt.RightButton):
            if self._is_pos_over_image(pos):
                self._paint_mask(pos, value=0)
            else:
                self.last_point = None

    def enterEvent(self, event):
        if not self.original_pixmap.isNull():
            self._cursor_over_image = True
            self._update_cursor_for_state()
        super().enterEvent(event)

    def keyPressEvent(self, event):
        # C11: 空格按住进入平移模式（配合左键拖拽移动图像）
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_panning = True
            self._update_cursor_for_state()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        # C11: 空格释放退出平移模式
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_panning = False
            if self._panning:
                self._panning = False
            self._update_cursor_for_state()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def leaveEvent(self, event):
        self._cursor_over_image = False
        self.unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing:
            self.drawing = False
            self.last_point = None
            # B7: 笔画结束，清空增量层，下一次显示更新全量重建叠加层
            self._committed_overlay = None
            self._active_bbox = None
            if self.mask is not None and self._mask_dirty:
                # 延迟发射笔画结束信号：给双击留出取消窗口，
                # 同时快速连续笔画会被合并为一次消除
                self._stroke_timer.start()
        elif event.button() == Qt.RightButton and self._erasing:
            # C11: 橡皮擦笔画结束（与左键同一笔画结束流程）
            self._erasing = False
            self.last_point = None
            self._committed_overlay = None
            self._active_bbox = None
            if self.mask is not None and self._mask_dirty:
                self._stroke_timer.start()
        elif self._panning and (event.button() == Qt.MiddleButton or
                                (self._space_panning and event.button() == Qt.LeftButton)):
            # C11: 中键或空格+左键平移结束
            self._panning = False
            self._update_cursor_for_state()

    def _emit_stroke_finished(self):
        """延迟发射笔画结束信号（可被双击/新笔画取消）"""
        if self.drawing:
            return
        if self.mask is not None and self._mask_dirty:
            self.stroke_finished.emit()

    def wheelEvent(self, event):
        """鼠标滚轮缩放：向上放大，向下缩小"""
        if self.original_pixmap.isNull():
            event.ignore()
            return

        # 获取滚轮角度，向上为正，向下为负
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return

        # C11: Ctrl+滚轮 调节画笔大小（每次滚动一格 ±2，范围 2~100）
        if event.modifiers() & Qt.ControlModifier:
            step = 2 if delta > 0 else -2
            new_size = max(2, min(100, self.brush_size + step))
            if new_size != self.brush_size:
                self.brush_size = new_size
                self._update_brush_cursor()
                self.brush_size_changed.emit(new_size)
            event.accept()
            return

        # 缩放因子：每次滚动 15°（标准鼠标一格）缩放 15%
        steps = delta / 120.0  # 标准鼠标一格 = 120
        factor = 1.15 ** steps

        old_zoom = self._zoom_level
        new_zoom = self._zoom_level * factor

        # 限制缩放范围：0.1x ~ 8x
        new_zoom = max(0.1, min(8.0, new_zoom))

        if abs(new_zoom - old_zoom) < 0.001:
            event.accept()
            return

        # 以鼠标位置为中心缩放：调整平移偏移使鼠标下的图像点保持不动
        mouse_pos = event.position().toPoint()
        # 鼠标相对于图像中心的偏移
        center_x = self.width() / 2 + self._pan_offset.x()
        center_y = self.height() / 2 + self._pan_offset.y()
        dx = mouse_pos.x() - center_x
        dy = mouse_pos.y() - center_y

        # 缩放后，同样的图像点在屏幕上的位置会按比例移动
        # 为保持鼠标下的点不动，需要调整平移偏移
        scale_ratio = new_zoom / old_zoom
        self._pan_offset.setX(int(self._pan_offset.x() - dx * (scale_ratio - 1)))
        self._pan_offset.setY(int(self._pan_offset.y() - dy * (scale_ratio - 1)))

        self._zoom_level = new_zoom
        self._update_display()
        # B8: 缩放交互开始/持续，300ms 后平滑重渲染
        self._smooth_render_timer.start()
        # 缩放后同步光标状态
        self._cursor_over_image = self._is_pos_over_image(mouse_pos)
        self._update_cursor_for_state()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        """双击重置缩放和平移，恢复适应窗口"""
        if self.original_pixmap.isNull():
            return
        if event.button() == Qt.LeftButton:
            # 取消待发射的笔画结束信号，撤销双击第一击产生的涂抹点
            self._stroke_timer.stop()
            if self.drawing:
                self.drawing = False
                self.last_point = None
            if self.mask is not None and self._mask_dirty:
                self.mask.fill(0)
                self._mask_dirty = False
                self._committed_overlay = None  # B7: mask 已清空
                self._active_bbox = None
            self._zoom_level = 1.0
            self._pan_offset = QPoint(0, 0)
            self._update_display()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._request_display_update()

    def apply_result(self, result_img, allow_size_change=False):
        """应用修复结果

        allow_size_change: 是否允许结果图像与当前图像尺寸不同
            outpaint 模式下结果图像会比原图大，需要设为 True
        """
        # 校验结果图像尺寸与当前图像一致
        # outpaint 等模式会改变图像尺寸，此时不应 resize
        if result_img is not None and self.current_image is not None:
            if result_img.shape[:2] != self.current_image.shape[:2]:
                if not allow_size_change:
                    # 尺寸不匹配且不允许变化，resize 到当前图像尺寸
                    result_img = cv2.resize(result_img, (self.current_image.shape[1], self.current_image.shape[0]),
                                            interpolation=cv2.INTER_LINEAR)
                # else: outpaint 等模式，接受新尺寸
        self.current_image = result_img
        self.original_pixmap = cv2_to_qpixmap(result_img)
        # 更新图像尺寸记录（outpaint 等模式会改变尺寸）
        self._img_h, self._img_w = result_img.shape[:2]
        self._image_rev += 1  # 使缩放缓存失效
        # 尺寸变化时重新创建 mask（outpaint 后图像变大，旧 mask 尺寸不匹配）
        if self.mask is not None:
            if self.mask.shape[:2] != result_img.shape[:2]:
                self.mask = np.zeros(result_img.shape[:2], dtype=np.uint8)
            else:
                self.mask.fill(0)
        self._mask_dirty = False
        self._committed_overlay = None  # B7: mask 已重建，基底层失效
        self._active_bbox = None
        # 将修复结果推入 undo 栈作为新状态
        # _push_undo 保存当前 current_image（修复后），作为 undo 的目标
        # undo 栈设计：栈顶始终是当前状态，undo 弹出当前状态后显示上一状态
        self._push_undo()
        self._update_display()
        self.image_changed.emit()

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            # 只接受图像文件，避免拖入非图像文件时弹出错误对话框
            url = event.mimeData().urls()[0]
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp')):
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp')):
                self._drop_file = file_path
                self.image_changed.emit()



# ─────────────────── 主窗口 ───────────────────

class MainWindow(QMainWindow):
    # 两次推理之间的 GPU 冷却间隔（秒）：避免连续消除时 GPU 满载叠加发热
    INFER_COOLDOWN_SEC = 1.0

    def __init__(self):
        super().__init__()
        self.setWindowTitle("WatermarkEraser - 消除笔 v4.0")
        self.setMinimumSize(1000, 700)
        self.resize(1200, 780)

        # 设置窗口图标（任务栏和标题栏显示 LOGO）
        self._set_window_icon()

        self.source_image = None
        self.result_image = None
        self.eraser_worker = None
        self._current_file_path = ""
        self._initial_image = None
        self._processing = False  # 标记是否正在处理中
        self._image_version = 0   # 图像版本号，用于检测加载新图像后丢弃旧 worker 结果
        self._worker_version = 0  # 当前 worker 对应的图像版本号
        self._stale_worker = None  # 保留旧 worker 引用，防止 GC 在线程运行期间回收
        self._progress_timer = None  # 修复进度提示定时器
        self._processing_start_time = None  # 修复开始时间
        self._last_infer_end_ts = 0.0  # 上次推理结束时间，用于 GPU 冷却间隔

        self._apply_style()
        self._create_menu()
        self._create_toolbar()
        self._create_ui()
        self._create_statusbar()
        self._load_settings()  # A4: 恢复上次的引擎/笔刷/窗口/保存设置
        self._update_button_states()
        self._preload_ai_models()  # 后台预加载 AI 模型，避免首次使用卡顿
        self._create_desktop_shortcut()  # 首次运行时创建桌面快捷方式

    def _set_window_icon(self):
        """设置窗口图标（任务栏和标题栏显示 LOGO）"""
        from PySide6.QtGui import QIcon
        app_dir = _get_app_dir()
        # 查找图标文件：优先 _internal 目录（打包后图标在此），其次 exe 同目录，最后源码目录
        icon_paths = [
            os.path.join(app_dir, "图片处理.ico"),
            os.path.join(os.path.dirname(sys.executable), "图片处理.ico"),
        ]
        for icon_path in icon_paths:
            if os.path.isfile(icon_path):
                self.setWindowIcon(QIcon(icon_path))
                return

    # ─────────────── A4: QSettings 持久化 ───────────────
    def _get_settings(self):
        from PySide6.QtCore import QSettings
        return QSettings("WatermarkEraser", "WatermarkEraser")

    def _load_settings(self):
        """启动时恢复上次的引擎选择、笔刷大小、窗口几何与保存目录/格式"""
        try:
            s = self._get_settings()
            geo = s.value("window/geometry")
            if geo is not None:
                try:
                    self.restoreGeometry(geo)
                except Exception:
                    pass
            engine = s.value("engine/selected", "")
            if engine:
                idx = self.engine_combo.findData(engine)
                if idx >= 0:
                    self.engine_combo.setCurrentIndex(idx)
            try:
                brush = int(s.value("brush/size", 20))
            except (TypeError, ValueError):
                brush = 20
            self.brush_slider.setValue(max(2, min(100, brush)))
            self._last_save_dir = s.value("save/last_dir", "") or ""
            self._last_save_format = s.value("save/last_format", "PNG (*.png)") or "PNG (*.png)"
        except Exception:
            self._last_save_dir = ""
            self._last_save_format = "PNG (*.png)"

    def _save_settings(self):
        """关闭窗口时持久化当前设置"""
        try:
            s = self._get_settings()
            s.setValue("window/geometry", self.saveGeometry())
            s.setValue("engine/selected", self.engine_combo.currentData())
            s.setValue("brush/size", self.brush_slider.value())
            s.setValue("save/last_dir", getattr(self, "_last_save_dir", ""))
            s.setValue("save/last_format", getattr(self, "_last_save_format", "PNG (*.png)"))
            s.sync()
        except Exception:
            pass

    def _create_desktop_shortcut(self):
        """首次运行时在桌面创建快捷方式"""
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders") as key:
                desktop, _ = winreg.QueryValueEx(key, "Desktop")
        except Exception:
            return

        shortcut_path = os.path.join(desktop, "WatermarkEraser.lnk")
        # 快捷方式已存在则跳过
        if os.path.isfile(shortcut_path):
            return

        # 只在打包模式下创建快捷方式
        if not getattr(sys, 'frozen', False):
            return

        exe_path = sys.executable
        # 查找图标：优先 _internal 目录（打包后图标在此），其次 exe 同目录
        icon_candidates = [
            os.path.join(_get_app_dir(), "图片处理.ico"),
            os.path.join(os.path.dirname(exe_path), "图片处理.ico"),
        ]
        icon_path = ""
        for candidate in icon_candidates:
            if os.path.isfile(candidate):
                icon_path = candidate
                break

        # 使用 PowerShell 创建快捷方式
        import subprocess
        ps_script = f"""
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut('{shortcut_path}')
$sc.TargetPath = '{exe_path}'
$sc.WorkingDirectory = '{os.path.dirname(exe_path)}'
$sc.Description = 'WatermarkEraser - AI 水印消除工具'
"""
        if icon_path:
            ps_script += f"$sc.IconLocation = '{icon_path}, 0'\n"
        ps_script += "$sc.Save()\n"

        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True, text=True, timeout=10
            )
        except Exception:
            pass

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e2e; }
            QWidget { color: #cdd6f4; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; }
            QGroupBox {
                border: 1px solid #45475a; border-radius: 8px;
                margin-top: 12px; padding-top: 16px;
                font-weight: bold; font-size: 13px;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #89b4fa;
            }
            QPushButton {
                background-color: #313244; border: 1px solid #45475a; border-radius: 6px;
                padding: 8px 16px; font-size: 13px; min-height: 20px;
            }
            QPushButton:hover { background-color: #45475a; border-color: #89b4fa; }
            QPushButton:pressed { background-color: #585b70; }
            QPushButton:disabled { background-color: #1e1e2e; color: #585b70; border-color: #313244; }
            QPushButton#primaryBtn { background-color: #a6e3a1; color: #1e1e2e; font-weight: bold; border: none; }
            QPushButton#primaryBtn:hover { background-color: #94e2d5; }
            QPushButton#primaryBtn:disabled { background-color: #45475a; color: #585b70; }
            QPushButton#dangerBtn { background-color: #f38ba8; color: #1e1e2e; font-weight: bold; border: none; }
            QPushButton#dangerBtn:hover { background-color: #eba0ac; }
            QPushButton#successBtn { background-color: #89b4fa; color: #1e1e2e; font-weight: bold; border: none; }
            QPushButton#successBtn:hover { background-color: #74c7ec; }
            QPushButton#pickerBtn { background-color: #313244; color: #7f849c; border: 1px solid #45475a; font-weight: bold; }
            QPushButton#pickerBtn:hover { background-color: #45475a; color: #cdd6f4; }
            QPushButton#pickerBtn[active="true"] { background-color: #89b4fa; color: #1e1e2e; border: 2px solid #74c7ec; }
            QSlider::groove:horizontal { height: 6px; background: #313244; border-radius: 3px; }
            QSlider::handle:horizontal { background: #89b4fa; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
            QSlider::sub-page:horizontal { background: #89b4fa; border-radius: 3px; }
            QSlider::groove:horizontal:disabled { background: #1e1e2e; }
            QSlider::handle:horizontal:disabled { background: #585b70; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
            QSlider::sub-page:horizontal:disabled { background: #585b70; border-radius: 3px; }
            QComboBox {
                background-color: #313244; border: 1px solid #45475a; border-radius: 6px;
                padding: 6px 12px; min-height: 20px;
            }
            QComboBox::drop-down { border: none; }
            QComboBox QAbstractItemView {
                background-color: #313244; border: 1px solid #45475a;
                selection-background-color: #89b4fa; selection-color: #1e1e2e;
            }
            QStatusBar { background-color: #181825; color: #a6adc8; font-size: 12px; }
            QToolBar { background-color: #181825; border: none; spacing: 6px; padding: 4px; }
            QMenuBar { background-color: #181825; color: #cdd6f4; }
            QMenuBar::item:selected { background-color: #313244; }
            QMenu { background-color: #313244; border: 1px solid #45475a; }
            QMenu::item:selected { background-color: #89b4fa; color: #1e1e2e; }
        """)

    def _create_menu(self):
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("文件(&F)")
        self._add_action(file_menu, "打开图像(&O)", "Ctrl+O", self.open_image)
        self.action_save = self._add_action(file_menu, "保存结果(&S)", "Ctrl+S", self.save_result)
        file_menu.addSeparator()
        self._add_action(file_menu, "退出(&Q)", "Ctrl+Q", self.close)

        edit_menu = menu_bar.addMenu("编辑(&E)")
        self.action_undo = self._add_action(edit_menu, "撤销(&Z)", "Ctrl+Z", self.undo)
        self.action_redo = self._add_action(edit_menu, "重做(&Y)", "Ctrl+Y", self.redo)

        help_menu = menu_bar.addMenu("帮助(&H)")
        self._add_action(help_menu, "关于(&A)", "", self._show_about)

    def _add_action(self, menu, text, shortcut, callback):
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(callback)
        menu.addAction(action)
        return action

    def _create_toolbar(self):
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(20, 20))
        self.addToolBar(toolbar)

        self.tb_open = QPushButton("  打开图像  ")
        self.tb_open.clicked.connect(self.open_image)
        toolbar.addWidget(self.tb_open)
        toolbar.addSeparator()

        self.tb_save = QPushButton("  保存结果  ")
        self.tb_save.clicked.connect(self.save_result)
        toolbar.addWidget(self.tb_save)
        toolbar.addSeparator()

        self.tb_undo = QPushButton("  撤销  ")
        self.tb_undo.clicked.connect(self.undo)
        toolbar.addWidget(self.tb_undo)

        self.tb_redo = QPushButton("  重做  ")
        self.tb_redo.clicked.connect(self.redo)
        toolbar.addWidget(self.tb_redo)
        toolbar.addSeparator()

        self.tb_reset = QPushButton("  重置  ")
        self.tb_reset.setObjectName("dangerBtn")
        self.tb_reset.clicked.connect(self.reset_all)
        toolbar.addWidget(self.tb_reset)

    def _create_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # 左侧图像区域
        source_layout = QVBoxLayout()
        source_layout.setContentsMargins(0, 0, 0, 0)
        self.source_label = ImageLabel()
        self.source_label.image_changed.connect(self._on_image_changed)
        self.source_label.stroke_finished.connect(self._on_stroke_finished)
        self.source_label.color_picked.connect(self._on_color_picked)
        source_layout.addWidget(self.source_label)
        main_layout.addLayout(source_layout, stretch=1)

        # 右侧控制面板
        panel_scroll = QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setMaximumWidth(260)
        panel_scroll.setMinimumWidth(220)
        panel_scroll.setStyleSheet("QScrollArea { border: none; background-color: #1e1e2e; }")

        panel_widget = QWidget()
        panel_layout = QVBoxLayout(panel_widget)
        panel_layout.setContentsMargins(4, 4, 4, 4)
        panel_layout.setSpacing(10)

        # 画笔设置（C13: 拆分到 _create_brush_group）
        self._create_brush_group(panel_layout)

        # AI 引擎设置（C13: 拆分到 _create_engine_group）
        self._create_engine_group(panel_layout)

        # PowerPaint 设置（C13: 拆分到 _create_powerpaint_group）
        self._create_powerpaint_group(panel_layout)

        # 信息（C13: 拆分到 _create_info_group）
        self._create_info_group(panel_layout)

        # 拾色器（C13: 拆分到 _create_picker_group）
        self._create_picker_group(panel_layout)

        panel_layout.addStretch()
        panel_scroll.setWidget(panel_widget)
        main_layout.addWidget(panel_scroll, stretch=0)

    def _create_brush_group(self, panel_layout):
        """画笔设置分组"""
        brush_group = QGroupBox("画笔设置")
        brush_layout = QVBoxLayout(brush_group)

        brush_size_layout = QHBoxLayout()
        brush_size_layout.addWidget(QLabel("画笔大小:"))
        self.brush_size_label = QLabel("20")
        self.brush_size_label.setMinimumWidth(30)
        self.brush_size_label.setStyleSheet("color: #89b4fa; font-weight: bold;")
        brush_size_layout.addWidget(self.brush_size_label)
        brush_layout.addLayout(brush_size_layout)

        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setRange(2, 100)
        self.brush_slider.setValue(20)
        self.brush_slider.valueChanged.connect(self._on_brush_size_changed)
        brush_layout.addWidget(self.brush_slider)
        # C11: Ctrl+滚轮调节画笔大小时，同步右侧滑块（滑块变化又会触发 _on_brush_size_changed）
        self.source_label.brush_size_changed.connect(self.brush_slider.setValue)
        panel_layout.addWidget(brush_group)

    def _create_engine_group(self, panel_layout):
        """AI 引擎选择分组"""
        engine_group = QGroupBox("AI 引擎")
        engine_layout = QVBoxLayout(engine_group)

        engine_select_layout = QHBoxLayout()
        engine_select_layout.addWidget(QLabel("引擎:"))
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("自动选择", "auto")
        self.engine_combo.addItem("PowerPaint V1", "powerpaint")
        self.engine_combo.addItem("MIGAN", "migan")
        self.engine_combo.addItem("传统算法", "traditional")
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        # 根据可用模型设置默认选项（必须在信号连接之后，确保 _on_engine_changed 被触发）
        if _powerpaint_available():
            self.engine_combo.setCurrentIndex(1)  # PowerPaint 可用时默认选中
        elif _migan_available():
            self.engine_combo.setCurrentIndex(0)  # 仅 MIGAN 可用时默认自动
        engine_select_layout.addWidget(self.engine_combo, stretch=1)
        engine_layout.addLayout(engine_select_layout)

        # 引擎状态提示
        self.engine_status_label = QLabel()
        self.engine_status_label.setWordWrap(True)
        self.engine_status_label.setStyleSheet("color: #a6adc8; font-size: 11px;")
        self._update_engine_status()
        engine_layout.addWidget(self.engine_status_label)

        panel_layout.addWidget(engine_group)

    def _create_powerpaint_group(self, panel_layout):
        """PowerPaint 设置分组：修复模式 / 提示词 / 拟合度 / 扩展比例"""
        self.pp_group = QGroupBox("PowerPaint 设置")
        pp_layout = QVBoxLayout(self.pp_group)

        # 修复模式选择
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("模式:"))
        self.pp_mode_combo = QComboBox()
        self.pp_mode_combo.addItem("纯净消除", "remove")
        self.pp_mode_combo.addItem("智能填充", "fill")
        self.pp_mode_combo.addItem("形状引导", "shape")
        self.pp_mode_combo.addItem("图像扩展", "outpaint")
        self.pp_mode_combo.addItem("老照片修复", "restore")
        self.pp_mode_combo.currentIndexChanged.connect(self._on_pp_mode_changed)
        mode_layout.addWidget(self.pp_mode_combo, stretch=1)

        # 一键修复按钮（仅老照片修复模式可见）
        self.btn_one_click_restore = QPushButton("一键修复")
        self.btn_one_click_restore.setObjectName("oneClickRestoreBtn")
        self.btn_one_click_restore.setFixedHeight(28)
        self.btn_one_click_restore.setCursor(Qt.PointingHandCursor)
        self.btn_one_click_restore.clicked.connect(self._on_one_click_restore)
        self.btn_one_click_restore.setVisible(False)  # 默认隐藏，仅老照片修复模式显示
        self.btn_one_click_restore.setStyleSheet(
            "QPushButton#oneClickRestoreBtn {"
            "  background-color: #f9e2af; color: #1e1e2e; border: none;"
            "  border-radius: 6px; padding: 4px 12px; font-size: 12px; font-weight: bold;"
            "}"
            "QPushButton#oneClickRestoreBtn:hover {"
            "  background-color: #f5c2e7;"
            "}"
            "QPushButton#oneClickRestoreBtn:pressed {"
            "  background-color: #cba6f7;"
            "}"
            "QPushButton#oneClickRestoreBtn:disabled {"
            "  background-color: #45475a; color: #585b70;"
            "}"
        )
        mode_layout.addWidget(self.btn_one_click_restore)

        self.btn_start_outpaint = QPushButton("开始扩展")
        self.btn_start_outpaint.setObjectName("startOutpaintBtn")
        self.btn_start_outpaint.setFixedHeight(28)
        self.btn_start_outpaint.setCursor(Qt.PointingHandCursor)
        self.btn_start_outpaint.clicked.connect(self._on_start_outpaint)
        self.btn_start_outpaint.setVisible(False)  # 默认隐藏，仅图像扩展模式显示
        self.btn_start_outpaint.setStyleSheet(
            "QPushButton#startOutpaintBtn {"
            "  background-color: #89b4fa; color: #1e1e2e; border: none;"
            "  border-radius: 6px; padding: 4px 12px; font-size: 12px; font-weight: bold;"
            "}"
            "QPushButton#startOutpaintBtn:hover {"
            "  background-color: #b4befe;"
            "}"
            "QPushButton#startOutpaintBtn:pressed {"
            "  background-color: #74c7ec;"
            "}"
            "QPushButton#startOutpaintBtn:disabled {"
            "  background-color: #45475a; color: #585b70;"
            "}"
        )
        mode_layout.addWidget(self.btn_start_outpaint)

        pp_layout.addLayout(mode_layout)

        # 提示词输入
        prompt_header_layout = QHBoxLayout()
        self.pp_prompt_label = QLabel("提示词:")
        prompt_header_layout.addWidget(self.pp_prompt_label)
        self.btn_prompt_guide = QPushButton("提示词说明")
        self.btn_prompt_guide.setObjectName("promptGuideBtn")
        self.btn_prompt_guide.setFixedHeight(22)
        self.btn_prompt_guide.setCursor(Qt.PointingHandCursor)
        self.btn_prompt_guide.clicked.connect(self._show_prompt_guide)
        self.btn_prompt_guide.setStyleSheet(
            "QPushButton#promptGuideBtn {"
            "  background-color: #45475a; color: #89b4fa; border: none;"
            "  border-radius: 4px; padding: 2px 8px; font-size: 10px;"
            "}"
            "QPushButton#promptGuideBtn:hover {"
            "  background-color: #585b70; color: #b4befe;"
            "}"
        )
        prompt_header_layout.addStretch()
        prompt_header_layout.addWidget(self.btn_prompt_guide)
        pp_layout.addLayout(prompt_header_layout)

        self.pp_prompt_edit = QLineEdit()
        self.pp_prompt_edit.setPlaceholderText("切换到「智能填充」或「形状引导」模式后可输入")
        self.pp_prompt_edit.setStyleSheet(
            "QLineEdit { background-color: #313244; border: 1px solid #45475a; "
            "border-radius: 6px; padding: 6px 10px; color: #cdd6f4; font-size: 12px; }"
            "QLineEdit:disabled { background-color: #1e1e2e; color: #585b70; }"
            "QLineEdit:focus { border-color: #89b4fa; }"
        )
        self.pp_prompt_edit.setEnabled(False)  # 默认纯净消除模式，禁用提示词
        pp_layout.addWidget(self.pp_prompt_edit)

        # 负提示词输入
        self.pp_neg_prompt_label = QLabel("负提示词:")
        pp_layout.addWidget(self.pp_neg_prompt_label)

        self.pp_neg_prompt_edit = QLineEdit()
        self.pp_neg_prompt_edit.setPlaceholderText("描述你不想出现的内容（可选）...")
        self.pp_neg_prompt_edit.setStyleSheet(
            "QLineEdit { background-color: #313244; border: 1px solid #45475a; "
            "border-radius: 6px; padding: 6px 10px; color: #cdd6f4; font-size: 12px; }"
            "QLineEdit:disabled { background-color: #1e1e2e; color: #585b70; }"
            "QLineEdit:focus { border-color: #f38ba8; }"
        )
        self.pp_neg_prompt_edit.setEnabled(False)
        pp_layout.addWidget(self.pp_neg_prompt_edit)

        # 形状拟合度滑块（仅shape模式可用）
        fitting_header_layout = QHBoxLayout()
        self.pp_fitting_label = QLabel("拟合度:")
        fitting_header_layout.addWidget(self.pp_fitting_label)
        fitting_header_layout.addStretch()
        self.btn_fitting_guide = QPushButton("说明")
        self.btn_fitting_guide.setObjectName("fittingGuideBtn")
        self.btn_fitting_guide.setFixedHeight(22)
        self.btn_fitting_guide.setCursor(Qt.PointingHandCursor)
        self.btn_fitting_guide.clicked.connect(self._show_fitting_guide)
        self.btn_fitting_guide.setStyleSheet(
            "QPushButton#fittingGuideBtn {"
            "  background-color: #45475a; color: #89b4fa; border: none;"
            "  border-radius: 4px; padding: 2px 8px; font-size: 10px;"
            "}"
            "QPushButton#fittingGuideBtn:hover {"
            "  background-color: #585b70; color: #b4befe;"
            "}"
        )
        fitting_header_layout.addWidget(self.btn_fitting_guide)
        pp_layout.addLayout(fitting_header_layout)

        fitting_layout = QHBoxLayout()
        self.pp_fitting_slider = QSlider(Qt.Horizontal)
        self.pp_fitting_slider.setRange(0, 100)
        self.pp_fitting_slider.setValue(100)  # 默认1.0
        self.pp_fitting_slider.setEnabled(False)
        self.pp_fitting_value_label = QLabel("1.00")
        self.pp_fitting_value_label.setFixedWidth(35)
        self.pp_fitting_value_label.setStyleSheet("color: #cdd6f4; font-size: 11px;")
        self.pp_fitting_slider.valueChanged.connect(
            lambda v: self.pp_fitting_value_label.setText(f"{v / 100:.2f}"))
        fitting_layout.addWidget(self.pp_fitting_slider, stretch=1)
        fitting_layout.addWidget(self.pp_fitting_value_label)
        pp_layout.addLayout(fitting_layout)

        # 图像扩展比例（仅outpaint模式可用）
        expand_header_layout = QHBoxLayout()
        self.pp_expand_label = QLabel("扩展比例:")
        expand_header_layout.addWidget(self.pp_expand_label)
        expand_header_layout.addStretch()
        self.btn_expand_guide = QPushButton("说明")
        self.btn_expand_guide.setObjectName("expandGuideBtn")
        self.btn_expand_guide.setFixedHeight(22)
        self.btn_expand_guide.setCursor(Qt.PointingHandCursor)
        self.btn_expand_guide.clicked.connect(self._show_expand_guide)
        self.btn_expand_guide.setStyleSheet(
            "QPushButton#expandGuideBtn {"
            "  background-color: #45475a; color: #89b4fa; border: none;"
            "  border-radius: 4px; padding: 2px 8px; font-size: 10px;"
            "}"
            "QPushButton#expandGuideBtn:hover {"
            "  background-color: #585b70; color: #b4befe;"
            "}"
        )
        expand_header_layout.addWidget(self.btn_expand_guide)
        pp_layout.addLayout(expand_header_layout)

        expand_layout = QHBoxLayout()
        expand_layout.addWidget(QLabel("水平:"))
        self.pp_h_expand_spin = QDoubleSpinBox()
        self.pp_h_expand_spin.setRange(1.0, 3.0)
        self.pp_h_expand_spin.setSingleStep(0.1)
        self.pp_h_expand_spin.setValue(1.5)
        self.pp_h_expand_spin.setEnabled(False)
        self.pp_h_expand_spin.setStyleSheet(
            "QDoubleSpinBox { background-color: #313244; border: 1px solid #45475a; "
            "border-radius: 4px; padding: 3px; color: #cdd6f4; }"
            "QDoubleSpinBox:disabled { background-color: #1e1e2e; color: #585b70; }")
        expand_layout.addWidget(self.pp_h_expand_spin)
        expand_layout.addWidget(QLabel("垂直:"))
        self.pp_v_expand_spin = QDoubleSpinBox()
        self.pp_v_expand_spin.setRange(1.0, 3.0)
        self.pp_v_expand_spin.setSingleStep(0.1)
        self.pp_v_expand_spin.setValue(1.5)
        self.pp_v_expand_spin.setEnabled(False)
        self.pp_v_expand_spin.setStyleSheet(
            "QDoubleSpinBox { background-color: #313244; border: 1px solid #45475a; "
            "border-radius: 4px; padding: 3px; color: #cdd6f4; }"
            "QDoubleSpinBox:disabled { background-color: #1e1e2e; color: #585b70; }")
        expand_layout.addWidget(self.pp_v_expand_spin)
        pp_layout.addLayout(expand_layout)

        # 模式说明
        self.pp_mode_desc = QLabel("智能识别背景纹理，无痕移除水印/物体")
        self.pp_mode_desc.setWordWrap(True)
        self.pp_mode_desc.setStyleSheet("color: #7f849c; font-size: 11px;")
        pp_layout.addWidget(self.pp_mode_desc)

        panel_layout.addWidget(self.pp_group)

    def _create_info_group(self, panel_layout):
        """图像信息分组"""
        info_group = QGroupBox("图像信息")
        info_layout = QVBoxLayout(info_group)
        self.info_label = QLabel("未加载图像")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: #a6adc8; font-size: 12px;")
        info_layout.addWidget(self.info_label)
        panel_layout.addWidget(info_group)

    def _create_picker_group(self, panel_layout):
        """拾色器分组"""
        picker_group = QGroupBox("拾色器")
        picker_layout = QVBoxLayout(picker_group)

        picker_top = QHBoxLayout()
        self.btn_pick_color = QPushButton("  拾取颜色  ")
        self.btn_pick_color.setObjectName("pickerBtn")
        self.btn_pick_color.clicked.connect(self._start_color_picking)
        picker_top.addWidget(self.btn_pick_color)
        picker_layout.addLayout(picker_top)

        # 颜色预览 + 信息
        color_info_layout = QHBoxLayout()
        self.color_preview = QLabel()
        self.color_preview.setFixedSize(40, 40)
        self.color_preview.setStyleSheet("background-color: #000000; border: 2px solid #45475a; border-radius: 6px;")
        color_info_layout.addWidget(self.color_preview)

        self.color_info_label = QLabel("RGB: -\nHEX: -\nHSV: -")
        self.color_info_label.setStyleSheet("color: #a6adc8; font-size: 11px;")
        self.color_info_label.setWordWrap(True)
        self.color_info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        color_info_layout.addWidget(self.color_info_label, stretch=1)
        picker_layout.addLayout(color_info_layout)

        panel_layout.addWidget(picker_group)

    def _create_statusbar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        # 检测 AI 模型状态
        ai_status = self._check_ai_status()
        self.status_bar.showMessage(f"就绪 - 打开或拖入图像，左键涂抹消除，松开自动修复 | Ctrl+Z 撤销 | {ai_status}")
        # 右侧官网链接
        link_label = QLabel('更多"开箱即用"免费工具，请到官网下载：'
                            '<a href="https://ai.wangzha178.com" style="color:#89b4fa;">https://ai.wangzha178.com</a>')
        link_label.setOpenExternalLinks(True)
        link_label.setStyleSheet("color: #a6adc8; font-size: 11px; padding-right: 4px;")
        link_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.status_bar.addPermanentWidget(link_label)

    def _check_ai_status(self):
        """检测 AI 模型是否可用"""
        engines = []
        if _powerpaint_available():
            engines.append("PowerPaint V1")
        if _migan_available():
            engines.append("MIGAN")
        if engines:
            return f"AI 引擎: {', '.join(engines)}（已就绪）"
        return "AI 引擎: 未安装（使用传统算法）"

    def _preload_ai_models(self):
        """后台预加载 AI 模型，避免首次使用时卡顿"""
        # 优先预加载 PowerPaint，其次 MIGAN
        pp_available = _powerpaint_available()
        migan_available = _migan_available()
        if not pp_available and not migan_available:
            return

        class PreloadWorker(QThread):
            preload_done = Signal()  # 避免遮蔽 QThread 内建的 finished 信号

            def run(self_inner):
                try:
                    if pp_available and not self_inner.isInterruptionRequested():
                        _get_powerpaint_pipeline()
                    if migan_available and not self_inner.isInterruptionRequested():
                        _get_migan_session()
                except Exception:
                    pass
                self_inner.preload_done.emit()

        self._preload_worker = PreloadWorker()
        self._preload_worker.preload_done.connect(self._on_preload_finished)
        self._preload_worker.start()

    def _on_preload_finished(self):
        """预加载完成，更新状态栏与引擎状态"""
        self._update_engine_status()
        ai_status = self._check_ai_status()
        self.status_bar.showMessage(f"就绪 - 打开或拖入图像，左键涂抹消除，松开自动修复 | Ctrl+Z 撤销 | {ai_status}")
        self._check_vram_pressure()

    def _set_status_message(self, msg):
        """安全设置状态栏消息（初始化期间状态栏可能尚未创建）"""
        if hasattr(self, 'status_bar'):
            self.status_bar.showMessage(msg)

    def _check_vram_pressure(self):
        """显存余量不足时的自动缓解：释放可秒级重建的 MIGAN 会话，并提示用户"""
        temp, free_mb = _get_gpu_stats()
        if free_mb is None or free_mb >= 1500:
            return
        # MIGAN 会话重建代价低（秒级），优先释放
        if _MODEL_SESSION is not None and not self._processing:
            if _release_migan_session():
                _, free_mb = _get_gpu_stats()
                self._update_engine_status()
                self._set_status_message(
                    f"显存不足（余量 {free_mb} MB），已自动释放 MIGAN 会话（使用时会自动重建）")
        # PowerPaint 重新加载代价高（10-30 秒），不自动释放，仅提示
        if free_mb is not None and free_mb < 1500 and _POWERPAINT_PIPELINE is not None \
                and not self._processing:
            self._set_status_message(
                f"显存余量不足（{free_mb} MB）：建议切换到 MIGAN 引擎，或关闭其他占用显存的程序")

    def _on_brush_size_changed(self, value):
        self.brush_size_label.setText(str(value))
        self.source_label.brush_size = value
        self.source_label._update_brush_cursor()

    def _on_engine_changed(self, index):
        """引擎切换事件"""
        engine = self.engine_combo.currentData()
        # ── 释放不再使用的模型，降低常驻显存与 GPU 基线温度 ──
        # 推理进行中不释放（_release_powerpaint 内部有锁保护，此处也跳过）
        if not self._processing:
            if engine == "migan":
                if _release_powerpaint():
                    self._set_status_message("已释放 PowerPaint 显存（切换回该引擎时将自动重新加载）")
            elif engine == "traditional":
                released_any = _release_powerpaint()
                if _release_migan_session():
                    released_any = True
                if released_any:
                    self._set_status_message("已释放 AI 模型显存（使用时会自动重新加载）")
        self._update_engine_status()
        # PowerPaint 设置面板仅在选择 PowerPaint 或 auto 时可用
        engine = self.engine_combo.currentData()
        pp_relevant = engine in ("auto", "powerpaint")
        if hasattr(self, 'pp_group'):
            self.pp_group.setEnabled(pp_relevant)
        if hasattr(self, 'pp_mode_combo'):
            if pp_relevant:
                # PowerPaint 引擎：解锁全部5种模式
                self.pp_mode_combo.setEnabled(not self._processing)
                self._on_pp_mode_changed(self.pp_mode_combo.currentIndex())
            else:
                # 非 PowerPaint 引擎：锁定为"纯净消除"
                self.pp_mode_combo.setCurrentIndex(0)  # 强制切回"纯净消除"
                self.pp_mode_combo.setEnabled(False)
                if hasattr(self, 'pp_mode_desc'):
                    self.pp_mode_desc.setText("当前引擎仅支持纯净消除")
        # 同步更新所有按钮和输入框状态
        self._update_button_states()

    def _update_engine_status(self):
        """更新引擎状态提示"""
        # 初始化时 engine_status_label 可能尚未创建
        if not hasattr(self, 'engine_status_label'):
            return
        engine = self.engine_combo.currentData()
        if engine == "powerpaint":
            if not _powerpaint_available():
                self.engine_status_label.setText("PowerPaint V1: 未安装模型\n请将模型放入 models/powerpaint_v1/")
                self.engine_status_label.setStyleSheet("color: #f38ba8; font-size: 11px;")
            elif _POWERPAINT_PIPELINE is not None:
                self.engine_status_label.setText("PowerPaint V1: 模型已加载（常驻显存）")
                self.engine_status_label.setStyleSheet("color: #a6e3a1; font-size: 11px;")
            else:
                self.engine_status_label.setText("PowerPaint V1: 模型已就绪（未加载，首次使用需 10-30 秒）")
                self.engine_status_label.setStyleSheet("color: #f9e2af; font-size: 11px;")
        elif engine == "migan":
            if not _migan_available():
                self.engine_status_label.setText("MIGAN: 未安装模型")
                self.engine_status_label.setStyleSheet("color: #f38ba8; font-size: 11px;")
            elif _MODEL_SESSION is not None:
                self.engine_status_label.setText("MIGAN: 模型已加载（常驻显存）")
                self.engine_status_label.setStyleSheet("color: #a6e3a1; font-size: 11px;")
            else:
                self.engine_status_label.setText("MIGAN: 模型已就绪（未加载，首次使用秒级加载）")
                self.engine_status_label.setStyleSheet("color: #f9e2af; font-size: 11px;")
        elif engine == "traditional":
            self.engine_status_label.setText("传统算法: 始终可用")
            self.engine_status_label.setStyleSheet("color: #a6adc8; font-size: 11px;")
        else:  # auto
            engines = []
            if _powerpaint_available():
                engines.append("PowerPaint")
            if _migan_available():
                engines.append("MIGAN")
            if engines:
                self.engine_status_label.setText(f"可用引擎: {' > '.join(engines)} > 传统")
                self.engine_status_label.setStyleSheet("color: #a6e3a1; font-size: 11px;")
            else:
                self.engine_status_label.setText("无 AI 模型，将使用传统算法")
                self.engine_status_label.setStyleSheet("color: #f9e2af; font-size: 11px;")

    def _on_pp_mode_changed(self, index):
        """PowerPaint 模式切换事件"""
        mode = self.pp_mode_combo.currentData()
        can_edit = self.pp_group.isEnabled() and not self._processing

        # 提示词与负提示词：仅「智能填充」模式可输入
        prompt_enabled = can_edit and mode == "fill"

        # 根据模式启用/禁用各控件
        if mode == "remove":
            self.pp_prompt_edit.setEnabled(False)
            self.pp_neg_prompt_edit.setEnabled(False)
            self.pp_fitting_slider.setEnabled(False)
            self.pp_h_expand_spin.setEnabled(False)
            self.pp_v_expand_spin.setEnabled(False)
            self.pp_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.pp_neg_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.btn_one_click_restore.setVisible(False)
            self.btn_start_outpaint.setVisible(False)
            self.pp_mode_desc.setText("智能识别背景纹理，无痕移除水印/物体")
        elif mode == "fill":
            self.pp_prompt_edit.setEnabled(prompt_enabled)
            self.pp_neg_prompt_edit.setEnabled(prompt_enabled)
            self.pp_fitting_slider.setEnabled(False)
            self.pp_h_expand_spin.setEnabled(False)
            self.pp_v_expand_spin.setEnabled(False)
            self.pp_prompt_edit.setPlaceholderText("中/英文均可，如：一只可爱的猫咪 或 a cute cat")
            self.pp_neg_prompt_edit.setPlaceholderText("英文输入，英文逗号分隔，如 blurry, deformed")
            self.btn_one_click_restore.setVisible(False)
            self.btn_start_outpaint.setVisible(False)
            self.pp_mode_desc.setText(
                "根据提示词生成指定内容，替换涂抹区域"
            )
            if prompt_enabled:
                self.pp_prompt_edit.setFocus()
        elif mode == "shape":
            self.pp_prompt_edit.setEnabled(False)
            self.pp_neg_prompt_edit.setEnabled(False)
            self.pp_fitting_slider.setEnabled(can_edit)
            self.pp_h_expand_spin.setEnabled(False)
            self.pp_v_expand_spin.setEnabled(False)
            self.pp_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.pp_neg_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.btn_one_click_restore.setVisible(False)
            self.btn_start_outpaint.setVisible(False)
            self.pp_mode_desc.setText("按涂抹形状生成内容，拟合度控制贴合程度\n0.5=自然形态，0.95=严格贴合涂抹形状")
        elif mode == "outpaint":
            self.pp_prompt_edit.setEnabled(False)
            self.pp_neg_prompt_edit.setEnabled(False)
            self.pp_fitting_slider.setEnabled(False)
            self.pp_h_expand_spin.setEnabled(can_edit)
            self.pp_v_expand_spin.setEnabled(can_edit)
            self.pp_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.pp_neg_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.btn_one_click_restore.setVisible(False)
            self.btn_start_outpaint.setVisible(True)
            self.btn_start_outpaint.setEnabled(can_edit)
            self.pp_mode_desc.setText("扩展图像边界，调整水平/垂直扩展比例\n1.0=不扩展，1.5=扩展50%，2.0=扩展一倍")
        elif mode == "restore":
            self.pp_prompt_edit.setEnabled(False)
            self.pp_neg_prompt_edit.setEnabled(False)
            self.pp_fitting_slider.setEnabled(False)
            self.pp_h_expand_spin.setEnabled(False)
            self.pp_v_expand_spin.setEnabled(False)
            self.pp_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.pp_neg_prompt_edit.setPlaceholderText("切换到「智能填充」模式后可输入")
            self.btn_one_click_restore.setVisible(True)
            self.btn_one_click_restore.setEnabled(can_edit)
            self.btn_start_outpaint.setVisible(False)
            self.pp_mode_desc.setText(
                "修复老照片划痕、破损、霉斑\n"
                "涂抹局部区域精确修复，或点击「一键修复」自动检测并修复全图损伤"
            )

    def _on_one_click_restore(self):
        """一键修复老照片：自动检测损伤区域并修复全图"""
        if self._processing:
            return
        if self.source_label.current_image is None:
            QMessageBox.information(self, "提示", "请先加载一张老照片")
            return

        # 自动检测损伤区域
        self.status_bar.showMessage("正在检测老照片损伤区域...")
        QApplication.processEvents()  # 让状态栏立即更新

        auto_mask = _detect_old_photo_damage(self.source_label.current_image)

        # 检查是否检测到损伤
        if not np.any(auto_mask):
            QMessageBox.information(
                self, "提示",
                "未检测到明显的损伤区域。\n\n"
                "可能原因：\n"
                "1. 照片保存较好，无需修复\n"
                "2. 损伤较轻微，检测灵敏度不足\n\n"
                "建议：使用画笔手动涂抹需要修复的区域"
            )
            self.status_bar.showMessage("未检测到明显损伤")
            return

        mask_ratio = np.count_nonzero(auto_mask) / (auto_mask.shape[0] * auto_mask.shape[1])
        damage_pct = int(mask_ratio * 100)

        # 确认对话框
        reply = QMessageBox.question(
            self, "一键修复确认",
            f"检测到损伤区域约占图像 {damage_pct}%\n\n"
            f"将使用 PowerPaint V1 老照片修复模式自动修复全图损伤。\n"
            f"修复可能需要较长时间，是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        if reply == QMessageBox.No:
            self.status_bar.showMessage("一键修复已取消")
            return

        # 如果旧 worker 仍在运行，丢弃其结果
        if self.eraser_worker is not None and self.eraser_worker.isRunning():
            self._disconnect_worker_signals()
            self.eraser_worker.requestInterruption()
            self._stale_worker = self.eraser_worker

        self._processing = True
        self.source_label._processing = True
        self._worker_version = self._image_version
        self._processing_start_time = None
        self.status_bar.showMessage("一键修复中... AI 正在修复老照片损伤")
        self.source_label._update_cursor_for_state()
        self._update_button_states()
        self.btn_one_click_restore.setEnabled(False)

        import time
        self._processing_start_time = time.time()
        self._watchdog_limit_sec = 300  # C12: 一键修复全图推理耗时更长，放宽到 300 秒
        self._progress_timer = QTimer(self)
        self._progress_timer.timeout.connect(self._update_processing_progress)
        self._progress_timer.start(2000)

        try:
            self.eraser_worker = EraserWorker(
                self.source_label.current_image.copy(),
                auto_mask,
                engine="powerpaint",
                pp_mode="restore",
                pp_prompt="",
                pp_negative_prompt="",
                pp_fitting_degree=1.0,
                pp_v_expansion=1.0,
                pp_h_expansion=1.0,
                one_click_restore=True,
            )
            self.eraser_worker.result_ready.connect(self._on_eraser_finished)
            self.eraser_worker.failed.connect(self._on_eraser_error)
            self.eraser_worker.start()
        except Exception as e:
            self._processing = False
            self.source_label._processing = False
            self.eraser_worker = None
            self._restore_cursor()
            self._update_button_states()
            self.status_bar.showMessage(f"一键修复启动失败: {e}")

    def _on_start_outpaint(self):
        """开始图像扩展"""
        if self._processing:
            return
        if self.source_label.current_image is None:
            QMessageBox.information(self, "提示", "请先加载一张图片")
            return

        h_exp = self.pp_h_expand_spin.value()
        v_exp = self.pp_v_expand_spin.value()

        if h_exp <= 1.0 and v_exp <= 1.0:
            QMessageBox.information(
                self, "提示",
                "水平或垂直扩展比例至少有一个需要大于 1.0\n\n"
                "1.0 = 不扩展，1.5 = 扩展 50%，2.0 = 扩展一倍"
            )
            return

        # 确认对话框
        h, w = self.source_label.current_image.shape[:2]
        new_w = int(w * h_exp)
        new_h = int(h * v_exp)
        reply = QMessageBox.question(
            self, "图像扩展确认",
            f"原始尺寸：{w} × {h}\n"
            f"扩展后尺寸：{new_w} × {new_h}\n\n"
            f"水平扩展：{h_exp:.1f}x  垂直扩展：{v_exp:.1f}x\n\n"
            f"将使用 PowerPaint V1 扩展图像边界，是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        if reply == QMessageBox.No:
            self.status_bar.showMessage("图像扩展已取消")
            return

        # 如果旧 worker 仍在运行，丢弃其结果
        if self.eraser_worker is not None and self.eraser_worker.isRunning():
            self._disconnect_worker_signals()
            self.eraser_worker.requestInterruption()
            self._stale_worker = self.eraser_worker

        self._processing = True
        self.source_label._processing = True
        self._worker_version = self._image_version
        self._processing_start_time = None
        self.status_bar.showMessage("图像扩展中... AI 正在扩展图像边界")
        self.source_label._update_cursor_for_state()
        self._update_button_states()
        self.btn_start_outpaint.setEnabled(False)

        import time
        self._processing_start_time = time.time()
        self._watchdog_limit_sec = 120  # C12: 图像扩展 120 秒超时
        self._progress_timer = QTimer(self)
        self._progress_timer.timeout.connect(self._update_processing_progress)
        self._progress_timer.start(2000)

        try:
            # outpaint 模式不需要 mask，传入空 mask
            empty_mask = np.zeros(self.source_label.current_image.shape[:2], dtype=np.uint8)
            self.eraser_worker = EraserWorker(
                self.source_label.current_image.copy(),
                empty_mask,
                engine="powerpaint",
                pp_mode="outpaint",
                pp_prompt="",
                pp_negative_prompt="",
                pp_fitting_degree=1.0,
                pp_v_expansion=v_exp,
                pp_h_expansion=h_exp,
            )
            self.eraser_worker.result_ready.connect(self._on_eraser_finished)
            self.eraser_worker.failed.connect(self._on_eraser_error)
            self.eraser_worker.start()
        except Exception as e:
            self._processing = False
            self.source_label._processing = False
            self.eraser_worker = None
            self._restore_cursor()
            self._update_button_states()
            self.status_bar.showMessage(f"图像扩展启动失败: {e}")

    def _start_color_picking(self):
        """进入拾色器模式"""
        if self.source_label.original_pixmap.isNull():
            return
        self.source_label.start_color_picking()
        self.btn_pick_color.setProperty("active", True)
        self.btn_pick_color.style().unpolish(self.btn_pick_color)
        self.btn_pick_color.style().polish(self.btn_pick_color)
        self.status_bar.showMessage("拾色器：点击画面拾取颜色... 点击右键取消拾色器")

    def _on_color_picked(self, r, g, b):
        """拾色器完成，更新颜色信息"""
        self.btn_pick_color.setProperty("active", False)
        self.btn_pick_color.style().unpolish(self.btn_pick_color)
        self.btn_pick_color.style().polish(self.btn_pick_color)
        # r=g=b=-1 表示取消拾色器模式（右键或点击图像外区域）
        if r < 0 or g < 0 or b < 0:
            self.status_bar.showMessage("拾色器已取消")
            return
        hex_color = f"#{r:02X}{g:02X}{b:02X}"
        # 计算 HSV（OpenCV 范围：H:0-179, S:0-255, V:0-255）
        bgr = np.uint8([[[b, g, r]]])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h_raw, s_raw, v_raw = hsv[0][0]
        # 转换为标准范围：H:0-360°, S:0-100%, V:0-100%
        h_deg = int(h_raw * 2)
        s_pct = round(s_raw / 255.0 * 100, 1)
        v_pct = round(v_raw / 255.0 * 100, 1)

        self.color_preview.setStyleSheet(
            f"background-color: rgb({r},{g},{b}); border: 2px solid #45475a; border-radius: 6px;"
        )
        self.color_info_label.setText(
            f"RGB: {r}, {g}, {b}\n"
            f"HEX: {hex_color}\n"
            f"HSV: {h_deg}°, {s_pct}%, {v_pct}%"
        )
        self.status_bar.showMessage(f"拾取颜色: {hex_color} | RGB({r}, {g}, {b})")

    def _on_image_changed(self):
        """图像被修改（消除笔修复完成或拖拽文件）"""
        # 检查是否是拖拽文件
        if self.source_label._drop_file:
            # 处理中不允许拖拽加载新图像
            if self._processing:
                self.source_label._drop_file = None
                self.status_bar.showMessage("请等待当前修复完成后再打开新图像")
                return
            file_path = self.source_label._drop_file
            self.source_label._drop_file = None
            self._load_image_from_path(file_path)
            return

        # 注意：result_image 在 _on_eraser_finished 的 apply_result 后已更新
        # 此处仅更新按钮状态
        self._update_button_states()

    def _on_stroke_finished(self):
        """一笔涂抹完成，自动修复"""
        if self._processing:
            return
        if self.source_label.current_image is None or self.source_label.mask is None:
            return
        if not self.source_label._mask_dirty:
            return

        # GPU 冷却：上次推理结束后至少间隔 INFER_COOLDOWN_SEC 再启动，
        # 避免连续消除时 GPU 持续满载、温度叠加
        since_last = time.time() - (self._last_infer_end_ts or 0.0)
        if since_last < self.INFER_COOLDOWN_SEC:
            delay_ms = int((self.INFER_COOLDOWN_SEC - since_last) * 1000)
            self._processing = True
            self.source_label._processing = True
            self._update_button_states()
            self.status_bar.showMessage("GPU 冷却中，即将开始修复...")
            QTimer.singleShot(delay_ms, self._launch_stroke_worker)
            return
        self._launch_stroke_worker()

    def _launch_stroke_worker(self):
        """创建并启动消除 worker（冷却到期或无冷却时由 _on_stroke_finished 调用）"""
        # 冷却期间状态可能已变化（用户开始新笔画 / mask 被清空），放弃本次启动
        if self.source_label.current_image is None or self.source_label.mask is None \
                or not self.source_label._mask_dirty or self.source_label.drawing:
            self._processing = False
            self.source_label._processing = False
            self._update_button_states()
            return

        # 如果旧 worker 仍在运行，丢弃其结果
        if self.eraser_worker is not None and self.eraser_worker.isRunning():
            # 断开旧 worker 信号，使其结果不会应用到当前图像
            self._disconnect_worker_signals()
            # 请求中断旧 worker（推理锁会确保串行执行，旧 worker 完成后新 worker 才开始）
            self.eraser_worker.requestInterruption()
            # 不在主线程等待旧 worker，避免 UI 冻结
            # 新 worker 启动后会在推理锁上排队等待
            # 保留旧 worker 引用防止 GC 在线程运行期间回收导致崩溃
            self._stale_worker = self.eraser_worker

        self._processing = True
        self.source_label._processing = True  # 禁止涂抹
        self._worker_version = self._image_version
        self._processing_start_time = None  # 初始化计时器
        self.status_bar.showMessage("消除笔修复中...")
        self.source_label._update_cursor_for_state()
        self._update_button_states()
        # 启动进度提示定时器，让客户知道程序没有卡死
        self._processing_start_time = time.time()
        self._watchdog_limit_sec = 120  # C12: 常规涂抹消除 120 秒超时
        self._progress_timer = QTimer(self)
        self._progress_timer.timeout.connect(self._update_processing_progress)
        self._progress_timer.start(2000)  # 每2秒更新一次

        try:
            # 图像扩展由「开始扩展」按钮触发；在扩展模式下手动涂抹时，
            # 用户意图显然是消除涂抹区域（此前会把涂抹误当成扩展任务，
            # 忽略 mask 直接扩展图像边界），这里强制按纯净消除处理
            pp_mode = self.pp_mode_combo.currentData()
            if pp_mode == "outpaint":
                pp_mode = "remove"
            self.eraser_worker = EraserWorker(
                self.source_label.current_image.copy(),
                self.source_label.mask.copy(),
                engine=self.engine_combo.currentData(),
                pp_mode=pp_mode,
                pp_prompt=self.pp_prompt_edit.text(),
                pp_negative_prompt=self.pp_neg_prompt_edit.text(),
                pp_fitting_degree=self.pp_fitting_slider.value() / 100.0,
                pp_v_expansion=self.pp_v_expand_spin.value(),
                pp_h_expansion=self.pp_h_expand_spin.value(),
            )
            self.eraser_worker.result_ready.connect(self._on_eraser_finished)
            self.eraser_worker.failed.connect(self._on_eraser_error)
            self.eraser_worker.start()
        except Exception as e:
            # worker 创建/启动失败，恢复状态避免 UI 卡死
            self._processing = False
            self.source_label._processing = False
            self.eraser_worker = None
            self._restore_cursor()
            self._update_button_states()
            self.status_bar.showMessage(f"修复启动失败: {e}")

    def _disconnect_worker_signals(self):
        """安全断开 worker 信号"""
        if self.eraser_worker is not None:
            try:
                self.eraser_worker.result_ready.disconnect(self._on_eraser_finished)
            except (RuntimeError, TypeError):
                pass
            try:
                self.eraser_worker.failed.disconnect(self._on_eraser_error)
            except (RuntimeError, TypeError):
                pass

    def _on_eraser_finished(self, result, engine_name):
        # 忽略旧 worker 的过期结果：断开信号后，已入队的信号仍会被投递
        # 必须检查 sender 是否为当前 worker，否则旧 worker 的回调会覆盖新 worker 的状态
        sender = self.sender()
        if sender is not self.eraser_worker:
            return
        self._stop_progress_timer()  # 停止进度提示定时器
        self._last_infer_end_ts = time.time()  # 记录推理结束时间，供下次冷却间隔使用
        self._processing = False
        self.source_label._processing = False  # 恢复涂抹
        # 断开旧 worker 信号
        self._disconnect_worker_signals()
        # 延迟清除 worker 引用：finished 信号发出时 QThread 可能还没完全退出
        # 立即清除引用会导致 Python GC 回收 QThread 对象，触发崩溃
        # "QThread: Destroyed while thread is still running"
        finished_worker = self.eraser_worker
        self.eraser_worker = None
        self._stale_worker = None
        # 保留引用直到线程完全结束（延迟检查）
        # 使用弱引用避免窗口关闭后定时器回调访问已销毁的对象
        import weakref
        weak_self = weakref.ref(self)
        def _safe_cleanup_worker():
            if finished_worker is not None and finished_worker.isRunning():
                # 线程仍在运行，再等一会（但检查窗口是否已关闭）
                w = weak_self()
                if w is not None:
                    QTimer.singleShot(500, _safe_cleanup_worker)
                # 窗口已关闭，不再递归，finished_worker 引用自然释放
            # 线程已结束，引用可安全释放（finished_worker 超出作用域后 GC 回收）
        QTimer.singleShot(500, _safe_cleanup_worker)
        # 恢复光标
        self._restore_cursor()
        # 检查图像是否已更换，防止旧结果应用到新图像
        if self._worker_version != self._image_version:
            # 图像已更换，清除当前 mask（如果有）并更新显示
            if self.source_label.mask is not None:
                self.source_label.mask.fill(0)
                self.source_label._mask_dirty = False
                self.source_label._update_display()
            self._update_button_states()
            return
        # 检查修复结果是否有效
        if result is None:
            if self.source_label.mask is not None:
                self.source_label.mask.fill(0)
                self.source_label._mask_dirty = False
                self.source_label._update_display()
            self._update_button_states()
            self.status_bar.showMessage("修复失败（无结果），请重试")
            return
        # 仅 outpaint 模式允许结果图像尺寸变化（扩展后图像比原图大）
        is_outpaint = (hasattr(self, 'pp_mode_combo') and
                       self.pp_mode_combo.currentData() == "outpaint")
        self.source_label.apply_result(result, allow_size_change=is_outpaint)
        self.result_image = result  # 立即更新 result_image，确保保存的是最新结果
        self._update_button_states()
        self.status_bar.showMessage(f"消除完成（{engine_name}）！继续涂抹或 Ctrl+Z 撤销")
        self._check_vram_pressure()

    def _on_eraser_error(self, err_msg):
        # 忽略旧 worker 的过期错误：与 _on_eraser_finished 相同的竞态防护
        sender = self.sender()
        if sender is not self.eraser_worker:
            return
        self._stop_progress_timer()  # 停止进度提示定时器
        self._last_infer_end_ts = time.time()  # 记录推理结束时间，供下次冷却间隔使用
        self._processing = False
        self.source_label._processing = False  # 恢复涂抹
        # 断开旧 worker 信号
        self._disconnect_worker_signals()
        # 延迟清除 worker 引用（与 _on_eraser_finished 相同的原因）
        finished_worker = self.eraser_worker
        self.eraser_worker = None
        self._stale_worker = None
        import weakref
        weak_self = weakref.ref(self)
        def _safe_cleanup_worker():
            if finished_worker is not None and finished_worker.isRunning():
                w = weak_self()
                if w is not None:
                    QTimer.singleShot(500, _safe_cleanup_worker)
        QTimer.singleShot(500, _safe_cleanup_worker)
        # 恢复光标
        self._restore_cursor()
        self._update_button_states()
        # 检查图像是否已更换，避免对旧图像的错误弹窗
        if self._worker_version != self._image_version:
            return
        # 修复失败时清除 mask，避免残留绿色遮罩
        if self.source_label.mask is not None:
            self.source_label.mask.fill(0)
            self.source_label._mask_dirty = False
            self.source_label._update_display()
        # 使用 QTimer 延迟显示错误对话框，避免在信号处理中阻塞事件循环
        # 这可以防止在 QMessageBox 显示期间其他信号被处理导致竞态条件
        # 使用弱引用避免窗口关闭后操作已销毁的对象
        import weakref
        weak_self = weakref.ref(self)
        def _show_error(msg):
            w = weak_self()
            if w is not None:
                QMessageBox.critical(w, "错误", f"修复失败: {msg}")
        QTimer.singleShot(0, lambda: _show_error(err_msg))
        self.status_bar.showMessage("修复失败")

    def _restore_cursor(self):
        """恢复光标到正确状态（修复完成后调用）"""
        self.source_label._update_cursor_for_state()

    def _stop_progress_timer(self):
        """停止修复进度提示定时器"""
        if hasattr(self, '_progress_timer') and self._progress_timer is not None:
            self._progress_timer.stop()
            self._progress_timer = None
        self._processing_start_time = None

    def _update_processing_progress(self):
        """定时更新修复进度提示，让客户知道程序没有卡死"""
        if self._processing_start_time is not None:
            elapsed = int(time.time() - self._processing_start_time)
            # C12: 推理超时 watchdog——超过 120 秒强制中断推理并恢复 UI，
            # 防止 worker 卡死（如 GPU 驱动异常、推理死锁）导致界面永久"修复中"
            if elapsed > getattr(self, "_watchdog_limit_sec", 120) and self._processing:
                self._stop_progress_timer()
                self._last_infer_end_ts = time.time()  # 冷却间隔同样生效
                if _POWERPAINT_PIPELINE is not None:
                    _POWERPAINT_PIPELINE._interrupt = True
                worker = self.eraser_worker
                if worker is not None:
                    worker.requestInterruption()
                    # 断开信号并转入 stale 引用：超时后的迟到结果/异常不再应用
                    self._disconnect_worker_signals()
                    self._stale_worker = worker
                    self.eraser_worker = None
                self._processing = False
                self.source_label._processing = False
                self._restore_cursor()
                self._update_button_states()
                self.status_bar.showMessage(
                    "推理超时（120 秒）已自动中断，可重试或切换其他引擎")
                return
            engine = self.engine_combo.currentData()
            engine_name = {"auto": "AI", "powerpaint": "PowerPaint", "migan": "MIGAN", "traditional": "传统算法"}.get(engine, "AI")
            if elapsed < 5:
                msg = f"{engine_name} 修复中... 请稍候"
            elif elapsed < 15:
                msg = f"{engine_name} 修复中... 已等待 {elapsed} 秒"
            else:
                msg = f"{engine_name} 修复中... 已等待 {elapsed} 秒（AI 模型推理较慢，请耐心等待）"
            # 附加 GPU 温度与显存余量，便于用户了解负载状态
            temp, free_mb = _get_gpu_stats()
            if temp is not None:
                msg += f" | GPU {temp}°C"
            if free_mb is not None:
                msg += f" | 显存余量 {free_mb} MB"
            self.status_bar.showMessage(msg)

    def _update_button_states(self):
        has_image = self.source_image is not None
        # 保存按钮：有图像且已做过修改
        # 使用 result_image 标志判断，避免对大图做 array_equal 比较
        has_result = self.result_image is not None
        # PowerPaint 设置是否与当前引擎相关
        pp_relevant = self.engine_combo.currentData() in ("auto", "powerpaint")

        # 菜单栏 action 状态
        self.action_save.setEnabled(has_result and not self._processing)
        self.action_undo.setEnabled(has_image and self.source_label.can_undo() and not self._processing)
        self.action_redo.setEnabled(has_image and self.source_label.can_redo() and not self._processing)

        # 工具栏按钮状态
        self.tb_open.setEnabled(not self._processing)
        self.tb_save.setEnabled(has_result and not self._processing)
        self.tb_undo.setEnabled(has_image and self.source_label.can_undo() and not self._processing)
        self.tb_redo.setEnabled(has_image and self.source_label.can_redo() and not self._processing)
        self.tb_reset.setEnabled(not self._processing)

        # 处理中禁用引擎切换和 PowerPaint 设置，避免客户困惑
        # （当前 worker 使用旧引擎，切换引擎后 UI 与实际不一致）
        self.engine_combo.setEnabled(not self._processing)

        # PowerPaint 子控件（初始化时可能尚未创建）
        if hasattr(self, 'pp_mode_combo'):
            if pp_relevant:
                self.pp_mode_combo.setEnabled(not self._processing)
                mode = self.pp_mode_combo.currentData()
                can_edit_pp = not self._processing and pp_relevant
                # 提示词与负提示词：仅「智能填充」模式可输入
                prompt_enabled = can_edit_pp and mode == "fill"
                self.pp_prompt_edit.setEnabled(prompt_enabled)
                self.pp_neg_prompt_edit.setEnabled(prompt_enabled)
                self.pp_fitting_slider.setEnabled(can_edit_pp and mode == "shape")
                self.pp_fitting_value_label.setEnabled(can_edit_pp and mode == "shape")
                self.pp_h_expand_spin.setEnabled(can_edit_pp and mode == "outpaint")
                self.pp_v_expand_spin.setEnabled(can_edit_pp and mode == "outpaint")
                # 一键修复按钮：仅老照片修复模式可见且可用
                if hasattr(self, 'btn_one_click_restore'):
                    self.btn_one_click_restore.setEnabled(
                        can_edit_pp and mode == "restore" and has_image
                    )
                # 开始扩展按钮：仅图像扩展模式可用
                if hasattr(self, 'btn_start_outpaint'):
                    self.btn_start_outpaint.setEnabled(
                        can_edit_pp and mode == "outpaint" and has_image
                    )
            else:
                # 非 PowerPaint 引擎：锁定模式为"纯净消除"，禁用所有子控件
                self.pp_mode_combo.setEnabled(False)
                self.pp_prompt_edit.setEnabled(False)
                self.pp_neg_prompt_edit.setEnabled(False)
                self.pp_fitting_slider.setEnabled(False)
                self.pp_fitting_value_label.setEnabled(False)
                self.pp_h_expand_spin.setEnabled(False)
                self.pp_v_expand_spin.setEnabled(False)
                if hasattr(self, 'btn_one_click_restore'):
                    self.btn_one_click_restore.setEnabled(False)
                if hasattr(self, 'btn_start_outpaint'):
                    self.btn_start_outpaint.setEnabled(False)

    def _load_image_from_path(self, file_path):
        # 先停止正在运行的 worker，防止旧结果应用到新图像
        self._cleanup_workers()
        self._processing = False
        self.source_label._processing = False
        self._image_version += 1  # 递增版本号，使旧 worker 结果失效

        # 使用 IMREAD_UNCHANGED 保留 alpha 通道，避免带透明通道的 PNG
        # 丢失透明信息而显示为抠图前的原始图片
        img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            QMessageBox.warning(self, "错误", "无法加载图像，请检查文件格式。")
            return

        # 统一为 8 位 BGR：灰度图、16 位图、浮点图直接进入 AI 管线
        # （cv2.cvtColor / 模型输入构造）会抛异常导致修复失败
        if img.dtype != np.uint8:
            if img.dtype == np.uint16:
                img = cv2.convertScaleAbs(img, alpha=(255.0 / 65535.0))
            else:
                max_val = float(np.max(img)) if img.size else 0.0
                if np.issubdtype(img.dtype, np.floating) and 0 < max_val <= 1.0:
                    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
                else:
                    img = np.clip(img, 0, 255).astype(np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # 记录原图是否有 alpha 通道，用于信息展示
        has_alpha = len(img.shape) == 3 and img.shape[2] == 4

        # 如果是 BGRA 图像，将透明区域合成到白色背景上转为 BGR
        # 这样消除算法（PowerPaint/MIGAN/传统）都能正常处理3通道BGR图像
        if has_alpha:
            alpha = img[:, :, 3].astype(np.float32) / 255.0
            alpha_3 = cv2.merge([alpha, alpha, alpha])
            white = np.ones_like(img[:, :, :3], dtype=np.float32) * 255
            img = (img[:, :, :3].astype(np.float32) * alpha_3 + white * (1 - alpha_3))
            img = np.clip(img, 0, 255).astype(np.uint8)

        self.source_image = img.copy()
        self._initial_image = img.copy()
        self.result_image = None  # 加载新图像时清除旧结果，避免保存按钮误启用
        self._current_file_path = file_path
        self.source_label.set_image(img)

        h, w = img.shape[:2]
        channels = 4 if has_alpha else (img.shape[2] if len(img.shape) == 3 else 1)
        file_size = os.path.getsize(file_path)
        size_str = f"{file_size / 1024:.1f} KB" if file_size < 1024 * 1024 else f"{file_size / (1024*1024):.1f} MB"
        self.info_label.setText(
            f"文件: {os.path.basename(file_path)}\n"
            f"尺寸: {w} × {h}\n"
            f"通道: {channels}{' (含透明通道)' if has_alpha else ''}\n"
            f"大小: {size_str}"
        )
        self.status_bar.showMessage(f"已加载: {os.path.basename(file_path)} ({w}×{h})")
        self._update_button_states()

    def open_image(self):
        # 处理中禁止打开新图像，避免状态混乱
        if self._processing:
            self.status_bar.showMessage("请等待当前修复完成后再打开新图像")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开图像", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp);;所有文件 (*)"
        )
        if not file_path:
            return
        self._load_image_from_path(file_path)

    def undo(self):
        if self._processing:
            return
        if self.source_label.undo():
            self.result_image = self.source_label.current_image
            self._update_button_states()
            self.status_bar.showMessage("已撤销")

    def redo(self):
        if self._processing:
            return
        if self.source_label.redo():
            self.result_image = self.source_label.current_image
            self._update_button_states()
            self.status_bar.showMessage("已重做")

    def save_result(self):
        # 处理中不允许保存，避免保存到不一致的状态
        if self._processing:
            return
        # 保存时使用 source_label.current_image（始终是最新状态），
        # 而不是 self.result_image（可能在 worker 完成前未更新）
        img_to_save = self.source_label.current_image
        if img_to_save is None:
            QMessageBox.warning(self, "提示", "没有可保存的结果。")
            return

        default_name = ""
        if self._current_file_path:
            base = os.path.splitext(self._current_file_path)[0]
            default_name = base + "_no_watermark.png"

        # A4/B9: 使用上次保存目录与格式作为默认值
        last_dir = getattr(self, "_last_save_dir", "") or ""
        if last_dir and os.path.isdir(last_dir):
            if default_name:
                default_name = os.path.join(last_dir, os.path.basename(default_name))
            else:
                default_name = os.path.join(last_dir, "no_watermark.png")

        all_filters = ["PNG (*.png)", "JPEG (*.jpg *.jpeg)", "BMP (*.bmp)", "TIFF (*.tiff)", "所有文件 (*)"]
        fmt = getattr(self, "_last_save_format", "") or "PNG (*.png)"
        if fmt in all_filters:
            all_filters.remove(fmt)
            all_filters.insert(0, fmt)
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self, "保存结果", default_name, ";;".join(all_filters)
        )
        if not file_path:
            return

        ext = os.path.splitext(file_path)[1].lower()
        if not ext:
            ext = ".png"
            file_path += ext
        if ext in ('.jpg', '.jpeg'):
            params = [cv2.IMWRITE_JPEG_QUALITY, 95]
        elif ext == '.png':
            params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
        else:
            params = []

        # A4: 记住本次保存目录与格式
        self._last_save_dir = os.path.dirname(file_path)
        self._last_save_format = selected_filter if selected_filter else fmt

        # B9: 大图（>200 万像素）编码耗时明显，先给状态栏提示
        big_image = img_to_save.shape[0] * img_to_save.shape[1] > 2_000_000
        if big_image:
            self.status_bar.showMessage("保存中...（大图 PNG 编码中）")
            QApplication.processEvents()

        encode_result = cv2.imencode(ext, img_to_save, params)
        if not encode_result[0]:
            QMessageBox.critical(self, "错误", "图像编码失败。")
            return
        try:
            encode_result[1].tofile(file_path)
            self.status_bar.showMessage(f"已保存: {os.path.basename(file_path)}")
            # 不弹窗打断工作流，仅状态栏提示；保存失败时才弹窗
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存失败: {e}")

    def reset_all(self):
        # 先停止正在运行的 worker
        self._cleanup_workers()

        self._processing = False
        self._image_version += 1  # 递增版本号，使旧 worker 结果失效
        self.source_label._processing = False
        self.source_image = None
        self.result_image = None
        self._initial_image = None
        self._current_file_path = ""
        self.source_label.original_pixmap = QPixmap()
        self.source_label._scaled_pixmap = QPixmap()
        self.source_label._scaled_cache_key = None
        self.source_label._overlay_pixmap = None
        self.source_label._committed_overlay = None  # B7: 重置全部状态
        self.source_label._active_bbox = None
        self.source_label._image_rev += 1
        self.source_label.current_image = None
        self.source_label.mask = None
        self.source_label._mask_dirty = False
        self.source_label.drawing = False
        self.source_label.last_point = None
        self.source_label._update_pending = False
        self.source_label._picking_color = False
        self.source_label.image_scale = 1.0
        self.source_label.offset_x = 0
        self.source_label.offset_y = 0
        self.source_label._img_w = 0
        self.source_label._img_h = 0
        self.source_label._undo_stack.clear()
        self.source_label._redo_stack.clear()
        self.source_label._cursor_over_image = False
        self.source_label._drop_file = None
        self.source_label._zoom_level = 1.0
        self.source_label._pan_offset = QPoint(0, 0)
        self.source_label._panning = False
        self.source_label._stroke_timer.stop()
        self.source_label.update()  # 触发 paintEvent 重绘空白背景
        self.source_label.setStyleSheet("QLabel { background-color: #1e1e2e; border: 2px dashed #45475a; border-radius: 8px; }")
        self.info_label.setText("未加载图像")
        # 重置拾色器颜色信息
        self.btn_pick_color.setProperty("active", False)
        self.btn_pick_color.style().unpolish(self.btn_pick_color)
        self.btn_pick_color.style().polish(self.btn_pick_color)
        self.color_preview.setStyleSheet("background-color: #000000; border: 2px solid #45475a; border-radius: 6px;")
        self.color_info_label.setText("RGB: -\nHEX: -\nHSV: -")
        self._update_button_states()
        self.status_bar.showMessage("已重置")

    def _cleanup_workers(self):
        """安全清理后台线程

        请求中断并断开信号，不阻塞主线程等待。
        同时设置 pipeline 的中断标志，使推理循环在当前步完成后退出。
        """
        # 设置 PowerPaint pipeline 中断标志，推理循环每步检查此标志
        # 这样关闭时推理会在 1-2 秒内（当前步完成时）退出，而非等全部步数完成
        if _POWERPAINT_PIPELINE is not None:
            _POWERPAINT_PIPELINE._interrupt = True

        # 每个 worker 的信号-slot 映射
        worker_slots = {
            'eraser_worker': ('result_ready', self._on_eraser_finished, 'failed', self._on_eraser_error),
            '_preload_worker': ('preload_done', self._on_preload_finished),
        }
        for worker_attr, slots in worker_slots.items():
            worker = getattr(self, worker_attr, None)
            if worker is not None:
                if worker.isRunning():
                    worker.requestInterruption()
                # 精确断开该 worker 的信号-slot 连接
                for i in range(0, len(slots), 2):
                    sig_name, slot = slots[i], slots[i + 1]
                    try:
                        getattr(worker, sig_name).disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
                # 关键修复：绝不清除运行中 worker 的引用！
                # PySide6 中 QThread 没有内部自保持引用，Python GC 会回收它
                # 被回收后线程仍在运行 → "QThread: Destroyed while thread is still running" → 进程崩溃
                # 只清除已结束的 worker 引用
                if not worker.isRunning():
                    setattr(self, worker_attr, None)

    def _cleanup_models(self):
        """释放所有 AI 模型资源（GPU 显存、ONNX Session 等）

        关闭时强制释放所有模型，确保 GPU 显存被回收。
        调用前应先调用 _cleanup_workers() 请求中断并断开信号。

        关键设计：
        - 不调用 pipeline.to('cpu')：推理线程可能仍在使用 GPU 上的 pipeline，
          to('cpu') 会移动底层张量导致段错误
        - 不等待锁：推理线程被 _APP_CLOSING 标志中断后会很快退出，
          但我们不等待它释放锁，而是直接将全局变量设为 None
        - 先将局部变量保存 pipeline 引用再 del：避免全局变量已为 None 但对象仍被引用
        """
        global _POWERPAINT_PIPELINE, _POWERPAINT_LOADING, _MODEL_SESSION, _MODEL_LOADING

        # 释放 PowerPaint V1 Pipeline
        # 非阻塞尝试获取锁，获取不到也强制释放（关闭时必须释放 GPU 显存）
        acquired = _POWERPAINT_LOCK.acquire(timeout=0)
        pipeline_to_delete = _POWERPAINT_PIPELINE
        _POWERPAINT_PIPELINE = None
        _POWERPAINT_LOADING = False
        if acquired:
            _POWERPAINT_LOCK.release()

        # 在锁外删除 pipeline 对象（避免持锁时间过长）
        if pipeline_to_delete is not None:
            try:
                del pipeline_to_delete
            except Exception:
                pass

        # 释放 MIGAN ONNX Session
        acquired = _MODEL_LOCK.acquire(timeout=0)
        session_to_delete = _MODEL_SESSION
        _MODEL_SESSION = None
        _MODEL_LOADING = False
        if acquired:
            _MODEL_LOCK.release()

        if session_to_delete is not None:
            try:
                del session_to_delete
            except Exception:
                pass

        # 最终清理 CUDA 缓存
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _show_prompt_guide(self):
        """显示提示词写法说明"""
        guide_html = """
        <style>
            table { border-collapse: collapse; width: 100%; margin: 8px 0; }
            th, td { border: 1px solid #585b70; padding: 5px 10px; text-align: left; }
            th { background-color: #45475a; color: #89b4fa; }
            td { color: #cdd6f4; }
            .tip { color: #a6e3a1; font-weight: bold; }
            .warn { color: #f9e2af; font-weight: bold; }
            .section { color: #89b4fa; font-size: 14px; font-weight: bold; margin-top: 12px; }
        </style>
        <h3 style="color: #89b4fa;">提示词写法指南</h3>

        <p class="section">一、正提示词（描述你想要的内容）</p>
        <p>建议使用<b>英文</b>提示词以获得最佳效果，中文也可用但会自动翻译，可能丢失细节。</p>
        <table>
            <tr><th>中文</th><th>推荐英文提示词</th></tr>
            <tr><td>一朵小红花</td><td>a small red flower, vibrant red petals, soft lighting</td></tr>
            <tr><td>一只可爱的猫咪</td><td>a cute cat, fluffy fur, big eyes, adorable</td></tr>
            <tr><td>蓝天白云</td><td>blue sky with white clouds, clear day</td></tr>
            <tr><td>红苹果</td><td>a red apple, shiny red skin, fresh</td></tr>
            <tr><td>绿色森林</td><td>green forest, tall trees, lush foliage, sunlight</td></tr>
            <tr><td>金色沙滩</td><td>golden sandy beach, warm sunlight, clear water</td></tr>
        </table>

        <p><span class="tip">关键技巧：</span><b>颜色词放最前面</b>，然后是对象，最后是质量描述。<br/>
        这是 SD 模型 cross-attention 机制的特性——越靠前的词权重越高。</p>

        <p class="section">二、负提示词（描述你不想要的内容）</p>
        <p>负提示词用于告诉模型<b>避免生成</b>什么，对提升画面质量非常有效。</p>

        <p><span class="tip">通用负提示词（推荐始终填写）：</span></p>
        <p style="color: #f5e0dc; font-family: monospace; font-size: 11px;">
        worst quality, low quality, normal quality, blurry, ugly, distorted, deformed
        </p>

        <p><span class="tip">针对特定场景的负提示词：</span></p>
        <table>
            <tr><th>场景</th><th>推荐负提示词</th></tr>
            <tr><td>人物/动物</td><td>extra limbs, extra fingers, bad anatomy, mutated, disfigured, poorly drawn face</td></tr>
            <tr><td>建筑/场景</td><td>tilted, crooked, distorted perspective, messy, cluttered</td></tr>
            <tr><td>文字/标志</td><td>text, watermark, logo, signature, letters</td></tr>
            <tr><td>自然/植物</td><td>artificial, plastic, fake looking, oversaturated</td></tr>
            <tr><td>消除物体后</td><td>object, item, remnant, shadow of object, leftover</td></tr>
        </table>

        <p><span class="warn">注意：</span>负提示词不是越多越好，过多会抑制模型创造力，3-8 个关键词即可。</p>

        <p class="section">三、写法要点总结</p>
        <ul>
            <li><b>颜色前置</b>：red flower 而非 flower red，颜色词越靠前权重越高</li>
            <li><b>具体描述</b>：a small red flower 优于 flower，细节越多效果越精准</li>
            <li><b>质量词收尾</b>：末尾加 soft lighting / natural / well-lit 等提升画面质感</li>
            <li><b>负提示词精简</b>：3-8 个关键词，只写你真正想排除的内容</li>
            <li><b>避免矛盾</b>：正负提示词不要出现相同词汇</li>
            <li><b>英文优先</b>：英文提示词效果最稳定，中文会自动翻译但可能不够精确</li>
        </ul>
        """
        msg = QMessageBox(self)
        msg.setWindowTitle("提示词写法说明")
        msg.setTextFormat(Qt.RichText)
        msg.setText(guide_html)
        msg.setStyleSheet(
            "QMessageBox { background-color: #1e1e2e; }"
            "QMessageBox QLabel { color: #cdd6f4; min-width: 520px; min-height: 500px; }"
            "QPushButton { background-color: #45475a; color: #cdd6f4; border: none;"
            "  border-radius: 4px; padding: 6px 20px; font-size: 12px; }"
            "QPushButton:hover { background-color: #585b70; }"
        )
        msg.exec()

    def _show_fitting_guide(self):
        """显示拟合度说明"""
        guide_html = """
        <h3 style="color: #89b4fa;">拟合度说明</h3>
        <p style="color: #cdd6f4;">拟合度控制生成内容与涂抹形状的贴合程度，<b>仅在「形状引导」模式下可用</b>。</p>
        <table style="color: #cdd6f4; border-collapse: collapse; width: 100%;">
            <tr style="border-bottom: 1px solid #45475a;">
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">取值</td>
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">效果</td>
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">适用场景</td>
            </tr>
            <tr style="border-bottom: 1px solid #313244;">
                <td style="padding: 6px;">0.3 - 0.5</td>
                <td style="padding: 6px;">自然形态，生成内容仅参考涂抹轮廓</td>
                <td style="padding: 6px;">涂抹形状只是大致参考，希望生成更自然</td>
            </tr>
            <tr style="border-bottom: 1px solid #313244;">
                <td style="padding: 6px;">0.5 - 0.8</td>
                <td style="padding: 6px;">适度贴合，兼顾形状与自然感</td>
                <td style="padding: 6px;">一般使用，推荐默认值</td>
            </tr>
            <tr>
                <td style="padding: 6px;">0.8 - 1.0</td>
                <td style="padding: 6px;">严格贴合，生成内容紧贴涂抹形状</td>
                <td style="padding: 6px;">需要精确匹配涂抹轮廓（如替换特定形状物体）</td>
            </tr>
        </table>
        <p style="color: #a6adc8; font-size: 11px; margin-top: 10px;">
        提示：拟合度过高可能导致生成内容不自然，过低则形状引导效果不明显。建议从 0.7 开始调整。</p>
        """
        msg = QMessageBox(self)
        msg.setWindowTitle("拟合度说明")
        msg.setTextFormat(Qt.RichText)
        msg.setText(guide_html)
        msg.setStyleSheet(
            "QMessageBox { background-color: #1e1e2e; }"
            "QMessageBox QLabel { color: #cdd6f4; min-width: 480px; }"
            "QPushButton { background-color: #45475a; color: #cdd6f4; border: none;"
            "  border-radius: 4px; padding: 6px 20px; font-size: 12px; }"
            "QPushButton:hover { background-color: #585b70; }"
        )
        msg.exec()

    def _show_expand_guide(self):
        """显示扩展比例说明"""
        guide_html = """
        <h3 style="color: #89b4fa;">扩展比例说明</h3>
        <p style="color: #cdd6f4;">扩展比例控制图像边界向外扩展的幅度，<b>仅在「图像扩展」模式下可用</b>。</p>
        <table style="color: #cdd6f4; border-collapse: collapse; width: 100%;">
            <tr style="border-bottom: 1px solid #45475a;">
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">比例</td>
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">效果</td>
                <td style="padding: 6px; font-weight: bold; color: #89b4fa;">示例</td>
            </tr>
            <tr style="border-bottom: 1px solid #313244;">
                <td style="padding: 6px;">1.0</td>
                <td style="padding: 6px;">不扩展，保持原始尺寸</td>
                <td style="padding: 6px;">—</td>
            </tr>
            <tr style="border-bottom: 1px solid #313244;">
                <td style="padding: 6px;">1.5</td>
                <td style="padding: 6px;">扩展 50%，边界向外延伸</td>
                <td style="padding: 6px;">800×600 → 1200×900</td>
            </tr>
            <tr>
                <td style="padding: 6px;">2.0</td>
                <td style="padding: 6px;">扩展一倍，大幅扩展画面</td>
                <td style="padding: 6px;">800×600 → 1600×1200</td>
            </tr>
        </table>
        <ul style="color: #cdd6f4; margin-top: 10px;">
            <li><b>水平/垂直可分别设置</b>：如水平 2.0 + 垂直 1.0 = 只向左右扩展</li>
            <li><b>配合提示词</b>：扩展区域会根据提示词生成内容，如"蓝天白云"扩展天空</li>
            <li><b>建议值</b>：1.2-1.5 效果最自然，超过 2.0 可能出现重复纹理</li>
        </ul>
        """
        msg = QMessageBox(self)
        msg.setWindowTitle("扩展比例说明")
        msg.setTextFormat(Qt.RichText)
        msg.setText(guide_html)
        msg.setStyleSheet(
            "QMessageBox { background-color: #1e1e2e; }"
            "QMessageBox QLabel { color: #cdd6f4; min-width: 480px; }"
            "QPushButton { background-color: #45475a; color: #cdd6f4; border: none;"
            "  border-radius: 4px; padding: 6px 20px; font-size: 12px; }"
            "QPushButton:hover { background-color: #585b70; }"
        )
        msg.exec()

    def _show_about(self):
        QMessageBox.about(
            self, "关于 WatermarkEraser",
            "<h3>WatermarkEraser 消除笔 v4.0</h3>"
            "<p>PS 级消除笔 - 涂抹即消除</p>"
            "<p><b>AI 引擎（按优先级）:</b></p>"
            "<ul>"
            "<li><b>PowerPaint V1</b> - 语义理解 + 文字提示词控制，无痕修复</li>"
            "<li><b>MIGAN</b> - 语义级理解，效果接近 PS</li>"
            "<li><b>传统算法</b> - 多轮修复 + Poisson 融合 + 色彩/纹理校正</li>"
            "</ul>"
            "<p><b>PowerPaint V1 核心优势:</b></p>"
            "<ul>"
            "<li>纯净消除模式 - 智能识别背景纹理，无痕移除水印/物体</li>"
            "<li>智能填充模式 - 根据提示词生成指定内容</li>"
            "<li>老照片修复模式 - 局部涂抹精确修复 + 一键修复全图损伤</li>"
            "</ul>"
            "<p><b>操作:</b> 左键消除 | Ctrl+Z/Y 撤销重做</p>"
            "<p style='color: #888;'>PySide6 + OpenCV + Diffusers</p>"
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)

    def closeEvent(self, event):
        global _APP_CLOSING
        _APP_CLOSING = True  # 通知所有推理线程立即停止

        # 0. A4: 持久化设置（引擎/笔刷/窗口几何/保存目录格式）
        self._save_settings()

        # 1. 停止所有定时器，防止关闭后回调已销毁的对象
        self._stop_progress_timer()
        # 2. 请求中断所有后台线程并断开信号
        self._cleanup_workers()
        # 3. 短暂等待 worker 线程响应中断（推理中每步会检查 _APP_CLOSING）
        # 每步推理约 1-2 秒，等 3 秒足够让当前步完成并退出
        for worker_attr in ('eraser_worker', '_preload_worker', '_stale_worker'):
            worker = getattr(self, worker_attr, None)
            if worker is not None and worker.isRunning():
                worker.wait(3000)  # 最多等 3 秒
        # 所有线程已结束或超时，安全清除引用
        # ⚠️ 若线程超时仍在运行，必须保留引用（放入模块级列表），否则
        # Python GC 回收 QThread 对象会触发 "QThread: Destroyed while thread
        # is still running" 导致退出时崩溃
        for worker_attr in ('eraser_worker', '_preload_worker', '_stale_worker'):
            worker = getattr(self, worker_attr, None)
            if worker is not None and worker.isRunning():
                _EXIT_THREAD_REFS.append(worker)
            setattr(self, worker_attr, None)
        # 4. 释放所有 AI 模型资源（GPU 显存、ONNX Session 等）
        self._cleanup_models()
        # 5. 最终垃圾回收，确保所有中间张量和 Python 对象被释放
        _release_gpu_memory(force_sync=True)
        event.accept()


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_error.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(err_msg)
        try:
            print(err_msg)
            input("Press Enter to exit...")
        except Exception:
            pass
