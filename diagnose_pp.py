"""诊断 PowerPaint V1 在打包环境中不可用的原因"""
import sys
import os
import traceback

def _get_app_dir():
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    else:
        return os.path.dirname(os.path.abspath(__file__))

log_lines = []
def log(msg):
    print(msg)
    log_lines.append(msg)

try:
    log(f"=== PowerPaint V1 诊断 ===")
    log(f"sys.frozen: {getattr(sys, 'frozen', False)}")
    log(f"_get_app_dir(): {_get_app_dir()}")
    log(f"sys._MEIPASS: {getattr(sys, '_MEIPASS', 'N/A')}")
    log(f"sys.executable: {sys.executable}")
    log(f"cwd: {os.getcwd()}")

    # 1. 检查模型目录
    model_dir = os.path.join(_get_app_dir(), "models", "powerpaint_v1")
    log(f"\n--- 模型目录 ---")
    log(f"model_dir: {model_dir}")
    log(f"model_dir exists: {os.path.isdir(model_dir)}")
    if os.path.isdir(model_dir):
        for root, dirs, files in os.walk(model_dir):
            for f in files:
                fp = os.path.join(root, f)
                size_mb = os.path.getsize(fp) / 1024 / 1024
                log(f"  {os.path.relpath(fp, model_dir)} ({size_mb:.1f} MB)")

    # 2. 检查 powerpaint_src 目录
    pp_src = os.path.join(_get_app_dir(), "powerpaint_src")
    log(f"\n--- powerpaint_src ---")
    log(f"pp_src: {pp_src}")
    log(f"pp_src exists: {os.path.isdir(pp_src)}")
    if os.path.isdir(pp_src):
        for root, dirs, files in os.walk(pp_src):
            for f in files:
                if f.endswith('.py'):
                    fp = os.path.join(root, f)
                    log(f"  {os.path.relpath(fp, pp_src)}")

    # 3. 添加 sys.path
    if pp_src not in sys.path:
        sys.path.insert(0, pp_src)
    log(f"\nsys.path[0:3]: {sys.path[0:3]}")

    # 4. 测试导入
    log(f"\n--- 导入测试 ---")

    try:
        from powerpaint.pipelines.pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
        log("PowerPaintPipeline: OK")
    except Exception as e:
        log(f"PowerPaintPipeline: FAILED - {e}")
        traceback.print_exc()

    try:
        from powerpaint_utils import TokenizerWrapper, EmbeddingLayerWithFixes
        log("TokenizerWrapper: OK")
    except Exception as e:
        log(f"TokenizerWrapper: FAILED - {e}")
        traceback.print_exc()

    try:
        import safetensors.torch
        log("safetensors: OK")
    except Exception as e:
        log(f"safetensors: FAILED - {e}")
        traceback.print_exc()

    try:
        import torch
        log(f"torch: OK, CUDA={torch.cuda.is_available()}")
    except Exception as e:
        log(f"torch: FAILED - {e}")

    try:
        import diffusers
        log(f"diffusers: OK, version={diffusers.__version__}")
    except Exception as e:
        log(f"diffusers: FAILED - {e}")

    try:
        from huggingface_hub import hf_hub_download
        log("huggingface_hub: OK")
    except Exception as e:
        log(f"huggingface_hub: FAILED - {e}")

    try:
        import accelerate
        log(f"accelerate: OK, version={accelerate.__version__}")
    except Exception as e:
        log(f"accelerate: FAILED - {e}")

    # 5. 尝试加载 pipeline
    log(f"\n--- Pipeline 加载测试 ---")
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        pipeline = PowerPaintPipeline.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        log(f"Pipeline loaded OK, device={device}")
        del pipeline
    except Exception as e:
        log(f"Pipeline load FAILED: {e}")
        traceback.print_exc()

    log(f"\n=== 诊断完成 ===")

except Exception as e:
    log(f"诊断脚本异常: {e}")
    traceback.print_exc()

# 写入日志
log_path = os.path.join(os.path.expanduser("~"), "WatermarkEraser_diagnostic.log")
with open(log_path, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print(f"\n日志已保存到: {log_path}")
