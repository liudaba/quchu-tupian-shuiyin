"""快速测试 PowerPaint V1 推理是否正常"""
import sys
import os
import numpy as np
import cv2

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'powerpaint_src'))

# 模拟 _get_app_dir
def _get_app_dir():
    return os.path.dirname(os.path.abspath(__file__))

# 直接调用 _get_powerpaint_pipeline
# 先手动复制关键函数逻辑
import torch
from PIL import Image as PILImage

model_dir = os.path.join(_get_app_dir(), "models", "powerpaint_v1")
pp_src = os.path.join(_get_app_dir(), "powerpaint_src")
if pp_src not in sys.path:
    sys.path.insert(0, pp_src)

print("1. 导入模块...")
from powerpaint.pipelines.pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
from powerpaint_utils import TokenizerWrapper, EmbeddingLayerWithFixes
import safetensors.torch

print("2. 加载 pipeline...")
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipeline = PowerPaintPipeline.from_pretrained(
    model_dir,
    torch_dtype=dtype,
    safety_checker=None,
    requires_safety_checker=False,
)
pipeline = pipeline.to(device)
print(f"   pipeline loaded on {device}")

print("3. 注册 tokens...")
placeholder_tokens = ["P_obj", "P_ctxt", "P_shape"]
num_vectors_per_token = 10
tokenizer_wrapper = TokenizerWrapper(from_pretrained=os.path.join(model_dir, "tokenizer"))
for token in placeholder_tokens:
    tokenizer_wrapper.add_placeholder_token(token, num_vec_per_token=num_vectors_per_token)
pipeline.tokenizer = tokenizer_wrapper

print("4. 加载 text_encoder weights...")
te_path = os.path.join(model_dir, "text_encoder", "model.safetensors")
te_state_dict = safetensors.torch.load_file(te_path)

pipeline.text_encoder.resize_token_embeddings(len(tokenizer_wrapper.wrapped))

wrapped_weight_key = "text_model.embeddings.token_embedding.wrapped.weight"
if wrapped_weight_key in te_state_dict:
    wrapped_weight = te_state_dict[wrapped_weight_key].to(dtype).to(device)
    current_weight = pipeline.text_encoder.text_model.embeddings.token_embedding.weight.data
    min_rows = min(wrapped_weight.shape[0], current_weight.shape[0])
    current_weight[:min_rows] = wrapped_weight[:min_rows]
    print(f"   wrapped.weight loaded: {wrapped_weight.shape}")

embedding_layer = pipeline.text_encoder.text_model.embeddings.token_embedding
embedding_wrapper = EmbeddingLayerWithFixes(embedding_layer)
pipeline.text_encoder.text_model.embeddings.token_embedding = embedding_wrapper

trainable_keys = [k for k in te_state_dict if "trainable_embeddings" in k]
for key in trainable_keys:
    token_name = key.split(".")[-1]
    embedding_wrapper.trainable_embeddings[token_name] = torch.nn.Parameter(
        te_state_dict[key].to(dtype).to(device)
    )
    print(f"   trainable_embedding loaded: {token_name}")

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

# 加载其余层
te_model_sd = pipeline.text_encoder.state_dict()
loaded_count = 0
for key, value in te_state_dict.items():
    if "wrapped.weight" in key or "trainable_embeddings" in key:
        continue
    if key in te_model_sd:
        try:
            te_model_sd[key] = value.to(dtype).to(device)
            loaded_count += 1
        except Exception:
            pass
if loaded_count > 0:
    pipeline.text_encoder.load_state_dict(te_model_sd, strict=False)
print(f"   loaded {loaded_count} standard keys")

print("5. 优化设置...")
pipeline.enable_attention_slicing()
try:
    pipeline.enable_vae_slicing()
except AttributeError:
    pass
try:
    pipeline.enable_xformers_memory_efficient_attention()
except Exception:
    pass

print("6. 创建测试图像和 mask...")
# 创建一个简单的测试图像（512x512 红色）和 mask
test_img = np.zeros((512, 512, 3), dtype=np.uint8)
test_img[:, :256] = [255, 0, 0]  # 左半红色
test_img[:, 256:] = [0, 255, 0]  # 右半绿色

test_mask = np.zeros((512, 512), dtype=np.uint8)
test_mask[200:300, 200:300] = 255  # 中心方块

pil_image = PILImage.fromarray(test_img)
pil_mask = PILImage.fromarray(test_mask).convert("RGB")

print("7. 开始推理 (remove 模式, 5步快速测试)...")
with torch.no_grad():
    try:
        result = pipeline(
            promptA="empty scene blur P_ctxt",
            promptB="empty scene blur P_ctxt",
            tradoff=1.0,
            tradoff_nag=1.0,
            negative_promptA="P_obj",
            negative_promptB="P_obj",
            image=pil_image,
            mask=pil_mask,
            width=512,
            height=512,
            guidance_scale=7.5,
            num_inference_steps=5,
            strength=1.0,
        )
        print("8. 推理成功！")
        print(f"   result images: {len(result.images)}")
        print(f"   result image size: {result.images[0].size}")
    except Exception as e:
        import traceback
        print(f"8. 推理失败: {e}")
        traceback.print_exc()

print("\n测试完成")
