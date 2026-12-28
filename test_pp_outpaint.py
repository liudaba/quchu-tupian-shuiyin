"""测试 PowerPaint V1 outpaint 模式"""
import sys
import os
import numpy as np
import cv2
import torch
from PIL import Image as PILImage, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'powerpaint_src'))

def _get_app_dir():
    return os.path.dirname(os.path.abspath(__file__))

model_dir = os.path.join(_get_app_dir(), "models", "powerpaint_v1")
pp_src = os.path.join(_get_app_dir(), "powerpaint_src")
if pp_src not in sys.path:
    sys.path.insert(0, pp_src)

from powerpaint.pipelines.pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
from powerpaint_utils import TokenizerWrapper, EmbeddingLayerWithFixes
import safetensors.torch

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("1. 加载 pipeline...")
pipeline = PowerPaintPipeline.from_pretrained(
    model_dir, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
)
pipeline = pipeline.to(device)

print("2. 注册 tokens...")
placeholder_tokens = ["P_obj", "P_ctxt", "P_shape"]
num_vectors_per_token = 10
tokenizer_wrapper = TokenizerWrapper(from_pretrained=os.path.join(model_dir, "tokenizer"))
for token in placeholder_tokens:
    tokenizer_wrapper.add_placeholder_token(token, num_vec_per_token=num_vectors_per_token)
pipeline.tokenizer = tokenizer_wrapper

print("3. 加载 text_encoder weights...")
te_path = os.path.join(model_dir, "text_encoder", "model.safetensors")
te_state_dict = safetensors.torch.load_file(te_path)
pipeline.text_encoder.resize_token_embeddings(len(tokenizer_wrapper.wrapped))

wrapped_weight_key = "text_model.embeddings.token_embedding.wrapped.weight"
if wrapped_weight_key in te_state_dict:
    wrapped_weight = te_state_dict[wrapped_weight_key].to(dtype).to(device)
    current_weight = pipeline.text_encoder.text_model.embeddings.token_embedding.weight.data
    min_rows = min(wrapped_weight.shape[0], current_weight.shape[0])
    current_weight[:min_rows] = wrapped_weight[:min_rows]

embedding_layer = pipeline.text_encoder.text_model.embeddings.token_embedding
embedding_wrapper = EmbeddingLayerWithFixes(embedding_layer)
pipeline.text_encoder.text_model.embeddings.token_embedding = embedding_wrapper

trainable_keys = [k for k in te_state_dict if "trainable_embeddings" in k]
for key in trainable_keys:
    token_name = key.split(".")[-1]
    embedding_wrapper.trainable_embeddings[token_name] = torch.nn.Parameter(
        te_state_dict[key].to(dtype).to(device)
    )

for token_name in placeholder_tokens:
    if token_name in embedding_wrapper.trainable_embeddings:
        info = tokenizer_wrapper.get_token_info(token_name)
        full_emb = embedding_wrapper.trainable_embeddings[token_name].data
        emb_info = {"name": token_name, "start": info["start"], "end": info["end"], "embedding": full_emb}
        embedding_wrapper.add_embeddings(emb_info)

te_model_sd = pipeline.text_encoder.state_dict()
for key, value in te_state_dict.items():
    if "wrapped.weight" in key or "trainable_embeddings" in key:
        continue
    if key in te_model_sd:
        try:
            te_model_sd[key] = value.to(dtype).to(device)
        except Exception:
            pass
pipeline.text_encoder.load_state_dict(te_model_sd, strict=False)

pipeline.enable_attention_slicing()
try:
    pipeline.enable_vae_slicing()
except AttributeError:
    pass

print("4. 创建测试图像...")
# 创建一个 256x256 的测试图像
test_img = np.zeros((256, 256, 3), dtype=np.uint8)
for i in range(256):
    test_img[i, :] = [i, 128, 255 - i]  # 渐变色

pil_image = PILImage.fromarray(test_img)

print("5. 模拟官方 outpaint 逻辑...")
# 官方：先 resize（短边=512）
w, h = pil_image.size  # PIL size: (width, height)
print(f"  原始尺寸: w={w}, h={h}")

if w < h:
    pil_image = pil_image.resize((512, int(h / w * 512)), PILImage.BILINEAR)
else:
    pil_image = pil_image.resize((int(w / h * 512), 512), PILImage.BILINEAR)

o_W, o_H = pil_image.size  # PIL size: (width, height)
print(f"  resize后: o_W={o_W}, o_H={o_H}")

# 扩展参数
v_expansion = 1.5
h_expansion = 1.5

c_W = int(h_expansion * o_W)
c_H = int(v_expansion * o_H)
print(f"  扩展画布: c_W={c_W}, c_H={c_H}")

# 扩展画布：灰色填充 + 原图居中
expand_img = np.ones((c_H, c_W, 3), dtype=np.uint8) * 127
original_img = np.array(pil_image)
y_off = int((c_H - o_H) / 2.0)
x_off = int((c_W - o_W) / 2.0)
expand_img[y_off:y_off + o_H, x_off:x_off + o_W, :] = original_img

# 扩展 mask
blurry_gap = 10
expand_mask = np.ones((c_H, c_W, 3), dtype=np.uint8) * 255
if v_expansion == 1.0 and h_expansion != 1.0:
    expand_mask[y_off:y_off + o_H, x_off + blurry_gap:x_off + o_W - blurry_gap, :] = 0
elif v_expansion != 1.0 and h_expansion != 1.0:
    expand_mask[y_off + blurry_gap:y_off + o_H - blurry_gap, x_off + blurry_gap:x_off + o_W - blurry_gap, :] = 0
elif v_expansion != 1.0 and h_expansion == 1.0:
    expand_mask[y_off + blurry_gap:y_off + o_H - blurry_gap, x_off:x_off + o_W, :] = 0

pil_image = PILImage.fromarray(expand_img)
pil_mask = PILImage.fromarray(expand_mask)

# 8对齐
img_np_for_size = np.array(pil_image.convert("RGB"))
H_8 = int(img_np_for_size.shape[1] - img_np_for_size.shape[1] % 8)
W_8 = int(img_np_for_size.shape[0] - img_np_for_size.shape[0] % 8)
print(f"  8对齐: H_8={H_8}, W_8={W_8}")

pil_image_8 = pil_image.convert("RGB").resize((H_8, W_8), PILImage.BILINEAR)
pil_mask_8 = pil_mask.convert("RGB").resize((H_8, W_8), PILImage.NEAREST)

print("6. 开始推理 (outpaint 模式, 10步快速测试)...")
# outpaint 使用 P_ctxt token
promptA = "empty scene blur P_ctxt"
promptB = "empty scene blur P_ctxt"
negative_promptA = "P_obj"
negative_promptB = "P_obj"

with torch.no_grad():
    try:
        result = pipeline(
            promptA=promptA,
            promptB=promptB,
            tradoff=1.0,
            tradoff_nag=1.0,
            negative_promptA=negative_promptA,
            negative_promptB=negative_promptB,
            image=pil_image_8,
            mask=pil_mask_8,
            width=H_8,
            height=W_8,
            guidance_scale=7.5,
            num_inference_steps=10,
        )
        print("7. 推理成功！")
        print(f"   result image size: {result.images[0].size}")

        # 官方混合
        m_img = np.asarray(pil_mask_8.filter(ImageFilter.GaussianBlur(radius=3))).astype(np.float32) / 255.0
        img_np = np.asarray(pil_image_8).astype(np.float32) / 255.0
        ours_np = np.asarray(result.images[0]).astype(np.float32) / 255.0
        blended = ours_np * m_img + (1 - m_img) * img_np
        output_rgb = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

        # 保存结果
        output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite("test_outpaint_result.png", output_bgr)
        print("   结果已保存到 test_outpaint_result.png")

    except Exception as e:
        import traceback
        print(f"7. 推理失败: {e}")
        traceback.print_exc()

print("\n测试完成")
