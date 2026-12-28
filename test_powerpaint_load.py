"""测试 PowerPaint V1 模型加载，定位失败原因"""
import sys
import os
import traceback

# 模拟打包后的环境
app_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(app_dir, "powerpaint_src"))

log_path = os.path.join(os.path.expanduser("~"), "PP_test_log.txt")

with open(log_path, "w", encoding="utf-8") as log:
    try:
        log.write("Step 1: 检查模型目录\n")
        model_dir = os.path.join(app_dir, "models", "powerpaint_v1")
        log.write(f"  model_dir = {model_dir}\n")
        log.write(f"  exists = {os.path.isdir(model_dir)}\n")
        if os.path.isdir(model_dir):
            for f in os.listdir(model_dir):
                log.write(f"    {f}\n")

        log.write("\nStep 2: 导入 PowerPaintPipeline\n")
        from powerpaint.pipelines.pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
        log.write("  OK\n")

        log.write("\nStep 3: 导入 TokenizerWrapper, EmbeddingLayerWithFixes\n")
        from powerpaint_utils import TokenizerWrapper, EmbeddingLayerWithFixes
        log.write("  OK\n")

        log.write("\nStep 4: from_pretrained 加载 pipeline\n")
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        log.write(f"  device={device}, dtype={dtype}\n")

        pipeline = PowerPaintPipeline.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        log.write("  from_pretrained OK\n")

        log.write("\nStep 5: 移到设备\n")
        pipeline = pipeline.to(device)
        log.write("  to(device) OK\n")

        log.write("\nStep 6: 注册 TokenizerWrapper\n")
        placeholder_tokens = ["P_obj", "P_ctxt", "P_shape"]
        num_vectors_per_token = 10
        tokenizer_wrapper = TokenizerWrapper(from_pretrained=os.path.join(model_dir, "tokenizer"))
        for token in placeholder_tokens:
            tokenizer_wrapper.add_placeholder_token(token, num_vec_per_token=num_vectors_per_token)
        pipeline.tokenizer = tokenizer_wrapper
        log.write("  TokenizerWrapper OK\n")

        log.write("\nStep 7: 加载 text_encoder safetensors\n")
        import safetensors.torch
        te_path = os.path.join(model_dir, "text_encoder", "model.safetensors")
        if not os.path.isfile(te_path):
            te_path = os.path.join(model_dir, "text_encoder", "text_encoder.safetensors")
        log.write(f"  te_path = {te_path}\n")
        log.write(f"  exists = {os.path.isfile(te_path)}\n")

        if os.path.isfile(te_path):
            te_state_dict = safetensors.torch.load_file(te_path)
            log.write(f"  keys = {list(te_state_dict.keys())[:10]}...\n")

            pipeline.text_encoder.resize_token_embeddings(len(tokenizer_wrapper.wrapped))
            log.write("  resize_token_embeddings OK\n")

            wrapped_weight_key = "text_model.embeddings.token_embedding.wrapped.weight"
            if wrapped_weight_key in te_state_dict:
                wrapped_weight = te_state_dict[wrapped_weight_key].to(dtype).to(device)
                current_weight = pipeline.text_encoder.text_model.embeddings.token_embedding.weight.data
                min_rows = min(wrapped_weight.shape[0], current_weight.shape[0])
                current_weight[:min_rows] = wrapped_weight[:min_rows]
                log.write("  wrapped.weight loaded OK\n")
            else:
                log.write(f"  WARNING: wrapped.weight not found in state_dict\n")

            embedding_layer = pipeline.text_encoder.text_model.embeddings.token_embedding
            embedding_wrapper = EmbeddingLayerWithFixes(embedding_layer)
            pipeline.text_encoder.text_model.embeddings.token_embedding = embedding_wrapper
            log.write("  EmbeddingLayerWithFixes created OK\n")

            trainable_keys = [k for k in te_state_dict if "trainable_embeddings" in k]
            log.write(f"  trainable_keys = {trainable_keys}\n")
            for key in trainable_keys:
                token_name = key.split(".")[-1]
                embedding_wrapper.trainable_embeddings[token_name] = torch.nn.Parameter(
                    te_state_dict[key].to(dtype).to(device)
                )
            log.write("  trainable_embeddings loaded OK\n")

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
            log.write("  external_embeddings registered OK\n")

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
            log.write(f"  text_encoder state_dict loaded ({loaded_count} keys) OK\n")

        log.write("\nStep 8: enable_model_cpu_offload\n")
        if device == "cuda":
            try:
                pipeline.enable_model_cpu_offload()
                log.write("  enable_model_cpu_offload OK\n")
            except Exception as e2:
                log.write(f"  enable_model_cpu_offload FAILED: {e2}\n")
        else:
            log.write("  skipped (CPU mode)\n")

        log.write("\n=== ALL STEPS PASSED ===\n")

    except Exception as e:
        log.write(f"\n!!! EXCEPTION: {e}\n")
        traceback.print_exc(file=log)

print(f"日志已写入: {log_path}")
