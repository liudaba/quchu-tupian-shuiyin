"""
PowerPaint V1 核心工具类（从官方仓库提取，去除 mmengine 依赖）

包含：
- TokenizerWrapper: 扩展 CLIPTokenizer，支持多向量占位符 token
- EmbeddingLayerWithFixes: 替换 text_encoder embedding 层，支持外部 embeddings
- add_tokens: 注册 PowerPaint task-specific tokens (P_obj, P_ctxt, P_shape)

原始来源: https://github.com/open-mmlab/PowerPaint
"""

import copy
import os
import random
from typing import Any, List, Optional, Union

import torch
import torch.nn as nn
import transformers


def _print_log(msg, logger="current", level="INFO"):
    """替代 mmengine.print_log 的简单实现"""
    print(f"[{level}] {msg}")


class TokenizerWrapper:
    """Tokenizer wrapper for CLIPTokenizer.
    支持多向量占位符 token（如 P_obj, P_ctxt, P_shape 各 10 个向量）。
    """

    def __init__(
        self,
        from_pretrained: Optional[Union[str, os.PathLike]] = None,
        from_config: Optional[Union[str, os.PathLike]] = None,
        *args,
        **kwargs,
    ):
        module_cls = transformers.CLIPTokenizer

        if from_config:
            from_pretrained = from_config

        if from_pretrained:
            self.wrapped = module_cls.from_pretrained(from_pretrained, *args, **kwargs)
        else:
            self.wrapped = module_cls(*args, **kwargs)

        self._from_pretrained = from_pretrained
        self.token_map = {}

    def __getattr__(self, name: str) -> Any:
        if name == "wrapped":
            return super().__getattr__("wrapped")
        try:
            return getattr(self.wrapped, name)
        except AttributeError:
            try:
                return super().__getattr__(name)
            except AttributeError:
                raise AttributeError(
                    f"'{name}' cannot be found in both "
                    f"'{self.__class__.__name__}' and "
                    f"'{self.__class__.__name__}.tokenizer'."
                )

    def try_adding_tokens(self, tokens: Union[str, List[str]], *args, **kwargs):
        num_added_tokens = self.wrapped.add_tokens(tokens, *args, **kwargs)
        assert num_added_tokens != 0, (
            f"The tokenizer already contains the token {tokens}. Please pass "
            "a different `placeholder_token` that is not already in the tokenizer."
        )

    def get_token_info(self, token: str) -> dict:
        token_ids = self.__call__(token).input_ids
        start, end = token_ids[1], token_ids[-2] + 1
        return {"name": token, "start": start, "end": end}

    def add_placeholder_token(self, placeholder_token: str, *args, num_vec_per_token: int = 1, **kwargs):
        output = []
        if num_vec_per_token == 1:
            self.try_adding_tokens(placeholder_token, *args, **kwargs)
            output.append(placeholder_token)
        else:
            for i in range(num_vec_per_token):
                ith_token = placeholder_token + f"_{i}"
                self.try_adding_tokens(ith_token, *args, **kwargs)
                output.append(ith_token)

        for token in self.token_map:
            if token in placeholder_token:
                raise ValueError(
                    f"The tokenizer already has placeholder token {token} "
                    f"that can get confused with {placeholder_token} "
                    "keep placeholder tokens independent"
                )
        self.token_map[placeholder_token] = output

    def replace_placeholder_tokens_in_text(
        self, text: Union[str, List[str]], vector_shuffle: bool = False, prop_tokens_to_load: float = 1.0
    ) -> Union[str, List[str]]:
        if isinstance(text, list):
            output = []
            for i in range(len(text)):
                output.append(self.replace_placeholder_tokens_in_text(text[i], vector_shuffle=vector_shuffle))
            return output

        for placeholder_token in self.token_map:
            if placeholder_token in text:
                tokens = self.token_map[placeholder_token]
                tokens = tokens[: 1 + int(len(tokens) * prop_tokens_to_load)]
                if vector_shuffle:
                    tokens = copy.copy(tokens)
                    random.shuffle(tokens)
                text = text.replace(placeholder_token, " ".join(tokens))
        return text

    def replace_text_with_placeholder_tokens(self, text: Union[str, List[str]]) -> Union[str, List[str]]:
        if isinstance(text, list):
            output = []
            for i in range(len(text)):
                output.append(self.replace_text_with_placeholder_tokens(text[i]))
            return output

        for placeholder_token, tokens in self.token_map.items():
            merged_tokens = " ".join(tokens)
            if merged_tokens in text:
                text = text.replace(merged_tokens, placeholder_token)
        return text

    def __call__(
        self,
        text: Union[str, List[str]],
        *args,
        vector_shuffle: bool = False,
        prop_tokens_to_load: float = 1.0,
        **kwargs,
    ):
        replaced_text = self.replace_placeholder_tokens_in_text(
            text, vector_shuffle=vector_shuffle, prop_tokens_to_load=prop_tokens_to_load
        )
        return self.wrapped.__call__(replaced_text, *args, **kwargs)

    def encode(self, text: Union[str, List[str]], *args, **kwargs):
        replaced_text = self.replace_placeholder_tokens_in_text(text)
        return self.wrapped(replaced_text, *args, **kwargs)

    def decode(self, token_ids, return_raw: bool = False, *args, **kwargs) -> Union[str, List[str]]:
        text = self.wrapped.decode(token_ids, *args, **kwargs)
        if return_raw:
            return text
        replaced_text = self.replace_text_with_placeholder_tokens(text)
        return replaced_text


class EmbeddingLayerWithFixes(nn.Module):
    """支持外部 embeddings 的 embedding 层。
    用于加载 PowerPaint 训练好的 P_obj/P_ctxt/P_shape embeddings。
    """

    def __init__(self, wrapped: nn.Embedding, external_embeddings: Optional[Union[dict, List[dict]]] = None):
        super().__init__()
        self.wrapped = wrapped
        self.num_embeddings = wrapped.weight.shape[0]
        self.external_embeddings = []
        if external_embeddings:
            self.add_embeddings(external_embeddings)
        self.trainable_embeddings = nn.ParameterDict()

    @property
    def weight(self):
        return self.wrapped.weight

    def check_duplicate_names(self, embeddings: List[dict]):
        names = [emb["name"] for emb in embeddings]
        assert len(names) == len(set(names)), (
            "Found duplicated names in 'external_embeddings'. Name list: " f"'{names}'"
        )

    def check_ids_overlap(self, embeddings):
        ids_range = [[emb["start"], emb["end"], emb["name"]] for emb in embeddings]
        ids_range.sort()
        for idx in range(len(ids_range) - 1):
            name1, name2 = ids_range[idx][-1], ids_range[idx + 1][-1]
            assert ids_range[idx][1] <= ids_range[idx + 1][0], (
                f"Found ids overlapping between embeddings '{name1}' " f"and '{name2}'."
            )

    def add_embeddings(self, embeddings: Optional[Union[dict, List[dict]]]):
        if isinstance(embeddings, dict):
            embeddings = [embeddings]

        self.external_embeddings += embeddings
        self.check_duplicate_names(self.external_embeddings)
        self.check_ids_overlap(self.external_embeddings)

        added_trainable_emb_info = []
        for embedding in embeddings:
            trainable = embedding.get("trainable", False)
            if trainable:
                name = embedding["name"]
                embedding["embedding"] = torch.nn.Parameter(embedding["embedding"])
                self.trainable_embeddings[name] = embedding["embedding"]
                added_trainable_emb_info.append(name)

        added_emb_info = [emb["name"] for emb in embeddings]
        added_emb_info = ", ".join(added_emb_info)
        _print_log(f"Successfully add external embeddings: {added_emb_info}.")

        if added_trainable_emb_info:
            added_trainable_emb_info = ", ".join(added_trainable_emb_info)
            _print_log("Successfully add trainable external embeddings: " f"{added_trainable_emb_info}")

    def replace_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids_fwd = input_ids.clone()
        input_ids_fwd[input_ids_fwd >= self.num_embeddings] = 0
        return input_ids_fwd

    def replace_embeddings(
        self, input_ids: torch.Tensor, embedding: torch.Tensor, external_embedding: dict
    ) -> torch.Tensor:
        new_embedding = []
        name = external_embedding["name"]
        start = external_embedding["start"]
        end = external_embedding["end"]
        target_ids_to_replace = list(range(start, end))
        ext_emb = external_embedding["embedding"]

        if not (input_ids == start).any():
            return embedding

        s_idx, e_idx = 0, 0
        while e_idx < len(input_ids):
            if input_ids[e_idx] == start:
                if e_idx != 0:
                    new_embedding.append(embedding[s_idx:e_idx])

                actually_ids_to_replace = [int(i) for i in input_ids[e_idx : e_idx + end - start]]
                assert actually_ids_to_replace == target_ids_to_replace, (
                    f"Invalid 'input_ids' in position: {s_idx} to {e_idx}. "
                    f"Expect '{target_ids_to_replace}' for embedding "
                    f"'{name}' but found '{actually_ids_to_replace}'."
                )

                new_embedding.append(ext_emb)
                s_idx = e_idx + end - start
                e_idx = s_idx + 1
            else:
                e_idx += 1

        if e_idx == len(input_ids):
            new_embedding.append(embedding[s_idx:e_idx])

        return torch.cat(new_embedding, dim=0)

    def forward(self, input_ids: torch.Tensor, external_embeddings: Optional[List[dict]] = None):
        assert input_ids.ndim in [1, 2]
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        if external_embeddings is None and not self.external_embeddings:
            return self.wrapped(input_ids)

        input_ids_fwd = self.replace_input_ids(input_ids)
        inputs_embeds = self.wrapped(input_ids_fwd)

        vecs = []

        if external_embeddings is None:
            external_embeddings = []
        elif isinstance(external_embeddings, dict):
            external_embeddings = [external_embeddings]

        # 从 trainable_embeddings 重建 embedding 引用，确保设备一致
        # 原因：enable_model_cpu_offload() / enable_sequential_cpu_offload() 调用
        # .to(device) 时，nn.ParameterDict 中的参数会被移动到新设备，
        # 但 self.external_embeddings 列表中的普通 tensor 引用仍指向旧设备，
        # 导致设备不一致错误。
        # 策略：
        #   - trainable embedding: 从 trainable_embeddings 获取最新 .data
        #   - 非 trainable embedding: 移动到与 inputs_embeds 相同的设备
        target_device = inputs_embeds.device
        refreshed_embeddings = []
        for emb in self.external_embeddings:
            name = emb["name"]
            if name in self.trainable_embeddings:
                refreshed_embeddings.append({
                    "name": name,
                    "start": emb["start"],
                    "end": emb["end"],
                    "embedding": self.trainable_embeddings[name].data.to(target_device),
                })
            else:
                # 非 trainable embedding：手动同步设备
                refreshed_embeddings.append({
                    "name": name,
                    "start": emb["start"],
                    "end": emb["end"],
                    "embedding": emb["embedding"].to(target_device),
                })

        embeddings = refreshed_embeddings + external_embeddings

        for input_id, embedding in zip(input_ids, inputs_embeds):
            new_embedding = embedding
            for external_embedding in embeddings:
                new_embedding = self.replace_embeddings(input_id, new_embedding, external_embedding)
            vecs.append(new_embedding)

        return torch.stack(vecs)


def add_tokens(
    tokenizer, text_encoder, placeholder_tokens: list, initialize_tokens: list = None, num_vectors_per_token: int = 1
):
    """注册 PowerPaint task-specific tokens 并加载对应 embeddings"""
    if initialize_tokens is not None:
        assert len(initialize_tokens) == len(
            placeholder_tokens
        ), "placeholder_token should be the same length as initialize_token"

    for ii in range(len(placeholder_tokens)):
        tokenizer.add_placeholder_token(placeholder_tokens[ii], num_vec_per_token=num_vectors_per_token)

    embedding_layer = text_encoder.text_model.embeddings.token_embedding
    text_encoder.text_model.embeddings.token_embedding = EmbeddingLayerWithFixes(embedding_layer)
    embedding_layer = text_encoder.text_model.embeddings.token_embedding

    assert embedding_layer is not None, (
        "Do not support get embedding layer for current text encoder. "
        "Please check your configuration."
    )

    initialize_embedding = []
    if initialize_tokens is not None:
        for ii in range(len(placeholder_tokens)):
            init_id = tokenizer(initialize_tokens[ii]).input_ids[1]
            temp_embedding = embedding_layer.wrapped.weight[init_id]
            initialize_embedding.append(temp_embedding[None, :].repeat(num_vectors_per_token, 1))
    else:
        for ii in range(len(placeholder_tokens)):
            temp_embedding = embedding_layer.wrapped.weight[tokenizer.wrapped.eos_token_id]
            initialize_embedding.append(temp_embedding[None, :].repeat(num_vectors_per_token, 1))

    for ii in range(len(placeholder_tokens)):
        token_info = tokenizer.get_token_info(placeholder_tokens[ii])
        embedding = {
            "name": placeholder_tokens[ii],
            "start": token_info["start"],
            "end": token_info["end"],
            "embedding": initialize_embedding[ii],
        }
        embedding_layer.add_embeddings(embedding)

    text_encoder.resize_token_embeddings(len(tokenizer.wrapped))
