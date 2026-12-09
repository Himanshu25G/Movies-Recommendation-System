import json
import math
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer


def _layer_norm(x, weight, bias, eps):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _erf_approx(x):
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        (
            (
                ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                - 0.284496736
            )
            * t
            + 0.254829592
        )
        * t
        * np.exp(-ax * ax)
    )
    return sign * (1.0 - poly)


def _gelu(x):
    return 0.5 * x * (1.0 + _erf_approx(x / math.sqrt(2.0)))


class MiniLMEmbeddingModel:
    """Runs sentence-transformers/all-MiniLM-L6-v2 inference in NumPy."""

    def __init__(self, model_id="sentence-transformers/all-MiniLM-L6-v2"):
        model_dir = self._resolve_model_dir(model_id)
        with (model_dir / "config.json").open("r", encoding="utf-8") as fh:
            config = json.load(fh)

        self.num_layers = config["num_hidden_layers"]
        self.num_heads = config["num_attention_heads"]
        self.hidden_size = config["hidden_size"]
        self.head_dim = self.hidden_size // self.num_heads
        self.layer_norm_eps = config.get("layer_norm_eps", 1e-12)
        self.max_length = min(config.get("max_position_embeddings", 512), 256)

        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=self.max_length)
        self._weights = load_file(str(model_dir / "model.safetensors"))

    @staticmethod
    def _resolve_model_dir(model_id):
        try:
            return Path(snapshot_download(model_id, local_files_only=True))
        except Exception:
            return Path(snapshot_download(model_id, local_files_only=False))

    def _linear(self, x, prefix):
        w = self._weights[f"{prefix}.weight"]
        b = self._weights[f"{prefix}.bias"]
        return x @ w.T + b

    def _encoder_layer(self, x, layer_idx, attention_bias):
        prefix = f"encoder.layer.{layer_idx}"
        seq_len = x.shape[0]

        q = self._linear(x, f"{prefix}.attention.self.query")
        k = self._linear(x, f"{prefix}.attention.self.key")
        v = self._linear(x, f"{prefix}.attention.self.value")

        q = q.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(self.head_dim)
        if attention_bias is not None:
            scores = scores + attention_bias

        probs = _softmax(scores, axis=-1)
        context = (probs @ v).transpose(1, 0, 2).reshape(seq_len, self.hidden_size)

        attn_out = self._linear(context, f"{prefix}.attention.output.dense")
        x = _layer_norm(
            x + attn_out,
            self._weights[f"{prefix}.attention.output.LayerNorm.weight"],
            self._weights[f"{prefix}.attention.output.LayerNorm.bias"],
            self.layer_norm_eps,
        )

        inter = _gelu(self._linear(x, f"{prefix}.intermediate.dense"))
        ff_out = self._linear(inter, f"{prefix}.output.dense")
        return _layer_norm(
            x + ff_out,
            self._weights[f"{prefix}.output.LayerNorm.weight"],
            self._weights[f"{prefix}.output.LayerNorm.bias"],
            self.layer_norm_eps,
        )

    def embed(self, text):
        encoding = self._tokenizer.encode(text or "")
        input_ids = np.array(encoding.ids, dtype=np.int64)
        attention_mask = np.array(encoding.attention_mask, dtype=np.float32)

        position_ids = np.arange(len(input_ids), dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)

        x = (
            self._weights["embeddings.word_embeddings.weight"][input_ids]
            + self._weights["embeddings.position_embeddings.weight"][position_ids]
            + self._weights["embeddings.token_type_embeddings.weight"][token_type_ids]
        )
        x = _layer_norm(
            x,
            self._weights["embeddings.LayerNorm.weight"],
            self._weights["embeddings.LayerNorm.bias"],
            self.layer_norm_eps,
        )

        attention_bias = np.where(attention_mask > 0, 0.0, -1e9).astype(np.float32)
        attention_bias = attention_bias[None, None, :]

        for layer_idx in range(self.num_layers):
            x = self._encoder_layer(x, layer_idx, attention_bias)

        mask = attention_mask[:, None]
        denom = np.clip(np.sum(mask, axis=0), a_min=1e-9, a_max=None)
        pooled = np.sum(x * mask, axis=0) / denom

        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm

        return pooled.astype(float).tolist()
