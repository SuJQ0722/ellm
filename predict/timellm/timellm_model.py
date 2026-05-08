"""
Time-LLM Forecaster — Consolidated Model + Inference

Ported from Time-LLM (https://github.com/KimMeen/Time-LLM).
All layer definitions (PatchEmbedding, Normalize, ReprogrammingLayer, FlattenHead)
are inlined so that no external `layers/` package is needed.

Checkpoint dir: predict/timellm/checkpoints/
LLM weights:   Time-LLM/llama-7b/  (or configurable via TIMELLM_LLM_PATH env)
"""

import json
import math
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from sklearn.preprocessing import StandardScaler
import transformers
transformers.logging.set_verbosity_error()
from transformers import (
    LlamaConfig, LlamaModel, LlamaTokenizer,
    GPT2Config, GPT2Model, GPT2Tokenizer,
    BertConfig, BertModel, BertTokenizer,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_LLM_PATH = Path(__file__).resolve().parent / "checkpoints" / "llama-7b"
DEFAULT_CSV = ROOT_DIR / "data" / "vpp_24h15min_data.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "output"

TARGET_COLUMN_CANDIDATES = {
    "Load": ["Load_MW", "Load_kW"],
    "PV": ["PV_MW", "PV_kW"],
    "Price": ["Price_CNY_kWh", "Price_CNY/kWh"],
}


# ---------------------------------------------------------------------------
# Inline layer definitions (from Time-LLM layers/)
# ---------------------------------------------------------------------------

class Normalize(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False,
                 subtract_last=False, non_norm=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x

class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, out_channels=d_model,
            kernel_size=3, padding=padding, padding_mode="circular", bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)

class ReplicationPad1d(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = padding

    def forward(self, input: Tensor) -> Tensor:
        replicate = input[:, :, -1].unsqueeze(-1).repeat(1, 1, self.padding[-1])
        return torch.cat([input, replicate], dim=-1)

class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = ReplicationPad1d((0, stride))
        self.value_embedding = TokenEmbedding(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x)
        return self.dropout(x), n_vars

class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None,
                 attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads
        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)
        out = self._reprogramming(target_embedding, source_embedding, value_embedding)
        out = out.reshape(B, L, -1)
        return self.out_projection(out)

    def _reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape
        scale = 1.0 / math.sqrt(E)
        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,she->blhe", A, value_embedding)

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        return self.dropout(self.linear(self.flatten(x)))


# ---------------------------------------------------------------------------
# Model config dataclass
# ---------------------------------------------------------------------------

@dataclass
class TimeLLMConfig:
    task_name: str = "long_term_forecast"
    seq_len: int = 192
    pred_len: int = 48
    label_len: int = 48
    d_model: int = 32
    d_ff: int = 128
    n_heads: int = 8
    enc_in: int = 3
    dropout: float = 0.1
    patch_len: int = 16
    stride: int = 8
    llm_model: str = "LLAMA"
    llm_dim: int = 4096
    llm_layers: int = 6
    llm_path: str = ""
    prompt_domain: int = 0
    content: str = (
        "This dataset describes a Virtual Power Plant (VPP) operating on a distribution network. "
        "It contains photovoltaic generation, aggregated load demand, and real-time electricity price "
        "sampled at 15-minute intervals over 30 days."
    )

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "TimeLLMConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


# ---------------------------------------------------------------------------
# Time-LLM Model
# ---------------------------------------------------------------------------

class TimeLLMModel(nn.Module):
    def __init__(self, cfg: TimeLLMConfig):
        super().__init__()
        self.cfg = cfg
        self.pred_len = cfg.pred_len
        self.seq_len = cfg.seq_len
        self.d_ff = cfg.d_ff
        self.top_k = 5
        self.d_llm = cfg.llm_dim

        llm_path = cfg.llm_path or str(DEFAULT_LLM_PATH)

        if cfg.llm_model == "LLAMA":
            llama_config = LlamaConfig.from_pretrained(llm_path)
            llama_config.num_hidden_layers = cfg.llm_layers
            llama_config.output_attentions = True
            llama_config.output_hidden_states = True
            self.llm_model = LlamaModel.from_pretrained(
                llm_path, trust_remote_code=True,
                local_files_only=True, config=llama_config,
            )
            self.tokenizer = LlamaTokenizer.from_pretrained(
                llm_path, trust_remote_code=True, local_files_only=True,
            )
        elif cfg.llm_model == "GPT2":
            gpt2_config = GPT2Config.from_pretrained("openai-community/gpt2")
            gpt2_config.num_hidden_layers = cfg.llm_layers
            gpt2_config.output_attentions = True
            gpt2_config.output_hidden_states = True
            self.llm_model = GPT2Model.from_pretrained(
                "openai-community/gpt2", trust_remote_code=True,
                local_files_only=True, config=gpt2_config,
            )
            self.tokenizer = GPT2Tokenizer.from_pretrained(
                "openai-community/gpt2", trust_remote_code=True,
                local_files_only=True,
            )
        elif cfg.llm_model == "BERT":
            bert_config = BertConfig.from_pretrained("google-bert/bert-base-uncased")
            bert_config.num_hidden_layers = cfg.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                "google-bert/bert-base-uncased", trust_remote_code=True,
                local_files_only=True, config=bert_config,
            )
            self.tokenizer = BertTokenizer.from_pretrained(
                "google-bert/bert-base-uncased", trust_remote_code=True,
                local_files_only=True,
            )
        else:
            raise ValueError(f"Unsupported LLM backbone: {cfg.llm_model}")

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            self.tokenizer.pad_token = "[PAD]"

        for param in self.llm_model.parameters():
            param.requires_grad = False

        self.description = cfg.content if cfg.prompt_domain else cfg.content

        self.dropout = nn.Dropout(cfg.dropout)
        self.patch_embedding = PatchEmbedding(cfg.d_model, cfg.patch_len, cfg.stride, cfg.dropout)
        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)
        self.reprogramming_layer = ReprogrammingLayer(
            cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.llm_dim,
        )
        self.patch_nums = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
        self.head_nf = cfg.d_ff * self.patch_nums
        self.output_projection = FlattenHead(
            cfg.enc_in, self.head_nf, cfg.pred_len, head_dropout=cfg.dropout,
        )
        self.normalize_layers = Normalize(cfg.enc_in, affine=False)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self._forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]

    def _forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = self.normalize_layers(x_enc, "norm")
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self._calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt = []
        for b in range(x_enc.shape[0]):
            prompt.append(
                f"<|start_prompt|>Dataset description: {self.description}"
                f"Task description: forecast the next {self.pred_len} steps "
                f"given the previous {self.seq_len} steps information; "
                f"Input statistics: "
                f"min value {min_values[b].tolist()[0]}, "
                f"max value {max_values[b].tolist()[0]}, "
                f"median value {medians[b].tolist()[0]}, "
                f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                f"top 5 lags are : {lags[b].tolist()}<|<end_prompt>|>"
            )

        x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()
        prompt = self.tokenizer(
            prompt, return_tensors="pt", padding=True,
            truncation=True, max_length=2048,
        ).input_ids
        prompt_embeddings = self.llm_model.get_input_embeddings()(
            prompt.to(x_enc.device)
        )
        source_embeddings = self.mapping_layer(
            self.word_embeddings.permute(1, 0)
        ).permute(1, 0)

        x_enc = x_enc.permute(0, 2, 1).contiguous()
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        dec_out = self.llm_model(inputs_embeds=llama_enc_out).last_hidden_state
        dec_out = dec_out[:, :, :self.d_ff]
        dec_out = torch.reshape(dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        dec_out = self.normalize_layers(dec_out, "denorm")
        return dec_out

    def _calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = TimeLLMConfig()


def _resolve_target_column(df: pd.DataFrame, target_name: str) -> str:
    candidates = TARGET_COLUMN_CANDIDATES.get(target_name) or []
    for c in candidates:
        if c in df.columns:
            return c
    return ""


def create_time_features(timestamps_arr) -> np.ndarray:
    ts = pd.DatetimeIndex(timestamps_arr)
    features = np.zeros((len(ts), 4), dtype=np.float32)
    features[:, 0] = (ts.month - 1) / 11.0 - 0.5
    features[:, 1] = (ts.day - 1) / 30.0 - 0.5
    features[:, 2] = ts.weekday / 6.0 - 0.5
    features[:, 3] = ts.hour / 23.0 - 0.5
    return features


def _ensure_datetime(df: pd.DataFrame, base_date: str = "2026-01-01") -> pd.DataFrame:
    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
        return df
    if "Hour" in df.columns:
        base = pd.Timestamp(base_date)
        hours = pd.to_numeric(df["Hour"], errors="coerce").astype(float)
        df["Datetime"] = base + pd.to_timedelta(hours, unit="h")
        return df
    raise ValueError("CSV must include 'Datetime' or 'Hour' column.")


def _prepare_features(df: pd.DataFrame, enc_in: int = 7) -> np.ndarray:
    time_cols = {"Datetime", "Hour", "Period"}
    feature_cols = [c for c in df.columns if c not in time_cols]
    data = df[feature_cols].values.astype(np.float32)
    n = data.shape[1]
    if n < enc_in:
        reps = int(np.ceil(enc_in / n))
        data = np.tile(data, (1, reps))[:, :enc_in]
    elif n > enc_in:
        data = data[:, :enc_in]
    return data


# ---------------------------------------------------------------------------
# Training: VPP Dataset + train loop
# ---------------------------------------------------------------------------

class VPPDataset(torch.utils.data.Dataset):
    """Time-series dataset for VPP CSV (train/val/test splits)."""

    def __init__(self, csv_path: str, flag: str = "train",
                 seq_len: int = 512, label_len: int = 48, pred_len: int = 96,
                 features: str = "M", target: str = "Load_kW",
                 scale: bool = True, scaler=None, resample_freq: str = ""):
        assert flag in ("train", "val", "test")
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.features = features
        self.target = target
        self.scale = scale

        df_raw = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "Datetime" in df_raw.columns:
            df_raw = df_raw.rename(columns={"Datetime": "date"})

        # Resample to target frequency if specified
        if resample_freq and "date" in df_raw.columns:
            df_raw["date"] = pd.to_datetime(df_raw["date"])
            time_cols_r = {"date", "Hour", "Period"}
            num_cols_r = [c for c in df_raw.columns if c not in time_cols_r]
            df_raw = (
                df_raw.set_index("date")[num_cols_r]
                .resample(resample_freq)
                .mean()
                .dropna()
                .reset_index()
            )

        time_cols = {"date", "Hour", "Period"}
        feature_cols = [c for c in df_raw.columns if c not in time_cols]

        if features == "S":
            feature_cols = [target]
        elif features in ("M", "MS"):
            if target in feature_cols:
                feature_cols.remove(target)
                feature_cols.append(target)

        df_data = df_raw[feature_cols].astype(np.float32)
        self.enc_in = df_data.shape[1]

        n = len(df_raw)
        num_train = int(n * 0.7)
        num_test = int(n * 0.2)
        num_val = n - num_train - num_test
        borders = {
            "train": (0, num_train),
            "val": (num_train - seq_len, num_train + num_val),
            "test": (n - num_test - seq_len, n),
        }
        b1, b2 = borders[flag]

        if scale:
            if scaler is None:
                self.scaler = StandardScaler()
                train_data = df_data.values[:num_train]
                self.scaler.fit(train_data)
            else:
                self.scaler = scaler
            data = self.scaler.transform(df_data.values)
        else:
            self.scaler = None
            data = df_data.values

        # Time features
        if "date" in df_raw.columns:
            dt = pd.to_datetime(df_raw["date"])
        else:
            dt = pd.date_range("2026-01-01", periods=n, freq="15min")
        ts = dt[b1:b2]
        data_stamp = np.zeros((b2 - b1, 4), dtype=np.float32)
        data_stamp[:, 0] = ts.dt.month.values / 12.0 - 0.5
        data_stamp[:, 1] = (ts.dt.day.values - 1) / 30.0 - 0.5
        data_stamp[:, 2] = ts.dt.weekday.values / 6.0 - 0.5
        data_stamp[:, 3] = ts.dt.hour.values / 23.0 - 0.5

        self.data_x = data[b1:b2]
        self.data_y = data[b1:b2]
        self.data_stamp = data_stamp
        self.tot_len = len(self.data_x) - seq_len - pred_len + 1

    def __len__(self):
        return self.tot_len * self.enc_in

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return (
            seq_x.astype(np.float32),
            seq_y.astype(np.float32),
            seq_x_mark.astype(np.float32),
            seq_y_mark.astype(np.float32),
        )


def train_timellm(
    csv_path: str,
    cfg: Optional[TimeLLMConfig] = None,
    train_epochs: int = 100,
    batch_size: int = 24,
    learning_rate: float = 0.01,
    patience: int = 10,
    pct_start: float = 0.2,
    lradj: str = "type1",
    device: Optional[torch.device] = None,
    resample_freq: str = "15min",
):
    """Train TimeLLM on VPP data. Freezes LLM backbone, trains adapter layers.

    Aligned with Time-LLM/run_main.py + scripts/train_single_gpu.sh:
      - lradj='type1' → OneCycleLR (stepped per batch, pct_start=0.2)
      - lradj='COS'   → CosineAnnealingLR (stepped per epoch)
    Default: resample to 15min, seq_len=192 (2 days), pred_len=48 (12h).
    """
    from torch.utils.data import DataLoader
    from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

    if cfg is None:
        cfg = TimeLLMConfig(enc_in=3, seq_len=192, pred_len=48, label_len=48,
                            d_model=32, d_ff=128)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[TimeLLM] Loading datasets from {csv_path} (resample={resample_freq})...")
    train_set = VPPDataset(csv_path, "train", cfg.seq_len, cfg.label_len, cfg.pred_len,
                           resample_freq=resample_freq)
    val_set = VPPDataset(csv_path, "val", cfg.seq_len, cfg.label_len, cfg.pred_len,
                         scaler=train_set.scaler, resample_freq=resample_freq)
    cfg.enc_in = train_set.enc_in

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=4, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=2, drop_last=True)

    train_steps = len(train_loader)
    print(f"[TimeLLM] Building model (enc_in={cfg.enc_in}, seq={cfg.seq_len}, "
          f"pred={cfg.pred_len}, llm={cfg.llm_model})...")
    print(f"[TimeLLM] Scheduler: {lradj}, LR: {learning_rate}, pct_start: {pct_start}")
    model = TimeLLMModel(cfg).float().to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"[TimeLLM] Trainable parameters: {total_trainable:,}")

    optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)

    if lradj == "COS":
        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-8)
    else:
        scheduler = OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            steps_per_epoch=train_steps,
            pct_start=pct_start,
            epochs=train_epochs,
        )

    criterion = torch.nn.MSELoss()
    mae_metric = torch.nn.L1Loss()

    from tqdm import tqdm

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    stale = 0

    for epoch in range(train_epochs):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{train_epochs}", unit="batch")
        for batch_x, batch_y, batch_x_mark, batch_y_mark in pbar:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -cfg.pred_len:, :]).to(device)
            dec_inp = torch.cat([batch_y[:, :cfg.label_len, :], dec_inp], dim=1)

            optimizer.zero_grad()
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            f_dim = 0
            outputs = outputs[:, -cfg.pred_len:, f_dim:]
            targets = batch_y[:, -cfg.pred_len:, f_dim:]
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.6f}")

            if lradj != "COS":
                scheduler.step()

        if lradj == "COS":
            scheduler.step()

        train_loss = float(np.mean(train_losses))

        # Validation
        model.eval()
        val_losses = []
        val_mae_losses = []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in val_loader:
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                batch_x_mark = batch_x_mark.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)

                dec_inp = torch.zeros_like(batch_y[:, -cfg.pred_len:, :]).to(device)
                dec_inp = torch.cat([batch_y[:, :cfg.label_len, :], dec_inp], dim=1)

                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = 0
                outputs = outputs[:, -cfg.pred_len:, f_dim:]
                targets = batch_y[:, -cfg.pred_len:, f_dim:]
                val_losses.append(criterion(outputs, targets).item())
                val_mae_losses.append(mae_metric(outputs, targets).item())

        val_loss = float(np.mean(val_losses))
        val_mae = float(np.mean(val_mae_losses))
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch+1}/{train_epochs} | "
              f"Train Loss: {train_loss:.7f} | Val Loss: {val_loss:.7f} | "
              f"MAE: {val_mae:.7f} | LR: {lr_now:.8f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale = 0
            torch.save(model.state_dict(), str(CHECKPOINT_DIR / "checkpoint.pth"))
            cfg.save(str(CHECKPOINT_DIR / "config.json"))
            with open(str(CHECKPOINT_DIR / "scaler.pkl"), "wb") as f_scaler:
                pickle.dump(train_set.scaler, f_scaler)
            print(f"  -> Best model saved (val_loss={val_loss:.7f})")
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    print(f"[TimeLLM] Training complete. Best val loss: {best_val_loss:.7f}")
    print(f"  Checkpoint: {CHECKPOINT_DIR / 'checkpoint.pth'}")
    return best_val_loss


def load_model(
    cfg: Optional[TimeLLMConfig] = None,
    checkpoint_path: Optional[str] = None,
    device: Optional["torch.device"] = None,
) -> "TimeLLMModel":
    if cfg is None:
        config_path = CHECKPOINT_DIR / "config.json"
        if config_path.exists():
            cfg = TimeLLMConfig.load(str(config_path))
        else:
            cfg = TimeLLMConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path is None:
        checkpoint_path = str(CHECKPOINT_DIR / "checkpoint.pth")

    model = TimeLLMModel(cfg).float().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(state_dict, strict=False)
        print("Load TimeLLM Model Successfully!")
    except RuntimeError as e:
        print(f"[WARN] Checkpoint shape mismatch (needs retraining): {e}")
        print("[WARN] Using randomly initialized model — predictions will be unreliable.")
    model.eval()
    return model


def forecast_recent_window(
    *,
    csv_path: str,
    targets: List[str],
    window_rows: int = 0,
    steps: int = 48,
    lookback: int = 192,
    retrain: bool = False,
    base_date: str = "2026-01-01",
    cfg: Optional[TimeLLMConfig] = None,
) -> Dict[str, np.ndarray]:
    """
    Load CSV, run Time-LLM inference, and return per-target forecast arrays.
    Matches the signature of predict.lstm.lstm_model.forecast_recent_window.
    Input CSV is automatically resampled to 15-min to match training resolution.
    """

    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    config_path = CHECKPOINT_DIR / "config.json"
    if cfg is None:
        if config_path.exists():
            cfg = TimeLLMConfig.load(str(config_path))
        else:
            cfg = TimeLLMConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(p, encoding="utf-8-sig")
    df = _ensure_datetime(df, base_date)
    df = df.sort_values("Datetime").reset_index(drop=True)

    # Resample to 15-min if needed (match training resolution)
    dt_col = df["Datetime"].dropna()
    if dt_col.size >= 2:
        median_s = float(dt_col.diff().dropna().dt.total_seconds().median())
        if median_s < 15 * 60:
            time_cols = {"Datetime", "Hour", "Period"}
            num_cols = [c for c in df.columns if c not in time_cols]
            df = (
                df.set_index("Datetime")[num_cols]
                .resample("15min")
                .mean()
                .dropna()
                .reset_index()
            )

    if window_rows > 0 and len(df) > window_rows:
        df = df.iloc[-window_rows:].reset_index(drop=True)

    data_values = _prepare_features(df, cfg.enc_in)
    timestamps = df["Datetime"].values

    scaler_path = CHECKPOINT_DIR / "scaler.pkl"
    if scaler_path.exists():
        with open(str(scaler_path), "rb") as f_scaler:
            scaler = pickle.load(f_scaler)
    else:
        scaler = StandardScaler()
        full_df = pd.read_csv(p, encoding="utf-8-sig")
        full_df = _ensure_datetime(full_df, base_date)
        full_df = full_df.sort_values("Datetime").reset_index(drop=True)
        full_data = _prepare_features(full_df, cfg.enc_in)
        num_train = int(len(full_data) * 0.7)
        scaler.fit(full_data[:num_train])
    data_scaled = scaler.transform(data_values)

    total_len = len(data_scaled)
    if total_len < cfg.seq_len:
        raise ValueError(
            f"Not enough data: {total_len} rows, need at least seq_len={cfg.seq_len}"
        )

    model = load_model(cfg, device=device)

    step_minutes = _infer_step_minutes(df)
    all_preds: List[np.ndarray] = []
    remaining = steps
    current_data = data_scaled.copy()
    current_ts = timestamps.copy()

    while remaining > 0:
        cur_len = len(current_data)
        start_idx = cur_len - cfg.seq_len
        seq_x = current_data[start_idx:]
        seq_x_tensor = torch.from_numpy(seq_x).float().unsqueeze(0).to(device)

        ts_input = current_ts[start_idx:]
        x_mark = create_time_features(ts_input)
        x_mark_tensor = torch.from_numpy(x_mark).float().unsqueeze(0).to(device)

        last_ts = pd.Timestamp(current_ts[-1])
        future_ts = pd.date_range(
            last_ts + pd.Timedelta(minutes=step_minutes),
            periods=cfg.pred_len,
            freq=f"{step_minutes}min",
        )
        dec_ts = np.concatenate([
            current_ts[max(0, cur_len - cfg.label_len):],
            future_ts.values,
        ])
        dec_ts = dec_ts[: cfg.label_len + cfg.pred_len]
        y_mark = create_time_features(dec_ts)
        y_mark_tensor = torch.from_numpy(y_mark).float().unsqueeze(0).to(device)

        dec_inp = np.zeros((cfg.label_len + cfg.pred_len, cfg.enc_in), dtype=np.float32)
        label_data = current_data[max(0, cur_len - cfg.label_len):]
        dec_inp[:len(label_data)] = label_data
        dec_inp_tensor = torch.from_numpy(dec_inp).float().unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(seq_x_tensor, x_mark_tensor, dec_inp_tensor, y_mark_tensor)
        pred_chunk = outputs.cpu().numpy()[0]

        take = min(cfg.pred_len, remaining)
        all_preds.append(pred_chunk[:take])
        remaining -= take

        if remaining > 0:
            current_data = np.concatenate([current_data, pred_chunk[:take]], axis=0)
            new_ts = pd.date_range(
                last_ts + pd.Timedelta(minutes=step_minutes),
                periods=take,
                freq=f"{step_minutes}min",
            ).values
            current_ts = np.concatenate([current_ts, new_ts])

    pred_full = np.concatenate(all_preds, axis=0)
    pred_inv = scaler.inverse_transform(pred_full)

    time_cols = {"Datetime", "Hour", "Period"}
    feature_cols = [c for c in df.columns if c not in time_cols]
    col_to_idx = {}
    for i, col in enumerate(feature_cols[:cfg.enc_in]):
        col_to_idx[col] = i

    results: Dict[str, np.ndarray] = {}
    for target in targets:
        col_name = _resolve_target_column(df, target)
        if col_name and col_name in col_to_idx:
            idx = col_to_idx[col_name]
            results[target] = pred_inv[:, idx].astype(np.float32)
        else:
            results[target] = np.zeros(steps, dtype=np.float32)

    return results


def _infer_step_minutes(df: pd.DataFrame) -> int:
    dt = pd.to_datetime(df["Datetime"], errors="coerce").dropna().sort_values()
    if dt.size < 2:
        return 15
    diffs = dt.diff().dropna().dt.total_seconds().values
    if diffs.size == 0:
        return 15
    return int(max(1, round(float(np.median(diffs)) / 60.0)))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Time-LLM Forecaster")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "checkpoint.pth"))
    parser.add_argument("--llm-path", type=str, default="")
    parser.add_argument("--targets", nargs="+", default=["Load", "PV", "Price"])
    args = parser.parse_args()

    cfg = TimeLLMConfig(
        seq_len=args.seq_len,
        pred_len=args.steps,
        llm_path=args.llm_path or "",
    )

    results = forecast_recent_window(
        csv_path=args.csv,
        targets=args.targets,
        steps=args.steps,
        lookback=args.seq_len,
        cfg=cfg,
    )

    for target, values in results.items():
        print(f"{target}: {min(values):.2f} ~ {max(values):.2f} kW ({len(values)} steps)")
