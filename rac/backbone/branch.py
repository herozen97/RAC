# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2025 Jiaming Ma
# Portions from Autoformer, Copyright (c) 2021 THUML @ Tsinghua University.
# Modified for RAC: expose the base and residual paths, and aggregate per window.
"""Backbone branch for the base forecast and reconstruction residual; see NOTICE.md."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from rac.config import SLOTS_PER_DAY


class MovingAverage(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class FeedForward(nn.Module):
    def __init__(self, input_dim, hidden_dim) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(
                in_channels=input_dim, out_channels=4 * hidden_dim, kernel_size=(1, 1), bias=True
            ),
            nn.GELU(),
            nn.Dropout(p=0.15),
            nn.Conv2d(
                in_channels=4 * hidden_dim, out_channels=hidden_dim, kernel_size=(1, 1), bias=True
            ),
        )

    def forward(self, input_data):
        hidden = self.fc(input_data)
        return hidden + input_data


class SensorMLP(nn.Module):
    def __init__(self, seq_len, horizon, num_layer, model_dim, prompt_dim, kernel_size):
        super().__init__()
        self.time_in_day_emb = nn.Parameter(torch.empty(SLOTS_PER_DAY, prompt_dim))
        nn.init.xavier_uniform_(self.time_in_day_emb)
        self.day_in_week_emb = nn.Parameter(torch.empty(7, prompt_dim))
        nn.init.xavier_uniform_(self.day_in_week_emb)

        self.decomposition = SeriesDecomposition(kernel_size)
        self.time_series_emb_layer1 = nn.Conv1d(
            in_channels=seq_len, out_channels=model_dim, kernel_size=1, bias=True
        )
        self.time_series_emb_layer2 = nn.Conv1d(
            in_channels=seq_len, out_channels=model_dim, kernel_size=1, bias=True
        )
        width = model_dim + 2 * prompt_dim
        self.encoder = nn.Sequential(*[FeedForward(width, width) for _ in range(num_layer)])
        self.regression_layer = nn.Conv2d(
            in_channels=width, out_channels=horizon, kernel_size=(1, 1), bias=True
        )

    def forward(self, history_data):
        tod = (history_data[:, -1, :, 1] * SLOTS_PER_DAY).long().clamp(0, SLOTS_PER_DAY - 1)
        dow = (history_data[:, -1, :, 2] * 7).long().clamp(0, 6)
        seasonal_init, trend_init = self.decomposition(history_data[..., 0])
        seasonal_output = self.time_series_emb_layer1(seasonal_init)
        trend_output = self.time_series_emb_layer2(trend_init)
        time_series_emb = (seasonal_output + trend_output).unsqueeze(-1)

        tod_emb = self.time_in_day_emb[tod].transpose(1, 2).unsqueeze(-1)
        dow_emb = self.day_in_week_emb[dow].transpose(1, 2).unsqueeze(-1)
        hidden = torch.cat((time_series_emb, tod_emb, dow_emb), dim=1)
        embedded = hidden.transpose(1, -1)
        hidden = self.encoder(hidden)
        encoded = hidden.transpose(1, -1)
        return embedded, encoded, self.regression_layer(hidden)


class CoreAdaptive(nn.Module):
    def __init__(self, width, core_num, head):
        super().__init__()
        self.head_dim = width // head
        self.cores = nn.Parameter(torch.randn((head, core_num, self.head_dim)))
        self.value = nn.Conv2d(width, width, kernel_size=(1, 1))
        self.ffn = nn.Sequential(
            nn.Conv2d(2 * width, 8 * width, kernel_size=(1, 1)),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Conv2d(8 * width, width, kernel_size=(1, 1)),
        )
        self.norm = nn.BatchNorm2d(width)

    def forward(self, encoded):
        state = encoded.permute(0, 3, 1, 2)
        b, f, t, n = state.shape
        q = self.value(state)
        q = torch.stack(torch.split(q, self.head_dim, dim=1), dim=1)
        affiliation = (
            torch.einsum("hcd, bhdtn -> bhctn", self.cores, q).transpose(-2, -3)
            / self.head_dim**0.5
        )
        affiliation_node_to_core = torch.softmax(affiliation, dim=-1)
        affiliation_core_to_node = torch.softmax(affiliation, dim=-2)
        v = torch.stack(torch.split(state, self.head_dim, dim=1), dim=1)
        v = torch.einsum("bhftn, bhtcn -> bhftc", v, affiliation_node_to_core)
        v = torch.einsum("bhftc, bhtcn -> bhftn", v, affiliation_core_to_node)
        # Merge only head and channels_per_head, never the batch axis.
        v = v.reshape(b, f, t, n)
        output = self.norm(self.ffn(torch.cat([state - v, v], dim=1)) + state)
        return output.permute(0, 2, 3, 1)


class BackboneBranch(nn.Module):
    """Return the base forecast and the reconstruction residual representation."""

    def __init__(self, cfg):
        super().__init__()
        self.base_predictor = SensorMLP(
            cfg["seq_len"],
            cfg["horizon"],
            cfg["num_layer"],
            cfg["model_dim"],
            cfg["prompt_dim"],
            cfg["kernel_size"],
        )
        # The residual path has its own encoder, not a second embedding or forecast head.
        self.residual_encoder = copy.deepcopy(self.base_predictor.encoder)
        self.in_dim = cfg["model_dim"] + 2 * cfg["prompt_dim"]
        self.reconstruct = CoreAdaptive(self.in_dim, cfg["core"], cfg["head"])
        self.decoder = nn.Sequential(
            nn.Linear(self.in_dim, cfg["hid_dim"]),
            nn.GELU(),
            nn.Linear(cfg["hid_dim"], cfg["horizon"]),
        )

    def forward(self, x):
        embedded, encoded, base = self.base_predictor(x)
        gap = embedded - self.reconstruct(encoded)
        residual = self.residual_encoder(gap.transpose(1, -1)).transpose(1, -1)
        return base.squeeze(-1), residual.squeeze(1)

    def decode(self, features):
        """Map fused features (batch, sensors, width) to a residual forecast."""
        return self.decoder(features.unsqueeze(1)).transpose(1, -1).squeeze(-1)
