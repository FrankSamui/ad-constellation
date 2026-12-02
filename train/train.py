from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import pickle
import random
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats as scipy_stats
from scipy.special import stdtr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests
from torch_geometric.nn import GATv2Conv as _GATConv
from torch_geometric.nn import global_mean_pool

FEATURE_COLUMNS = (
    "vol_rel_WMH",
    "surf_TSA",
    "vol_TIV",
    "vol_rel_csf",
    "vol_rel_gm",
    "vol_rel_wm",
    "dist_thickness_1",
    "dist_thickness_2",
    "dist_thickness_kmeans_inner3_1",
    "dist_thickness_kmeans_inner3_2",
    "dist_thickness_kmeans_inner3_3",
    "dist_thickness_kmeans_inner3_4",
    "dist_thickness_kmeans_inner3_5",
    "dist_thickness_kmeans_inner3_6",
    "dist_thickness_kmeans_inner3_7",
    "dist_thickness_kmeans_inner3_8",
    "dist_thickness_kmeans_inner3_9",
    "dist_thickness_kmeans_outer2_1",
    "dist_thickness_kmeans_outer2_2",
    "dist_thickness_kmeans_outer2_3",
    "dist_thickness_kmeans_outer2_4",
    "dist_thickness_kmeans_outer2_5",
    "dist_thickness_kmeans_outer2_6",
    "VgmlSupFroG",
    "VgmrSupFroG",
    "VgmlMidFroG",
    "VgmrMidFroG",
    "VgmlInfFroG",
    "VgmrInfFroG",
    "VgmlPrcG",
    "VgmrPrcG",
    "VgmlMidOrbG",
    "VgmrMidOrbG",
    "VgmlLatOrbG",
    "VgmrLatOrbG",
    "VgmlRecG",
    "VgmrRecG",
    "VgmlPoCG",
    "VgmrPoCG",
    "VgmlSupParG",
    "VgmrSupParG",
    "VgmlSupMarG",
    "VgmrSupMarG",
    "VgmlAngG",
    "VgmrAngG",
    "VgmlPCu",
    "VgmrPCu",
    "VgmlSupOccG",
    "VgmrSupOccG",
    "VgmlMidOccG",
    "VgmrMidOccG",
    "VgmlInfOccG",
    "VgmrInfOccG",
    "VgmlCun",
    "VgmrCun",
    "VgmlSupTemG",
    "VgmrSupTemG",
    "VgmlMidTemG",
    "VgmrMidTemG",
    "VgmlInfTemG",
    "VgmrInfTemG",
    "VgmlParHipG",
    "VgmrParHipG",
    "VgmlLinG",
    "VgmrLinG",
    "VgmlFusG",
    "VgmrFusG",
    "VgmlIns",
    "VgmrIns",
    "VgmlCinG",
    "VgmrCinG",
    "VgmlCau",
    "VgmrCau",
    "VgmlPut",
    "VgmrPut",
    "VgmlHip",
    "VgmrHip",
    "VgmbCBeL",
    "VgmbBst",
    "VwmlSupFroG",
    "VwmrSupFroG",
    "VwmlMidFroG",
    "VwmrMidFroG",
    "VwmlInfFroG",
    "VwmrInfFroG",
    "VwmlPrcG",
    "VwmrPrcG",
    "VwmlMidOrbG",
    "VwmrMidOrbG",
    "VwmlLatOrbG",
    "VwmrLatOrbG",
    "VwmlRecG",
    "VwmrRecG",
    "VwmlPoCG",
    "VwmrPoCG",
    "VwmlSupParG",
    "VwmrSupParG",
    "VwmlSupMarG",
    "VwmrSupMarG",
    "VwmlAngG",
    "VwmrAngG",
    "VwmlPCu",
    "VwmrPCu",
    "VwmlSupOccG",
    "VwmrSupOccG",
    "VwmlMidOccG",
    "VwmrMidOccG",
    "VwmlInfOccG",
    "VwmrInfOccG",
    "VwmlCun",
    "VwmrCun",
    "VwmlSupTemG",
    "VwmrSupTemG",
    "VwmlMidTemG",
    "VwmrMidTemG",
    "VwmlInfTemG",
    "VwmrInfTemG",
    "VwmlParHipG",
    "VwmrParHipG",
    "VwmlLinG",
    "VwmrLinG",
    "VwmlFusG",
    "VwmrFusG",
    "VwmlIns",
    "VwmrIns",
    "VwmlCinG",
    "VwmrCinG",
    "VwmlCau",
    "VwmrCau",
    "VwmlPut",
    "VwmrPut",
    "VwmlHip",
    "VwmrHip",
    "VwmbCBeL",
    "VwmbBst",
    "age",
    "sex",
)

ROI_MAPPING = {
    21: "lSupFroG",
    22: "rSupFroG",
    23: "lMidFroG",
    24: "rMidFroG",
    25: "lInfFroG",
    26: "rInfFroG",
    27: "lPrcG",
    28: "rPrcG",
    29: "lMidOrbG",
    30: "rMidOrbG",
    31: "lLatOrbG",
    32: "rLatOrbG",
    33: "lRecG",
    34: "rRecG",
    41: "lPoCG",
    42: "rPoCG",
    43: "lSupParG",
    44: "rSupParG",
    45: "lSupMarG",
    46: "rSupMarG",
    47: "lAngG",
    48: "rAngG",
    49: "lPCu",
    50: "rPCu",
    61: "lSupOccG",
    62: "rSupOccG",
    63: "lMidOccG",
    64: "rMidOccG",
    65: "lInfOccG",
    66: "rInfOccG",
    67: "lCun",
    68: "rCun",
    81: "lSupTemG",
    82: "rSupTemG",
    83: "lMidTemG",
    84: "rMidTemG",
    85: "lInfTemG",
    86: "rInfTemG",
    87: "lParHipG",
    88: "rParHipG",
    89: "lLinG",
    90: "rLinG",
    91: "lFusG",
    92: "rFusG",
    101: "lIns",
    102: "rIns",
    121: "lCinG",
    122: "rCinG",
    161: "lCau",
    162: "rCau",
    163: "lPut",
    164: "rPut",
    165: "lHip",
    166: "rHip",
    181: "bCBeL",
    182: "bBst",
}

FEATURE_NAMES = (
    "node_count",
    "family_density",
    "mean_abs_score",
    "sign_balance",
    "mean_edge_weight",
    "center_x",
    "center_y",
    "center_z",
)


class MLPBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        activation: str = "silu",
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        if activation == "silu":
            self.act = nn.SiLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        elif activation == "elu":
            self.act = nn.ELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class FlexibleMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[Sequence[int]],
        output_dim: int = 1,
        activation: str = "silu",
        dropout: float = 0.0,
        use_layernorm: bool = False,
    ) -> None:
        super().__init__()
        resolved_hidden_dims = tuple((int(dim) for dim in hidden_dims or ()))
        layers: list[nn.Module] = []
        prev_dim = int(input_dim)
        for hidden_dim in resolved_hidden_dims:
            layers.append(
                MLPBlock(
                    prev_dim,
                    int(hidden_dim),
                    dropout=dropout,
                    activation=activation,
                    use_layernorm=use_layernorm,
                )
            )
            prev_dim = int(hidden_dim)
        layers.append(nn.Linear(prev_dim, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialEdgeEnhancementMixin:
    def _init_spatial_edge_enhancement(
        self,
        use_spatial_edge_enhancement: bool,
        spatial_gate_hidden_dims: Optional[Sequence[int]],
        activation: str,
        spatial_lambda_max: float,
        spatial_lambda_init: float,
        spatial_gate_use_layernorm: bool,
        spatial_edge_mode: str = "roi_plus_dist",
    ) -> None:
        self.use_spatial_edge_enhancement = bool(use_spatial_edge_enhancement)
        self.spatial_lambda_max = float(spatial_lambda_max)
        self.spatial_gate_hidden_dims = tuple(
            (int(dim) for dim in spatial_gate_hidden_dims or (8,))
        )
        self.spatial_gate_use_layernorm = bool(spatial_gate_use_layernorm)
        self.spatial_edge_mode = str(spatial_edge_mode).lower().strip()
        if self.spatial_edge_mode not in {
            "roi_plus_dist",
            "roi_multiply_dist",
            "dist_only",
        }:
            self.spatial_edge_mode = "roi_plus_dist"
        self.spatial_edge_gate: Optional[nn.Module]
        self.spatial_lambda_logit: Optional[nn.Parameter]
        if not self.use_spatial_edge_enhancement:
            self.spatial_edge_gate = None
            self.spatial_lambda_logit = None
            return
        self.spatial_edge_gate = FlexibleMLP(
            input_dim=2,
            hidden_dims=self.spatial_gate_hidden_dims,
            output_dim=1,
            activation=activation,
            dropout=0.0,
            use_layernorm=self.spatial_gate_use_layernorm,
        )
        lambda_init = min(max(float(spatial_lambda_init), 0.0001), 1.0 - 0.0001)
        if self.spatial_lambda_max <= 0:
            raise ValueError("spatial_lambda_max 必须大于 0")
        scaled_init = min(
            max(lambda_init / self.spatial_lambda_max, 0.0001), 1.0 - 0.0001
        )
        init_logit = float(torch.logit(torch.tensor(scaled_init)).item())
        self.spatial_lambda_logit = nn.Parameter(
            torch.tensor(init_logit, dtype=torch.float32)
        )

    def _compute_enhanced_edge_attr(
        self, edge_attr: Optional[torch.Tensor], device: torch.device
    ) -> Optional[torch.Tensor]:
        if edge_attr is None:
            return None
        if edge_attr.dim() == 1:
            return edge_attr.unsqueeze(-1).to(device)
        edge_attr = edge_attr.to(device)
        if not getattr(self, "use_spatial_edge_enhancement", False):
            return edge_attr[:, :1]
        if edge_attr.size(-1) < 4:
            raise ValueError(
                "启用空间边增强时，edge_attr 至少需要 4 维: [initial_weight, distance_norm, same_roi, base_kernel]"
            )
        initial_weight = edge_attr[:, 0:1]
        gate_input = edge_attr[:, 1:3]
        base_kernel = edge_attr[:, 3:4]
        gate_logits = self.spatial_edge_gate(gate_input)
        gate = torch.sigmoid(gate_logits)
        lambda_value = self.spatial_lambda_max * torch.sigmoid(
            self.spatial_lambda_logit
        )
        if self.spatial_edge_mode == "dist_only":
            return initial_weight * (1.0 + lambda_value * gate * base_kernel)
        if self.spatial_edge_mode == "roi_multiply_dist":
            return initial_weight * (1.0 + lambda_value * gate * base_kernel)
        enhanced = initial_weight + lambda_value * gate * base_kernel
        return enhanced


def _make_activation(activation: str) -> nn.Module:
    if activation == "silu":
        return nn.SiLU()
    if activation == "gelu":
        return nn.GELU()
    if activation == "elu":
        return nn.ELU()
    if activation == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {activation}")


def _build_gat_kwargs(
    in_channels: int,
    out_channels: int,
    heads: int,
    concat: bool,
    dropout: float,
    edge_dim: Optional[int],
) -> dict:
    signature = inspect.signature(_GATConv.__init__)
    kwargs = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "heads": heads,
        "concat": concat,
        "dropout": dropout,
    }
    if edge_dim is not None and "edge_dim" in signature.parameters:
        kwargs["edge_dim"] = edge_dim
    return kwargs


def _ensure_node_feature_shape(
    x_img: torch.Tensor, graph_input_dim: int
) -> torch.Tensor:
    if x_img.dim() == 1:
        x_img = x_img.unsqueeze(-1)
    if x_img.dim() != 2:
        raise ValueError(
            f"x_img must have shape [num_nodes, features] or [num_nodes], got {tuple(x_img.shape)}"
        )
    if x_img.size(-1) != graph_input_dim:
        if graph_input_dim == 1 and x_img.size(-1) > 1:
            x_img = x_img[:, :1]
        else:
            raise ValueError(
                f"x_img feature dimension mismatch: expected {graph_input_dim}, got {x_img.size(-1)}"
            )
    return x_img


def _apply_gat_layer(
    conv: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
) -> torch.Tensor:
    if edge_attr is None:
        return conv(x, edge_index)
    signature = inspect.signature(conv.forward)
    if "edge_attr" in signature.parameters:
        return conv(x, edge_index, edge_attr=edge_attr)
    return conv(x, edge_index)


class EqualDualGatedGraphClassifier(SpatialEdgeEnhancementMixin, nn.Module):
    def __init__(
        self,
        num_tab_features: int,
        graph_input_dim: int = 1,
        tab_hidden_dim: int = 64,
        tab_hidden_dims: Optional[Sequence[int]] = None,
        tab_output_dim: int = 64,
        graph_hidden_dim: int = 16,
        graph_heads: int = 2,
        graph_output_dim: int = 32,
        gate_hidden_dim: int = 64,
        classifier_hidden_dim: int = 32,
        dropout_tab: float = 0.2,
        dropout_graph: float = 0.2,
        dropout_cls: float = 0.2,
        use_edge_attr: bool = True,
        activation: str = "silu",
        cross_gate_scale_init: float = 0.25,
        fusion_type: str = "dual_gate_adaptive",
        fusion_mlp_hidden_dims: Optional[Sequence[int]] = None,
        use_spatial_edge_enhancement: bool = False,
        spatial_lambda_max: float = 1.0,
        spatial_lambda_init: float = 0.1,
        spatial_gate_hidden_dims: Optional[Sequence[int]] = None,
        spatial_gate_use_layernorm: bool = False,
        spatial_edge_mode: str = "roi_plus_dist",
        **_: object,
    ) -> None:
        super().__init__()
        self.num_tab_features = num_tab_features
        self.graph_input_dim = graph_input_dim
        self.use_edge_attr = use_edge_attr
        self.activation = activation
        self.fusion_type = str(fusion_type).lower().strip()
        self._init_spatial_edge_enhancement(
            use_spatial_edge_enhancement=use_spatial_edge_enhancement,
            spatial_gate_hidden_dims=spatial_gate_hidden_dims,
            activation=activation,
            spatial_lambda_max=spatial_lambda_max,
            spatial_lambda_init=spatial_lambda_init,
            spatial_gate_use_layernorm=spatial_gate_use_layernorm,
            spatial_edge_mode=spatial_edge_mode,
        )
        resolved_tab_hidden_dims = self._resolve_tab_hidden_dims(
            tab_hidden_dim=tab_hidden_dim,
            tab_hidden_dims=tab_hidden_dims,
            tab_output_dim=tab_output_dim,
        )
        self.tab_hidden_dims = resolved_tab_hidden_dims
        self.fusion_dim = int(resolved_tab_hidden_dims[-1])
        self.graph_input_proj = nn.Linear(graph_input_dim, graph_hidden_dim)
        self.graph_input_norm = nn.LayerNorm(graph_hidden_dim)
        self.graph_input_dropout = nn.Dropout(dropout_graph)
        conv_kwargs_1 = _build_gat_kwargs(
            in_channels=graph_hidden_dim,
            out_channels=graph_hidden_dim,
            heads=graph_heads,
            concat=True,
            dropout=dropout_graph,
            edge_dim=1 if use_edge_attr else None,
        )
        self.graph_conv1 = _GATConv(**conv_kwargs_1)
        self.graph_conv1_norm = nn.LayerNorm(graph_hidden_dim * graph_heads)
        conv_kwargs_2 = _build_gat_kwargs(
            in_channels=graph_hidden_dim * graph_heads,
            out_channels=graph_output_dim,
            heads=1,
            concat=False,
            dropout=dropout_graph,
            edge_dim=1 if use_edge_attr else None,
        )
        self.graph_conv2 = _GATConv(**conv_kwargs_2)
        self.graph_conv2_norm = nn.LayerNorm(graph_output_dim)
        self.graph_branch_dropout = nn.Dropout(dropout_graph)
        self.tab_encoder = self._build_tab_encoder(
            input_dim=num_tab_features,
            hidden_dims=resolved_tab_hidden_dims,
            dropout=dropout_tab,
            activation=activation,
        )
        self.image_to_fusion_projection = nn.Sequential(
            nn.Linear(graph_output_dim, self.fusion_dim), nn.LayerNorm(self.fusion_dim)
        )
        self.tab_to_image_gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, gate_hidden_dim),
            self._make_activation(activation),
            nn.Linear(gate_hidden_dim, self.fusion_dim),
            nn.Sigmoid(),
        )
        self.image_to_tab_gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, gate_hidden_dim),
            self._make_activation(activation),
            nn.Linear(gate_hidden_dim, self.fusion_dim),
            nn.Sigmoid(),
        )
        self.tab_to_image_scale = nn.Parameter(
            torch.tensor(float(cross_gate_scale_init), dtype=torch.float32)
        )
        self.image_to_tab_scale = nn.Parameter(
            torch.tensor(float(cross_gate_scale_init), dtype=torch.float32)
        )
        fusion_hidden_dims = tuple((int(x) for x in fusion_mlp_hidden_dims or (64, 32)))
        if self.fusion_type == "concat_mlp":
            self.concat_mlp = self._build_concat_mlp(
                input_dim=self.fusion_dim * 2,
                output_dim=self.fusion_dim,
                hidden_dims=fusion_hidden_dims,
                dropout=dropout_cls,
                activation=activation,
            )
            classifier_input_dim = self.fusion_dim
        else:
            self.concat_mlp = nn.Identity()
            classifier_input_dim = self.fusion_dim * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Linear(classifier_input_dim, classifier_hidden_dim),
            self._make_activation(activation),
            nn.Dropout(dropout_cls),
            nn.Linear(classifier_hidden_dim, 1),
        )
        self.input_representation = "node"
        self._initialize_parameters()

    @staticmethod
    def _make_activation(activation: str) -> nn.Module:
        return _make_activation(activation)

    def _initialize_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _resolve_tab_hidden_dims(
        tab_hidden_dim: int,
        tab_hidden_dims: Optional[Sequence[int]],
        tab_output_dim: int,
    ) -> tuple[int, ...]:
        if tab_hidden_dims is not None:
            resolved = tuple((int(x) for x in tab_hidden_dims))
            if len(resolved) == 0:
                return (int(tab_output_dim),)
            if resolved[-1] != int(tab_output_dim):
                resolved = tuple(list(resolved[:-1]) + [int(tab_output_dim)])
            return resolved
        return (
            (int(tab_hidden_dim), int(tab_output_dim))
            if int(tab_hidden_dim) != int(tab_output_dim)
            else (int(tab_output_dim),)
        )

    @staticmethod
    def _build_tab_encoder(
        input_dim: int, hidden_dims: Sequence[int], dropout: float, activation: str
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(
                MLPBlock(
                    prev_dim,
                    int(dim),
                    dropout=dropout,
                    activation=activation,
                    use_layernorm=True,
                )
            )
            prev_dim = int(dim)
        return nn.Sequential(*layers)

    @staticmethod
    def _build_concat_mlp(
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
        activation: str,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev_dim = int(input_dim)
        for dim in hidden_dims:
            layers.append(
                MLPBlock(
                    prev_dim,
                    int(dim),
                    dropout=dropout,
                    activation=activation,
                    use_layernorm=True,
                )
            )
            prev_dim = int(dim)
        layers.append(nn.Linear(prev_dim, int(output_dim)))
        layers.append(nn.LayerNorm(int(output_dim)))
        return nn.Sequential(*layers)

    def _graph_encode(
        self,
        x_img: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        batch: torch.Tensor,
    ) -> torch.Tensor:
        x_img = _ensure_node_feature_shape(x_img, self.graph_input_dim)
        x = self.graph_input_proj(x_img)
        x = self.graph_input_norm(x)
        x = self._make_activation(self.activation)(x)
        x = self.graph_input_dropout(x)
        edge_attr_prepared = (
            self._compute_enhanced_edge_attr(edge_attr, x.device)
            if self.use_edge_attr
            else None
        )
        x = _apply_gat_layer(self.graph_conv1, x, edge_index, edge_attr_prepared)
        x = self.graph_conv1_norm(x)
        x = self._make_activation(self.activation)(x)
        x = self.graph_branch_dropout(x)
        x = _apply_gat_layer(self.graph_conv2, x, edge_index, edge_attr_prepared)
        x = self.graph_conv2_norm(x)
        x = self._make_activation(self.activation)(x)
        x = self.graph_branch_dropout(x)
        return global_mean_pool(x, batch)

    def forward(
        self,
        x_img: torch.Tensor,
        x_tab: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        batch: torch.Tensor,
    ):
        z_tab = self.tab_encoder(x_tab)
        z_img = self._graph_encode(x_img, edge_index, edge_attr, batch)
        z_img = self.image_to_fusion_projection(z_img)
        pair = torch.cat([z_tab, z_img], dim=-1)
        gate_img = self.tab_to_image_gate(pair)
        gate_tab = self.image_to_tab_gate(pair)
        z_img_enhanced = z_img + self.tab_to_image_scale * gate_img * z_tab
        z_tab_enhanced = z_tab + self.image_to_tab_scale * gate_tab * z_img
        if self.fusion_type == "concat_mlp":
            fused = self.concat_mlp(torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1))
        else:
            fused = torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1)
        logits = self.classifier(fused)
        edge_attr_out = edge_attr.to(logits.device) if edge_attr is not None else None
        return (logits, edge_index, edge_attr_out)

    @staticmethod
    def _apply_gat_layer_with_attention(
        conv: nn.Module,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ):
        signature = inspect.signature(conv.forward)
        kwargs = {}
        if edge_attr is not None and "edge_attr" in signature.parameters:
            kwargs["edge_attr"] = edge_attr
        if "return_attention_weights" in signature.parameters:
            kwargs["return_attention_weights"] = True
        result = conv(x, edge_index, **kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            node_out, attention_info = result
            if isinstance(attention_info, tuple) and len(attention_info) == 2:
                attn_edge_index, attn_weights = attention_info
            else:
                attn_edge_index, attn_weights = (edge_index, attention_info)
            return (node_out, attn_edge_index, attn_weights)
        return (result, edge_index, None)

    def explain_graph_payload(
        self,
        x_img: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        batch: torch.Tensor,
    ) -> dict:
        x_img = _ensure_node_feature_shape(x_img, self.graph_input_dim)
        x0 = self.graph_input_proj(x_img)
        x0 = self.graph_input_norm(x0)
        x0 = _make_activation(self.activation)(x0)
        x0 = self.graph_input_dropout(x0)
        edge_attr_prepared = (
            self._compute_enhanced_edge_attr(edge_attr, x0.device)
            if self.use_edge_attr
            else None
        )
        x1, attn_edge_index1, attn_weights1 = self._apply_gat_layer_with_attention(
            self.graph_conv1, x0, edge_index, edge_attr_prepared
        )
        x1 = self.graph_conv1_norm(x1)
        x1 = _make_activation(self.activation)(x1)
        x1 = self.graph_branch_dropout(x1)
        x2, attn_edge_index2, attn_weights2 = self._apply_gat_layer_with_attention(
            self.graph_conv2, x1, edge_index, edge_attr_prepared
        )
        x2 = self.graph_conv2_norm(x2)
        x2 = _make_activation(self.activation)(x2)
        x2 = self.graph_branch_dropout(x2)
        graph_embedding = global_mean_pool(x2, batch)
        base_edge_attr = (
            edge_attr[:, 0]
            if edge_attr is not None and edge_attr.dim() > 1
            else edge_attr
        )
        if attn_weights1 is not None:
            attn1 = (
                attn_weights1.mean(dim=1) if attn_weights1.dim() > 1 else attn_weights1
            )
        else:
            attn1 = None
        if attn_weights2 is not None:
            attn2 = (
                attn_weights2.mean(dim=1) if attn_weights2.dim() > 1 else attn_weights2
            )
        else:
            attn2 = None
        return {
            "graph_encoder_type": "gat",
            "edge_index": edge_index,
            "base_edge_attr": base_edge_attr,
            "effective_edge_weight": base_edge_attr,
            "node_embedding_l1": x1,
            "node_embedding_l2": x2,
            "attention_payload": {
                "layer1": {"edge_index": attn_edge_index1, "weights": attn1},
                "layer2": {"edge_index": attn_edge_index2, "weights": attn2},
                "lambda_attention": 0.5,
                "beta": 1.0,
                "gamma": 1.0,
            },
            "relation_payload": None,
            "family_edge_weight": None,
            "graph_embedding": graph_embedding,
        }


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(targets, self.alpha),
            torch.full_like(targets, 1 - self.alpha),
        )
        focal = alpha_t * (1 - pt).pow(self.gamma) * bce_loss
        return focal.mean()


class TTestFeatureSelector:
    def __init__(
        self,
        top_k: int,
        var_threshold: float,
        chunk_size: int,
        eps: float,
        device: str | None,
    ) -> None:
        self.top_k = int(top_k)
        self.var_threshold = float(var_threshold)
        self.chunk_size = int(chunk_size)
        self.eps = float(eps)
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.selected_indices: np.ndarray | None = None

    @torch.no_grad()
    def fit(self, x: np.ndarray, y: np.ndarray) -> "TTestFeatureSelector":
        labels = np.unique(y)
        if labels.size != 2:
            raise ValueError("Voxel selection requires exactly two classes")
        class0 = y == labels[0]
        class1 = y == labels[1]
        n0 = int(class0.sum())
        n1 = int(class1.sum())
        if n0 < 2 or n1 < 2:
            raise ValueError(
                "Voxel selection requires at least two samples in each class"
            )
        mask0 = torch.as_tensor(class0, device=self.device)
        mask1 = torch.as_tensor(class1, device=self.device)
        index_parts = []
        t_parts = []
        p_parts = []
        for start in range(0, x.shape[1], self.chunk_size):
            end = min(start + self.chunk_size, x.shape[1])
            chunk_np = np.ascontiguousarray(x[:, start:end], dtype=np.float32)
            chunk = torch.from_numpy(chunk_np).to(self.device)
            keep = chunk.var(dim=0, unbiased=False) > self.var_threshold
            if not bool(keep.any()):
                del chunk, chunk_np, keep
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            local = np.flatnonzero(keep.cpu().numpy())
            values = chunk[:, keep]
            x0 = values[mask0]
            x1 = values[mask1]
            mean0 = x0.mean(dim=0)
            mean1 = x1.mean(dim=0)
            var0 = x0.var(dim=0, unbiased=True)
            var1 = x1.var(dim=0, unbiased=True)
            a = var0 / float(n0)
            b = var1 / float(n1)
            t_stat = (mean0 - mean1) / torch.sqrt(torch.clamp(a + b, min=self.eps))
            df = (a + b) ** 2 / torch.clamp(
                a**2 / (n0 - 1) + b**2 / (n1 - 1), min=self.eps
            )
            abs_t = np.nan_to_num(
                np.abs(t_stat.cpu().numpy().astype(np.float64)),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            p_values = np.clip(
                np.nan_to_num(
                    2.0 * stdtr(df.cpu().numpy().astype(np.float64), -abs_t),
                    nan=1.0,
                    posinf=1.0,
                    neginf=1.0,
                ),
                0.0,
                1.0,
            )
            index_parts.append(local.astype(np.int64) + start)
            t_parts.append(abs_t.astype(np.float32))
            p_parts.append(p_values.astype(np.float32))
            del (
                chunk,
                chunk_np,
                keep,
                values,
                x0,
                x1,
                mean0,
                mean1,
                var0,
                var1,
                a,
                b,
                t_stat,
                df,
            )
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        if not index_parts:
            raise ValueError("No voxel remains after variance filtering")
        indices = np.concatenate(index_parts)
        t_scores = np.concatenate(t_parts)
        p_values = np.concatenate(p_parts)
        count = min(self.top_k, indices.size)
        order = np.lexsort((-t_scores, p_values))[:count]
        self.selected_indices = indices[order].astype(np.int64)
        gc.collect()
        return self


def find_nearest_nonzero_label(
    atlas: np.ndarray, coordinate: Tuple[int, int, int], max_distance: int = 50
) -> int:
    x, y, z = coordinate
    sx, sy, sz = atlas.shape
    for distance in range(1, max_distance + 1):
        x_min = max(0, x - distance)
        x_max = min(sx - 1, x + distance)
        y_min = max(0, y - distance)
        y_max = min(sy - 1, y + distance)
        z_min = max(0, z - distance)
        z_max = min(sz - 1, z + distance)
        for nx in range(x_min, x_max + 1):
            for ny in range(y_min, y_max + 1):
                for nz in range(z_min, z_max + 1):
                    value = atlas[nx, ny, nz]
                    if value > 0:
                        return int(value)
    return 0


def _spatial_features(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray,
    coords: np.ndarray,
    labels: np.ndarray,
) -> torch.Tensor:
    if src.size == 0:
        return torch.zeros((0, 4), dtype=torch.float)
    diffs = coords[src].astype(np.float32) - coords[dst].astype(np.float32)
    distances = np.linalg.norm(diffs, axis=1).astype(np.float32)
    sigma = max(float(np.median(distances)) if distances.size else 1.0, 1e-06)
    distance_norm = distances / sigma
    same_roi = (labels[src] == labels[dst]).astype(np.float32)
    base_kernel = np.exp(-(distances**2 / sigma**2)).astype(np.float32)
    values = np.stack(
        [weights.astype(np.float32), distance_norm, same_roi, base_kernel], axis=1
    )
    return torch.tensor(np.concatenate([values, values], axis=0), dtype=torch.float)


def build_adjacency_matrix(
    tabular: np.ndarray,
    feature_columns: List[str],
    voxel_coords: np.ndarray,
    voxel_labels: np.ndarray,
    corr_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    gm_columns = []
    for label in np.unique(voxel_labels):
        roi_name = ROI_MAPPING.get(int(label))
        column = f"Vgm{roi_name}" if roi_name else None
        if column and column in feature_columns:
            gm_columns.append(column)
    if not gm_columns:
        raise ValueError("No selected voxel ROI can be mapped to a Vgm feature column")
    indices = [feature_columns.index(column) for column in gm_columns]
    gm_values = tabular[:, indices]
    corr = np.atleast_2d(np.corrcoef(gm_values, rowvar=False))
    column_index = {column: index for index, column in enumerate(gm_columns)}
    voxel_column_indices = np.full(len(voxel_labels), -1, dtype=np.int32)
    for index, label in enumerate(voxel_labels):
        roi_name = ROI_MAPPING.get(int(label))
        column = f"Vgm{roi_name}" if roi_name else None
        if column in column_index:
            voxel_column_indices[index] = column_index[column]
    valid = np.where(voxel_column_indices >= 0)[0]
    if valid.size == 0:
        raise ValueError("No selected voxel can be mapped to a graph feature")
    cols = voxel_column_indices[valid]
    corr_sub = corr[np.ix_(cols, cols)]
    keep = np.abs(corr_sub) >= float(corr_threshold)
    np.fill_diagonal(keep, False)
    src_local, dst_local = np.where(np.triu(keep, k=1))
    if src_local.size == 0:
        return (
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0, 4), dtype=torch.float),
        )
    src = valid[src_local]
    dst = valid[dst_local]
    weights = corr_sub[src_local, dst_local].astype(np.float32)
    edge_index = np.vstack(
        [np.concatenate([src, dst]), np.concatenate([dst, src])]
    ).astype(np.int64)
    return (
        torch.tensor(edge_index, dtype=torch.long),
        _spatial_features(src, dst, weights, voxel_coords, voxel_labels),
    )


def expand_graph(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    batch_size: int,
    node_count: int,
    device: torch.device,
):
    batch = torch.arange(batch_size, device=device).repeat_interleave(node_count)
    expanded_index = edge_index.repeat(1, batch_size)
    expanded_attr = (
        edge_attr.repeat(batch_size, 1)
        if edge_attr.dim() > 1
        else edge_attr.repeat(batch_size)
    )
    offsets = torch.arange(0, batch_size * node_count, node_count, device=device)
    expanded_index = expanded_index + offsets.repeat_interleave(
        edge_index.size(1)
    ).view(1, -1)
    return (batch, expanded_index, expanded_attr)


@dataclass
class IGResult:
    samples: np.ndarray
    mean: np.ndarray
    std: np.ndarray


class IntegratedGradientsRunner:
    def __init__(self, n_steps: int = 64) -> None:
        self.n_steps = int(n_steps)

    def run_repeated(
        self,
        input_tensor: torch.Tensor,
        baseline: torch.Tensor,
        repeats: int,
        noise_std: float,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IGResult:
        samples = []
        total_repeats = int(repeats)
        for index in range(total_repeats):
            noise = torch.randn_like(input_tensor) * float(noise_std)
            noisy_input = input_tensor + noise
            attr = self.run_once(noisy_input, baseline, score_fn)
            samples.append(attr.detach().cpu().numpy())
            if progress_callback is not None:
                progress_callback(index + 1, total_repeats)
        stacked = np.stack(samples, axis=0)
        return IGResult(
            samples=stacked, mean=stacked.mean(axis=0), std=stacked.std(axis=0, ddof=1)
        )

    def run_once(
        self,
        input_tensor: torch.Tensor,
        baseline: torch.Tensor,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        alphas = torch.linspace(0.0, 1.0, self.n_steps, device=input_tensor.device)
        total_gradients = torch.zeros_like(input_tensor)
        delta = input_tensor - baseline
        for alpha in alphas:
            x = baseline + alpha * delta
            x.requires_grad_(True)
            score = score_fn(x)
            gradient = torch.autograd.grad(
                score, x, retain_graph=False, create_graph=False
            )[0]
            total_gradients = total_gradients + gradient
        avg_gradients = total_gradients / float(self.n_steps)
        return delta * avg_gradients


@dataclass
class SignificanceResult:
    mean_ig: np.ndarray
    std_ig: np.ndarray
    t_values: np.ndarray
    p_values: np.ndarray
    q_values: np.ndarray
    significant_mask: np.ndarray


def evaluate_significance(
    samples: np.ndarray, alpha: float = 0.05, min_abs_t: float = 2.0
) -> SignificanceResult:
    mean_ig = np.mean(samples, axis=0)
    std_ig = np.std(samples, axis=0, ddof=1)
    sample_count = max(samples.shape[0], 1)
    safe_std = np.where(std_ig <= 1e-12, 1e-12, std_ig)
    t_values = mean_ig / (safe_std / np.sqrt(sample_count))
    p_values = 2.0 * scipy_stats.t.sf(np.abs(t_values), df=max(sample_count - 1, 1))
    _, q_values, _, _ = multipletests(
        p_values.reshape(-1), alpha=float(alpha), method="fdr_bh"
    )
    q_values = q_values.reshape(p_values.shape)
    significant_mask = (q_values < float(alpha)) & (
        np.abs(t_values) >= float(min_abs_t)
    )
    return SignificanceResult(
        mean_ig=mean_ig,
        std_ig=std_ig,
        t_values=t_values,
        p_values=p_values,
        q_values=q_values,
        significant_mask=significant_mask,
    )


def attribution_alpha_denominator(attributions: np.ndarray) -> float:
    values = np.asarray(attributions, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0.0
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0.0
    return float(np.sum(np.abs(finite_values)))


def normalized_attribution_alpha(score_signed: float, denominator: float) -> float:
    denominator = float(denominator)
    if not np.isfinite(denominator) or denominator <= 1e-12:
        return 0.0
    score = float(score_signed)
    if not np.isfinite(score):
        return 0.0
    return float(max(-1.0, min(1.0, score / denominator)))


class LeidenClusterer:
    def __init__(
        self,
        distance_limit: float = 12.0,
        min_cluster_nodes: int = 3,
        resolution: float = 1.0,
        max_levels: int = 6,
        max_local_iterations: int = 24,
        granularity_value: int = 2,
    ) -> None:
        self.distance_limit = float(distance_limit)
        self.min_cluster_nodes = int(min_cluster_nodes)
        self.resolution = float(resolution)
        self.max_levels = int(max_levels)
        self.max_local_iterations = int(max_local_iterations)
        self.granularity_value = int(granularity_value)
        self._apply_granularity_parameters(self.granularity_value)

    def set_granularity(self, value: int) -> None:
        self.granularity_value = int(max(1, min(5, value)))
        self._apply_granularity_parameters(self.granularity_value)

    def _apply_granularity_parameters(self, value: int) -> None:
        resolution_map = {1: 1.55, 2: 1.15, 3: 0.9, 4: 0.68, 5: 0.5}
        self.resolution = float(resolution_map.get(int(value), 1.15))

    def cluster(
        self,
        node_items: Sequence[dict],
        edge_index: Optional[np.ndarray],
        edge_weight: Optional[np.ndarray],
    ) -> List[List[dict]]:
        nodes = list(node_items)
        if not nodes:
            return []
        if len(nodes) == 1:
            return [nodes]
        coords = np.asarray([node["coord"] for node in nodes], dtype=np.float64)
        scores = np.asarray(
            [float(node.get("score_abs", 0.0)) for node in nodes], dtype=np.float64
        )
        node_ids = np.asarray(
            [int(node["node_index"]) for node in nodes], dtype=np.int64
        )
        index_map = {int(node_id): idx for idx, node_id in enumerate(node_ids)}
        adjacency = self._build_family_adjacency(index_map, edge_index, edge_weight)
        labels = self._run_leiden_style(adjacency, coords, scores)
        clusters = self._labels_to_clusters(labels, nodes)
        return clusters

    def _build_family_adjacency(
        self,
        index_map: Dict[int, int],
        edge_index: Optional[np.ndarray],
        edge_weight: Optional[np.ndarray],
    ) -> np.ndarray:
        n_nodes = len(index_map)
        adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        if edge_index is None or edge_weight is None:
            return adjacency
        edge_index = np.asarray(edge_index, dtype=np.int64)
        edge_weight = np.asarray(edge_weight, dtype=np.float64).reshape(-1)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            return adjacency
        for edge_id, (src, dst) in enumerate(edge_index.T):
            i = index_map.get(int(src))
            j = index_map.get(int(dst))
            if i is None or j is None or i == j:
                continue
            w = (
                float(max(edge_weight[edge_id], 0.0))
                if edge_id < edge_weight.size
                else 0.0
            )
            if w <= 0.0:
                continue
            adjacency[i, j] += w
            adjacency[j, i] += w
        np.fill_diagonal(adjacency, 0.0)
        return adjacency

    def _run_leiden_style(
        self, adjacency: np.ndarray, coords: np.ndarray, scores: np.ndarray
    ) -> np.ndarray:
        n_nodes = adjacency.shape[0]
        labels = np.arange(n_nodes, dtype=np.int64)
        if not np.any(adjacency > 0):
            return labels
        degree = adjacency.sum(axis=1)
        total_weight = max(float(degree.sum() / 2.0), 1e-08)
        for _ in range(self.max_local_iterations):
            moved = False
            order = np.argsort(-scores)
            for node in order:
                current = int(labels[node])
                neighbors = np.where(adjacency[node] > 0)[0].tolist()
                candidate_labels = {int(labels[idx]) for idx in neighbors}
                candidate_labels.add(current)
                best_label = current
                best_gain = 0.0
                for candidate in candidate_labels:
                    if candidate != current and (
                        not self._is_move_allowed(node, candidate, labels, coords)
                    ):
                        continue
                    gain = self._modularity_gain(
                        node, candidate, labels, adjacency, degree, total_weight
                    )
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_label = candidate
                if best_label != current:
                    labels[node] = best_label
                    moved = True
            labels = self._compress_labels(labels)
            if not moved:
                break
        return self._refine(labels, adjacency, coords)

    def _modularity_gain(
        self,
        node: int,
        candidate: int,
        labels: np.ndarray,
        adjacency: np.ndarray,
        degree: np.ndarray,
        total_weight: float,
    ) -> float:
        candidate_mask = labels == candidate
        if candidate_mask[node]:
            candidate_mask = candidate_mask.copy()
            candidate_mask[node] = False
        weight_to_comm = float(adjacency[node, candidate_mask].sum())
        candidate_degree = float(degree[candidate_mask].sum())
        return weight_to_comm - self.resolution * degree[node] * candidate_degree / max(
            2.0 * total_weight, 1e-08
        )

    def _is_move_allowed(
        self, node: int, candidate: int, labels: np.ndarray, coords: np.ndarray
    ) -> bool:
        member_indices = np.where(labels == candidate)[0]
        if member_indices.size == 0:
            return True
        node_coord = coords[node]
        distances = np.linalg.norm(coords[member_indices] - node_coord[None, :], axis=1)
        return bool(np.any(distances <= max(self.distance_limit, 1.0)))

    def _refine(
        self, labels: np.ndarray, adjacency: np.ndarray, coords: np.ndarray
    ) -> np.ndarray:
        refined = labels.copy()
        next_label = int(refined.max()) + 1
        for label in np.unique(labels):
            members = np.where(labels == label)[0]
            if members.size <= 1:
                continue
            components = self._find_components(
                adjacency[np.ix_(members, members)], coords[members]
            )
            if len(components) <= 1:
                continue
            for component in components[1:]:
                refined[members[np.asarray(component, dtype=np.int64)]] = next_label
                next_label += 1
        return self._compress_labels(refined)

    def _find_components(
        self, sub_adjacency: np.ndarray, sub_coords: np.ndarray
    ) -> List[List[int]]:
        visited = np.zeros(sub_adjacency.shape[0], dtype=bool)
        components: List[List[int]] = []
        for start in range(sub_adjacency.shape[0]):
            if visited[start]:
                continue
            stack = [start]
            component: List[int] = []
            visited[start] = True
            while stack:
                node = stack.pop()
                component.append(node)
                neighbors = np.where(sub_adjacency[node] > 0)[0].tolist()
                for neighbor in neighbors:
                    if visited[neighbor]:
                        continue
                    if np.linalg.norm(sub_coords[node] - sub_coords[neighbor]) > max(
                        self.distance_limit * 1.2, 1.0
                    ):
                        continue
                    visited[neighbor] = True
                    stack.append(neighbor)
            components.append(component)
        return components

    @staticmethod
    def _compress_labels(labels: np.ndarray) -> np.ndarray:
        unique = np.unique(labels)
        mapping = {int(label): idx for idx, label in enumerate(unique.tolist())}
        return np.asarray([mapping[int(label)] for label in labels], dtype=np.int64)

    def _labels_to_clusters(
        self, labels: np.ndarray, nodes: Sequence[dict]
    ) -> List[List[dict]]:
        groups: List[List[dict]] = []
        for label in np.unique(labels):
            cluster = [nodes[idx] for idx in np.where(labels == label)[0].tolist()]
            if len(cluster) < self.min_cluster_nodes:
                continue
            groups.append(
                sorted(
                    cluster,
                    key=lambda item: float(item.get("score_abs", 0.0)),
                    reverse=True,
                )
            )
        groups.sort(
            key=lambda cluster: float(
                np.mean([item.get("score_abs", 0.0) for item in cluster])
            ),
            reverse=True,
        )
        return groups


class ConstellationClusterBuilder:
    def __init__(self) -> None:
        self.node_items: List[dict] = []
        self.distance_limit = 12.0
        self.min_cluster_nodes = 5
        self.granularity_value = 2
        self.edge_index: Optional[np.ndarray] = None
        self.family_edge_weight: Optional[np.ndarray] = None
        self.roi_label_map: dict[int, str] = {}
        self._clusterer = LeidenClusterer(
            distance_limit=self.distance_limit,
            min_cluster_nodes=self.min_cluster_nodes,
            granularity_value=self.granularity_value,
        )
        self._clusters_cache: Optional[List[List[dict]]] = None
        self._raw_payload: Dict[str, object] = {}
        self._cluster_edge_lookup_cache: Optional[Dict[Tuple[int, int], float]] = None
        self._cluster_records_cache: Optional[List[dict]] = None
        self._cluster_records_subject = ""

    @staticmethod
    def _normalize_roi_label_map(roi_label_map: object) -> dict[int, str]:
        normalized: dict[int, str] = {}
        if isinstance(roi_label_map, dict):
            labels = roi_label_map.get("labels")
            if isinstance(labels, list):
                for item in labels:
                    if not isinstance(item, dict):
                        continue
                    try:
                        roi_id = int(item.get("roi_id"))
                    except Exception:
                        continue
                    roi_name = item.get("roi_name")
                    if roi_name not in {None, ""}:
                        normalized[roi_id] = str(roi_name)
                return normalized
            for key, value in roi_label_map.items():
                if isinstance(value, dict):
                    roi_value = value.get("roi_id", key)
                    roi_name = (
                        value.get("roi_name") or value.get("label") or value.get("name")
                    )
                else:
                    roi_value = key
                    roi_name = value
                try:
                    roi_id = int(roi_value)
                except Exception:
                    continue
                if roi_name not in {None, ""}:
                    normalized[roi_id] = str(roi_name)
        elif isinstance(roi_label_map, list):
            for item in roi_label_map:
                if not isinstance(item, dict):
                    continue
                try:
                    roi_id = int(item.get("roi_id"))
                except Exception:
                    continue
                roi_name = item.get("roi_name") or item.get("label") or item.get("name")
                if roi_name not in {None, ""}:
                    normalized[roi_id] = str(roi_name)
        return normalized

    @staticmethod
    def _to_numpy(value, dtype=None):
        if value is None:
            return None
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    def configure(
        self, explain_graph_payload: Optional[dict], roi_label_map: dict
    ) -> None:
        payload = explain_graph_payload or {}
        edge_index = self._to_numpy(payload.get("edge_index"), dtype=np.int64)
        if (
            edge_index is not None
            and edge_index.ndim == 2
            and (edge_index.shape[0] != 2)
            and (edge_index.shape[1] == 2)
        ):
            edge_index = edge_index.T
        self.edge_index = edge_index
        self.family_edge_weight = None
        self.roi_label_map = self._normalize_roi_label_map(roi_label_map)
        self._raw_payload = {
            "base_edge_attr": self._to_numpy(
                payload.get("base_edge_attr"), dtype=np.float32
            ),
            "attention_payload": payload.get("attention_payload") or {},
            "relation_payload": payload.get("relation_payload") or {},
        }
        self._clusters_cache = None
        self._cluster_edge_lookup_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ""

    def set_distance_limit(self, value: float) -> None:
        self.distance_limit = float(value)
        self._clusterer.distance_limit = self.distance_limit
        self._clusters_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ""

    def set_min_cluster_nodes(self, value: int) -> None:
        self.min_cluster_nodes = int(value)
        self._clusterer.min_cluster_nodes = int(value)
        self._clusters_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ""

    def set_granularity(self, value: int) -> None:
        self.granularity_value = int(max(1, min(5, value)))
        self._clusterer.set_granularity(self.granularity_value)
        self._clusters_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ""

    def update_nodes(self, node_items: Iterable[dict]) -> None:
        self.node_items = list(node_items)
        self.family_edge_weight = self._compute_family_edge_weight()
        self._clusters_cache = None
        self._cluster_edge_lookup_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ""

    def _score_lookup(self) -> Dict[int, float]:
        return {
            int(item["node_index"]): float(item.get("score_signed", 0.0))
            for item in self.node_items
        }

    def _attention_lookup(self, layer_payload: dict) -> Dict[Tuple[int, int], float]:
        edge_index = self._to_numpy(layer_payload.get("edge_index"), dtype=np.int64)
        weights = self._to_numpy(layer_payload.get("weights"), dtype=np.float32)
        lookup: Dict[Tuple[int, int], float] = {}
        if edge_index is None or weights is None:
            return lookup
        if (
            edge_index.ndim == 2
            and edge_index.shape[0] != 2
            and (edge_index.shape[1] == 2)
        ):
            edge_index = edge_index.T
        for edge_id, (src, dst) in enumerate(edge_index.T):
            if edge_id >= len(weights):
                break
            lookup[int(src), int(dst)] = float(abs(weights[edge_id]))
        return lookup

    @staticmethod
    def _lookup_edge_scalar(
        lookup: Dict[Tuple[int, int], float], src: int, dst: int
    ) -> float:
        if (src, dst) in lookup:
            return float(lookup[src, dst])
        if (dst, src) in lookup:
            return float(lookup[dst, src])
        return 0.0

    def _compute_family_edge_weight(self) -> Optional[np.ndarray]:
        if self.edge_index is None or not self.node_items:
            return None
        payload = dict(self._raw_payload)
        base_edge_attr = payload.get("base_edge_attr")
        if base_edge_attr is not None:
            base_edge_attr = np.asarray(base_edge_attr, dtype=np.float32).reshape(-1)
        edge_index = np.asarray(self.edge_index, dtype=np.int64)
        score_lookup = self._score_lookup()
        weights = np.zeros(edge_index.shape[1], dtype=np.float32)
        attention_payload = payload.get("attention_payload") or {}
        lambda_attention = float(attention_payload.get("lambda_attention", 0.5))
        beta = float(attention_payload.get("beta", 1.0))
        gamma = float(attention_payload.get("gamma", 1.0))
        attn1 = self._attention_lookup(attention_payload.get("layer1") or {})
        attn2 = self._attention_lookup(attention_payload.get("layer2") or {})
        for edge_id, (src, dst) in enumerate(edge_index.T):
            src_i = int(src)
            dst_i = int(dst)
            base_value = (
                abs(float(base_edge_attr[edge_id]))
                if base_edge_attr is not None and edge_id < base_edge_attr.size
                else 1.0
            )
            a1 = self._lookup_edge_scalar(attn1, src_i, dst_i)
            a2 = self._lookup_edge_scalar(attn2, src_i, dst_i)
            attention_value = (
                lambda_attention * a1 + (1.0 - lambda_attention) * a2
                if a1 > 0.0 and a2 > 0.0
                else max(a1, a2)
            )
            score_term = np.sqrt(
                abs(score_lookup.get(src_i, 0.0) * score_lookup.get(dst_i, 0.0))
            )
            weights[edge_id] = float(
                abs(base_value) ** beta
                * max(attention_value, 0.0) ** gamma
                * score_term
            )
        return weights

    def _cluster_edge_lookup(self) -> Dict[Tuple[int, int], float]:
        if self._cluster_edge_lookup_cache is not None:
            return self._cluster_edge_lookup_cache
        lookup: Dict[Tuple[int, int], float] = {}
        if self.edge_index is None or self.family_edge_weight is None:
            self._cluster_edge_lookup_cache = lookup
            return lookup
        for edge_id, (src, dst) in enumerate(np.asarray(self.edge_index).T):
            if edge_id >= len(self.family_edge_weight):
                continue
            src_i = int(src)
            dst_i = int(dst)
            weight = float(self.family_edge_weight[edge_id])
            if weight <= 0.0:
                continue
            lookup[src_i, dst_i] = weight
            if (dst_i, src_i) not in lookup:
                lookup[dst_i, src_i] = weight
        self._cluster_edge_lookup_cache = lookup
        return lookup

    def _get_clusters(self) -> List[List[dict]]:
        if self._clusters_cache is None:
            self._clusters_cache = self._clusterer.cluster(
                self.node_items, self.edge_index, self.family_edge_weight
            )
        return self._clusters_cache

    @staticmethod
    def _top_rois(cluster: List[dict]) -> List[int]:
        roi_ids = [int(item.get("roi_id", 0)) for item in cluster]
        ordered = sorted(set(roi_ids), key=roi_ids.count, reverse=True)
        return [int(value) for value in ordered[:3]]

    def _resolve_roi_name(self, roi_value: object) -> str:
        try:
            roi_id = int(roi_value)
        except Exception:
            return str(roi_value) if roi_value not in {None, ""} else "n/a"
        return str(self.roi_label_map.get(roi_id, roi_id))

    def build_cluster_records(self, subject: Optional[str] = None) -> List[dict]:
        subject_text = str(subject) if subject is not None else ""
        if (
            self._cluster_records_cache is not None
            and subject_text == self._cluster_records_subject
        ):
            return [dict(record) for record in self._cluster_records_cache]
        clusters = self._get_clusters()
        edge_lookup = self._cluster_edge_lookup()
        undirected_edges: List[Tuple[int, int, float]] = []
        seen = set()
        for (src, dst), family_weight in edge_lookup.items():
            key = tuple(sorted((int(src), int(dst))))
            if key[0] == key[1] or key in seen:
                continue
            seen.add(key)
            undirected_edges.append((key[0], key[1], float(family_weight)))
        cluster_index_by_node: Dict[int, int] = {}
        for index, cluster in enumerate(clusters, start=1):
            for item in cluster:
                cluster_index_by_node[int(item["node_index"])] = index
        cluster_edges_by_index: Dict[int, List[dict]] = {
            index: [] for index in range(1, len(clusters) + 1)
        }
        for src, dst, family_weight in undirected_edges:
            src_cluster = cluster_index_by_node.get(src)
            dst_cluster = cluster_index_by_node.get(dst)
            if src_cluster is None or src_cluster != dst_cluster:
                continue
            cluster_edges_by_index[src_cluster].append(
                {"src": src, "dst": dst, "family_weight": family_weight}
            )
        records: List[dict] = []
        for index, cluster in enumerate(clusters, start=1):
            cluster_edges = cluster_edges_by_index.get(index, [])
            scores_abs = [float(item.get("score_abs", 0.0)) for item in cluster]
            scores_signed = [float(item.get("score_signed", 0.0)) for item in cluster]
            scores_alpha = [float(item.get("score_alpha", 0.0)) for item in cluster]
            roi_ids = [int(item.get("roi_id", 0)) for item in cluster]
            dominant_roi = max(set(roi_ids), key=roi_ids.count) if roi_ids else 0
            top_rois = self._top_rois(cluster)
            coords = np.asarray(
                [
                    item.get("gm_coord", item.get("coord", [0.0, 0.0, 0.0]))
                    for item in cluster
                ],
                dtype=np.float32,
            )
            records.append(
                {
                    "subject": subject_text,
                    "cluster_index": index,
                    "node_count": len(cluster),
                    "nodes": [dict(item) for item in cluster],
                    "edges": cluster_edges,
                    "family_density": float(
                        len(cluster_edges)
                        / max(len(cluster) * max(len(cluster) - 1, 1) / 2.0, 1.0)
                    ),
                    "dominant_roi_id": dominant_roi,
                    "dominant_roi_name": self._resolve_roi_name(dominant_roi),
                    "top_rois": top_rois,
                    "top_roi_names": [
                        self._resolve_roi_name(roi_id) for roi_id in top_rois
                    ],
                    "mean_signed_score": float(np.mean(scores_signed))
                    if scores_signed
                    else 0.0,
                    "score_signed_sum": float(np.sum(scores_signed))
                    if scores_signed
                    else 0.0,
                    "score_alpha": float(np.sum(scores_alpha)) if scores_alpha else 0.0,
                    "mean_abs_score": float(np.mean(scores_abs)) if scores_abs else 0.0,
                    "peak_abs_score": float(max(scores_abs)) if scores_abs else 0.0,
                    "center": [float(value) for value in np.mean(coords, axis=0)],
                }
            )
        self._cluster_records_cache = [dict(record) for record in records]
        self._cluster_records_subject = subject_text
        return [dict(record) for record in records]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return (
            float(default)
            if value is None or (isinstance(value, str) and (not value.strip()))
            else float(value)
        )
    except Exception:
        return float(default)


def extract_feature_row(record: Mapping[str, Any]) -> dict[str, float]:
    nodes = (
        [item for item in record.get("nodes", []) if isinstance(item, dict)]
        if isinstance(record.get("nodes"), list)
        else []
    )
    edges = (
        [item for item in record.get("edges", []) if isinstance(item, dict)]
        if isinstance(record.get("edges"), list)
        else []
    )
    node_count = safe_float(record.get("node_count"), float(len(nodes)))
    if "family_density" in record:
        family_density = safe_float(record.get("family_density"))
    else:
        denominator = max(node_count * max(node_count - 1.0, 1.0) / 2.0, 1.0)
        family_density = float(len(edges)) / denominator
    mean_abs = (
        safe_float(record.get("mean_abs_score"))
        if "mean_abs_score" in record
        else float(np.mean([safe_float(node.get("score_abs")) for node in nodes]))
        if nodes
        else 0.0
    )
    mean_signed = (
        safe_float(record.get("mean_signed_score"))
        if "mean_signed_score" in record
        else float(np.mean([safe_float(node.get("score_signed")) for node in nodes]))
        if nodes
        else 0.0
    )
    mean_edge = (
        float(np.mean([safe_float(edge.get("family_weight")) for edge in edges]))
        if edges
        else 0.0
    )
    center = record.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 3:
        center_values = tuple((safe_float(center[index]) for index in range(3)))
    else:
        coords = [
            node.get("coord")
            for node in nodes
            if isinstance(node.get("coord"), (list, tuple))
            and len(node.get("coord")) >= 3
        ]
        center_values = (
            tuple(np.asarray(coords, dtype=float).mean(axis=0).tolist())
            if coords
            else (0.0, 0.0, 0.0)
        )
    return {
        "node_count": node_count,
        "family_density": family_density,
        "mean_abs_score": mean_abs,
        "sign_balance": mean_signed / max(abs(mean_abs), 1e-06),
        "mean_edge_weight": mean_edge,
        "center_x": float(center_values[0]),
        "center_y": float(center_values[1]),
        "center_z": float(center_values[2]),
    }


MODEL_KEY = "gat_1024"
COMBO_KEY = "agg_4__dist_inf"
SEED = 512
CLUSTER_SEED = 42
TOP_K = 1024
VAR_THRESHOLD = 0.05
CORR_THRESHOLD = 0.3
VOXEL_CHUNK_SIZE = 100_000
VOLUME_SHAPE = (169, 205, 169)
EPOCHS = 14
SCHEDULE_EPOCHS = 200
BATCH_SIZE = 8
THRESHOLD = 0.37
CLUSTER_THRESHOLD = 0.5
IG_REPEATS = 64
IG_STEPS = 64
IG_SIGMA = 0.03
MIN_CLUSTER_NODES = 5
GNN_PARAMETERS = {
    "graph_encoder_type": "gat",
    "experiment_name": "gat_roi_dist_topk1024",
    "graph_input_dim": 1,
    "graph_hidden_dim": 32,
    "graph_heads": 2,
    "graph_output_dim": 32,
    "tab_hidden_dims": (64,),
    "tab_output_dim": 64,
    "gate_hidden_dim": 32,
    "classifier_hidden_dim": 16,
    "dropout_tab": 0.2,
    "dropout_graph": 0.1,
    "dropout_cls": 0.1,
    "activation": "elu",
    "cross_gate_scale_init": 0.5,
    "fusion_type": "concat_mlp",
    "fusion_mlp_hidden_dims": (64, 32),
    "use_spatial_edge_enhancement": True,
    "spatial_edge_mode": "roi_multiply_dist",
    "spatial_lambda_max": 0.3,
    "spatial_lambda_init": 0.05,
    "spatial_gate_hidden_dims": (8,),
    "spatial_gate_use_layernorm": False,
}
CLUSTER_PARAMETERS = {"C": 1.0, "kernel": "linear"}
SUBJECT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
LABELS = {"0": 0, "0.0": 0, "smci": 0, "1": 1, "1.0": 1, "pmci": 1}


@dataclass
class FittedClassifier:
    model: EqualDualGatedGraphClassifier
    tab_scaler: StandardScaler
    voxel_scaler: StandardScaler
    coords: np.ndarray
    roi_ids: np.ndarray
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    device: torch.device


def get_device(value: str) -> torch.device:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if value == "auto"
        else torch.device(value)
    )
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Use auto, cpu, cuda, or a CUDA device index.")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device is unavailable: {device}")
    return device


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def read_cases(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_excel(path, dtype={"subject": str})
    missing = set(("subject", *FEATURE_COLUMNS)) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {', '.join(sorted(missing))}"
        )
    if frame.empty:
        raise ValueError(f"{path.name} must contain at least one sample.")
    subjects = frame["subject"].fillna("").str.strip().tolist()
    if len(set(subjects)) != len(subjects) or not all(
        SUBJECT_PATTERN.fullmatch(s) for s in subjects
    ):
        raise ValueError("Subject IDs must be unique and match their NIfTI filenames.")
    return frame, subjects


def get_features(frame: pd.DataFrame) -> np.ndarray:
    data = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Morphometry and demographic features must be finite numbers.")
    return data


def get_labels(frame: pd.DataFrame) -> np.ndarray:
    if "label" not in frame:
        raise ValueError("Training workbook must include a label column.")
    labels = frame["label"].astype(str).str.strip().str.lower().map(LABELS)
    if (
        labels.isna().any()
        or min(Counter(labels).get(0, 0), Counter(labels).get(1, 0)) < 2
    ):
        raise ValueError(
            "Provide at least two sMCI and two pMCI samples with labels 0/1 or sMCI/pMCI."
        )
    return labels.to_numpy(dtype=np.float32)


def find_volumes(directory: Path, subjects: list[str]) -> list[Path]:
    paths = []
    for subject in subjects:
        matches = [directory / (subject + suffix) for suffix in (".nii", ".nii.gz")]
        existing = [path for path in matches if path.is_file()]
        if len(existing) != 1:
            raise ValueError(
                f"Expected one gray-matter NIfTI for {subject} in {directory}."
            )
        paths.append(existing[0])
    return paths


def read_volume(path: Path) -> np.ndarray:
    image = nib.load(str(path))
    if image.shape != VOLUME_SHAPE:
        raise ValueError(
            f"{path.name} has shape {image.shape}, expected {VOLUME_SHAPE}."
        )
    matrix = image.get_fdata(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path.name} contains non-finite values.")
    return matrix


def prepare_voxels(
    paths: list[Path],
    labels: np.ndarray,
    atlas_path: Path,
    scratch: Path,
    device: torch.device,
):
    atlas = read_volume(atlas_path)
    with tempfile.TemporaryDirectory(prefix="voxels-", dir=scratch) as directory:
        matrix = np.memmap(
            Path(directory) / "volumes.dat",
            mode="w+",
            dtype=np.float32,
            shape=(len(paths), math.prod(VOLUME_SHAPE)),
        )
        try:
            for row, path in enumerate(paths):
                matrix[row] = read_volume(path).reshape(-1)
            selector = TTestFeatureSelector(
                TOP_K, VAR_THRESHOLD, VOXEL_CHUNK_SIZE, 1e-12, str(device)
            )
            selector.fit(matrix, labels)
            indices = selector.selected_indices
            if indices is None or indices.size != TOP_K:
                raise ValueError(
                    f"The variance filter must retain at least {TOP_K} candidate voxels."
                )
            indices = np.sort(indices)
            image_features = np.asarray(matrix[:, indices], dtype=np.float32).copy()
        finally:
            matrix._mmap.close()
    coords = np.column_stack(np.unravel_index(indices, VOLUME_SHAPE)).astype(np.int32)
    roi_ids = atlas[tuple(coords.T)].astype(np.int32)
    for index in np.flatnonzero(roi_ids == 0):
        roi_ids[index] = find_nearest_nonzero_label(
            atlas, tuple(map(int, coords[index]))
        )
    if np.any(roi_ids == 0):
        raise ValueError("Some selected voxels could not be assigned an atlas ROI.")
    return image_features, coords, roi_ids


def fit_classifier(
    features: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    roi_ids: np.ndarray,
    device: torch.device,
) -> FittedClassifier:
    set_seed(SEED)
    tab_scaler, voxel_scaler = StandardScaler(), StandardScaler()
    tabular = tab_scaler.fit_transform(features).astype(np.float32)
    voxels = voxel_scaler.fit_transform(images).astype(np.float32)
    edge_index, edge_attr = build_adjacency_matrix(
        tabular, list(FEATURE_COLUMNS), coords, roi_ids, CORR_THRESHOLD
    )
    edge_index, edge_attr = edge_index.to(device), edge_attr.to(device)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(voxels), torch.from_numpy(tabular), torch.from_numpy(labels)
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = EqualDualGatedGraphClassifier(len(FEATURE_COLUMNS), **GNN_PARAMETERS).to(
        device
    )
    tab_parameters, graph_parameters = [], []
    for name, parameter in model.named_parameters():
        (
            tab_parameters if name.startswith("tab_encoder.") else graph_parameters
        ).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": tab_parameters, "lr": 0.001},
            {"params": graph_parameters, "lr": 0.0005},
        ],
        weight_decay=1e-5,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SCHEDULE_EPOCHS, eta_min=1e-6
    )
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    model.train()
    for _ in range(EPOCHS):
        for image, tabular, label in loader:
            optimizer.zero_grad(set_to_none=True)
            batch, indices, attributes = expand_graph(
                edge_index, edge_attr, image.shape[0], len(coords), device
            )
            logits, _, _ = model(
                image.to(device).reshape(-1, 1),
                tabular.to(device),
                indices,
                attributes,
                batch,
            )
            loss = criterion(logits.reshape(-1, 1), label.to(device).reshape(-1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
    model.eval().requires_grad_(False)
    return FittedClassifier(
        model, tab_scaler, voxel_scaler, coords, roi_ids, edge_index, edge_attr, device
    )


def case_output(
    bundle: FittedClassifier, tab_row: np.ndarray, image_row: np.ndarray, subject: str
):
    tab = torch.as_tensor(
        bundle.tab_scaler.transform(tab_row[None, :]),
        dtype=torch.float32,
        device=bundle.device,
    )
    voxels = torch.as_tensor(
        bundle.voxel_scaler.transform(image_row[None, :]).reshape(-1, 1),
        dtype=torch.float32,
        device=bundle.device,
    )
    batch = torch.zeros(len(bundle.coords), dtype=torch.long, device=bundle.device)

    def score(values: torch.Tensor) -> torch.Tensor:
        logits, _, _ = bundle.model(
            values, tab, bundle.edge_index, bundle.edge_attr, batch
        )
        return torch.sigmoid(logits.squeeze())

    with torch.no_grad():
        probability = float(score(voxels).item())
        payload = bundle.model.explain_graph_payload(
            voxels, bundle.edge_index, bundle.edge_attr, batch
        )
    runner = IntegratedGradientsRunner(IG_STEPS)
    result = runner.run_repeated(
        voxels, torch.zeros_like(voxels), IG_REPEATS, IG_SIGMA, score
    )
    stats = evaluate_significance(result.samples.squeeze(-1))
    denominator = attribution_alpha_denominator(stats.mean_ig)
    nodes = []
    for index in np.flatnonzero(stats.significant_mask):
        score_value = float(stats.mean_ig[index])
        nodes.append(
            {
                "node_index": int(index),
                "coord": bundle.coords[index].tolist(),
                "roi_id": int(bundle.roi_ids[index]),
                "score_signed": score_value,
                "score_abs": abs(score_value),
                "score_alpha": normalized_attribution_alpha(score_value, denominator),
            }
        )
    nodes.sort(key=lambda node: node["score_abs"], reverse=True)
    builder = ConstellationClusterBuilder()
    builder.configure(payload, ROI_MAPPING)
    builder.update_nodes(nodes)
    builder.set_granularity(4)
    builder.set_distance_limit(math.inf)
    builder.set_min_cluster_nodes(MIN_CLUSTER_NODES)
    records = [
        record
        for record in builder.build_cluster_records(subject)
        if record["node_count"] >= MIN_CLUSTER_NODES
    ]
    return probability, records


def cluster_vector(record: dict) -> list[float]:
    features = extract_feature_row(record)
    return [features[name] for name in FEATURE_NAMES]


def fit_clusters(
    bundle: FittedClassifier,
    features: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    subjects: list[str],
):
    set_seed(CLUSTER_SEED)
    samples, outcomes = [], []
    for subject, tab, voxels, label in zip(
        subjects, features, images, labels, strict=True
    ):
        _, records = case_output(bundle, tab, voxels, subject)
        samples.extend(cluster_vector(record) for record in records)
        outcomes.extend([int(label)] * len(records))
    if set(outcomes) != {0, 1}:
        raise ValueError(
            "The selected constellation definition must yield training clusters from both classes."
        )
    estimator = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    probability=True,
                    class_weight="balanced",
                    random_state=CLUSTER_SEED,
                    **CLUSTER_PARAMETERS,
                ),
            ),
        ]
    )
    return estimator.fit(np.asarray(samples, dtype=float), outcomes)


def save_json(path: Path, content: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def roi_side(name: str) -> str:
    return {"l": "left", "r": "right", "b": "bilateral"}.get(name[:1], "unknown")


def save_models(
    root: Path, bundle: FittedClassifier, estimator: Pipeline, atlas: Path
) -> None:
    model_dir = root / "classifier" / MODEL_KEY
    cluster_dir = root / "cluster_similarity" / MODEL_KEY / COMBO_KEY
    model_dir.mkdir(parents=True)
    cluster_dir.mkdir(parents=True)
    torch.save(
        {
            name: value.detach().cpu()
            for name, value in bundle.model.state_dict().items()
        },
        model_dir / "best_model.pt",
    )
    torch.save(bundle.edge_index.cpu(), model_dir / "edge_index.pt")
    torch.save(bundle.edge_attr.cpu(), model_dir / "edge_attr.pt")
    np.save(model_dir / "node_coords.npy", bundle.coords.astype(np.int16))
    np.save(model_dir / "node_roi_ids.npy", bundle.roi_ids.astype(np.int16))
    for name, scaler in (
        ("tab_scaler", bundle.tab_scaler),
        ("voxel_scaler", bundle.voxel_scaler),
    ):
        with (model_dir / f"{name}.pkl").open("xb") as handle:
            pickle.dump(scaler, handle)
    shutil.copy2(atlas, model_dir / "rlpba40.nii")
    save_json(
        model_dir / "model_config.json",
        {
            **GNN_PARAMETERS,
            "expected_nii_shape": VOLUME_SHAPE,
            "num_tab_features": len(FEATURE_COLUMNS),
        },
    )
    save_json(
        model_dir / "feature_columns.json", {"feature_columns": list(FEATURE_COLUMNS)}
    )
    save_json(model_dir / "decision_threshold.json", {"threshold": THRESHOLD})
    roi_names = {name: key for key, name in ROI_MAPPING.items()}
    entries = []
    for name in FEATURE_COLUMNS:
        tissue = {"Vgm": "gray_matter", "Vwm": "white_matter"}.get(name[:3], "tabular")
        roi = name[3:] if tissue != "tabular" else None
        entries.append(
            {
                "feature_name": name,
                "source_stream": "tabular",
                "tissue_type": tissue,
                "roi_id": roi_names.get(roi),
                "roi_name": roi,
                "side": roi_side(roi or ""),
            }
        )
    save_json(
        model_dir / "roi_feature_map.json",
        {"version": "v1.7.2", "feature_count": len(entries), "features": entries},
    )
    save_json(
        model_dir / "roi_label_map.json",
        {
            "version": "v1.7.2",
            "labels": [
                {"roi_id": key, "roi_name": name, "side": roi_side(name)}
                for key, name in ROI_MAPPING.items()
            ],
        },
    )
    metadata = {
        "model_key": MODEL_KEY,
        "combo_key": COMBO_KEY,
        "selected_model_family": "svm",
        "selected_family_variant": "svm_linear",
        "selected_hyperparameters": CLUSTER_PARAMETERS,
        "preprocessing": {"scaler": "standard"},
        "feature_names": list(FEATURE_NAMES),
        "positive_label": "1",
        "negative_label": "0",
        "classification_threshold": CLUSTER_THRESHOLD,
    }
    joblib.dump(
        {"estimator": estimator, **metadata}, cluster_dir / "selected_model.joblib"
    )
    save_json(cluster_dir / "selected_model_meta.json", metadata)
    save_json(cluster_dir / "feature_spec.json", {"feature_names": list(FEATURE_NAMES)})
    save_json(cluster_dir / "evaluation.json", {})


def load_models(root: Path, device: torch.device):
    model_dir = root / "classifier" / MODEL_KEY
    config = read_json(model_dir / "model_config.json")
    model_features = read_json(model_dir / "feature_columns.json")["feature_columns"]
    if (
        tuple(model_features) != FEATURE_COLUMNS
        or tuple(config["expected_nii_shape"]) != VOLUME_SHAPE
    ):
        raise ValueError("The model bundle has a different input layout.")
    parameters = {name: config[name] for name in GNN_PARAMETERS}
    model = EqualDualGatedGraphClassifier(len(FEATURE_COLUMNS), **parameters).to(device)
    model.load_state_dict(
        torch.load(model_dir / "best_model.pt", weights_only=True, map_location=device)
    )
    model.eval().requires_grad_(False)
    with (model_dir / "tab_scaler.pkl").open("rb") as handle:
        tab_scaler = pickle.load(handle)
    with (model_dir / "voxel_scaler.pkl").open("rb") as handle:
        voxel_scaler = pickle.load(handle)
    bundle = FittedClassifier(
        model,
        tab_scaler,
        voxel_scaler,
        np.load(model_dir / "node_coords.npy", allow_pickle=False),
        np.load(model_dir / "node_roi_ids.npy", allow_pickle=False),
        torch.load(model_dir / "edge_index.pt", weights_only=True, map_location=device),
        torch.load(model_dir / "edge_attr.pt", weights_only=True, map_location=device),
        device,
    )
    model_threshold = read_json(model_dir / "decision_threshold.json")["threshold"]
    cluster_artifact = joblib.load(
        root / "cluster_similarity" / MODEL_KEY / COMBO_KEY / "selected_model.joblib"
    )
    if tuple(cluster_artifact["feature_names"]) != FEATURE_NAMES:
        raise ValueError("The cluster bundle has a different feature order.")
    return (
        bundle,
        model_threshold,
        cluster_artifact["estimator"],
        cluster_artifact["classification_threshold"],
    )


def train(args: argparse.Namespace) -> None:
    target = args.model_dir.resolve()
    resources = args.resources.resolve()
    if target.exists():
        raise FileExistsError(f"Model directory already exists: {target}")
    if target.is_relative_to(resources):
        raise ValueError(
            "Choose a model output directory outside the training resources."
        )
    frame, subjects = read_cases(resources / "data_v143.xlsx")
    features, labels = get_features(frame), get_labels(frame)
    paths = find_volumes(resources / "GM", subjects)
    atlas = resources / "rlpba40.nii"
    device = get_device(args.device)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".corrvoxel-", dir=target.parent
    ) as directory:
        staging = Path(directory)
        images, coords, roi_ids = prepare_voxels(paths, labels, atlas, staging, device)
        bundle = fit_classifier(features, images, labels, coords, roi_ids, device)
        estimator = fit_clusters(bundle, features, images, labels, subjects)
        ready = staging / "model"
        save_models(ready, bundle, estimator, atlas)
        ready.rename(target)
    print(target)


def infer(args: argparse.Namespace) -> None:
    frame, subjects = read_cases(args.features)
    features = get_features(frame)
    paths = find_volumes(args.gm_dir, subjects)
    bundle, cutoff, estimator, cluster_cutoff = load_models(
        args.model_dir, get_device(args.device)
    )
    set_seed(CLUSTER_SEED)
    result = []
    for subject, tab, path in zip(subjects, features, paths, strict=True):
        sampled = read_volume(path)[tuple(bundle.coords.T)]
        probability, records = case_output(bundle, tab, sampled, subject)
        clusters = []
        if records:
            scores = estimator.predict_proba(
                np.asarray([cluster_vector(record) for record in records], dtype=float)
            )[:, 1]
            for record, score_value in zip(records, scores, strict=True):
                clusters.append(
                    {
                        "cluster_index": record["cluster_index"],
                        "node_count": record["node_count"],
                        "center": record["center"],
                        "dominant_roi": record["dominant_roi_name"],
                        "pMCI_similarity": float(score_value),
                        "label": "pMCI" if score_value >= cluster_cutoff else "sMCI",
                    }
                )
        result.append(
            {
                "subject": subject,
                "pMCI_probability": probability,
                "label": "pMCI" if probability > cutoff else "sMCI",
                "clusters": clusters,
            }
        )
    if args.output is None:
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    else:
        save_json(args.output, result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CorrVoxel GNN and constellation similarity for pMCI/sMCI."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "train", help="Fit the classifier and constellation model."
    )
    fit.add_argument("--resources", type=Path, default=Path("resources"))
    fit.add_argument("--model-dir", type=Path, required=True)
    fit.add_argument("--device", default="auto")
    predict = commands.add_parser("infer", help="Predict from a fitted model bundle.")
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--features", type=Path, required=True)
    predict.add_argument("--gm-dir", type=Path, required=True)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--device", default="auto")
    args = parser.parse_args()
    {"train": train, "infer": infer}[args.command](args)


if __name__ == "__main__":
    main()
