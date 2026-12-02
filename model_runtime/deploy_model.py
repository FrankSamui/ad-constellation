from __future__ import annotations

import inspect
from typing import Optional, Sequence

import torch
import torch.nn as nn

try:
    from torch_geometric.nn import GATv2Conv as _GATConv
except Exception:
    from torch_geometric.nn import GATConv as _GATConv

from torch_geometric.nn import GCNConv, global_mean_pool


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, activation: str = 'silu', use_layernorm: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.norm(self.linear(x))))


class FlexibleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Optional[Sequence[int]], output_dim: int = 1, activation: str = 'silu', dropout: float = 0.0, use_layernorm: bool = False) -> None:
        super().__init__()
        dims = tuple(int(v) for v in (hidden_dims or ()))
        layers: list[nn.Module] = []
        prev = int(input_dim)
        for dim in dims:
            layers.append(MLPBlock(prev, int(dim), dropout=dropout, activation=activation, use_layernorm=use_layernorm))
            prev = int(dim)
        layers.append(nn.Linear(prev, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_activation(activation: str) -> nn.Module:
    if activation == 'silu':
        return nn.SiLU()
    if activation == 'gelu':
        return nn.GELU()
    if activation == 'elu':
        return nn.ELU()
    if activation == 'relu':
        return nn.ReLU()
    raise ValueError(f'Unsupported activation: {activation}')


def resolve_tab_hidden_dims(tab_hidden_dim: int, tab_hidden_dims: Optional[Sequence[int]], tab_output_dim: int) -> tuple[int, ...]:
    if tab_hidden_dims is not None:
        dims = tuple(int(v) for v in tab_hidden_dims)
        if not dims:
            return (int(tab_output_dim),)
        if dims[-1] != int(tab_output_dim):
            return tuple(list(dims[:-1]) + [int(tab_output_dim)])
        return dims
    if int(tab_hidden_dim) != int(tab_output_dim):
        return int(tab_hidden_dim), int(tab_output_dim)
    return (int(tab_output_dim),)


def build_tab_encoder(input_dim: int, hidden_dims: Sequence[int], dropout: float, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(input_dim)
    for dim in hidden_dims:
        layers.append(MLPBlock(prev, int(dim), dropout=dropout, activation=activation, use_layernorm=True))
        prev = int(dim)
    return nn.Sequential(*layers)


def build_concat_mlp(input_dim: int, output_dim: int, hidden_dims: Sequence[int], dropout: float, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(input_dim)
    for dim in hidden_dims:
        layers.append(MLPBlock(prev, int(dim), dropout=dropout, activation=activation, use_layernorm=True))
        prev = int(dim)
    layers.extend([nn.Linear(prev, int(output_dim)), nn.LayerNorm(int(output_dim))])
    return nn.Sequential(*layers)


def ensure_node_feature_shape(x_img: torch.Tensor, graph_input_dim: int) -> torch.Tensor:
    if x_img.dim() == 1:
        x_img = x_img.unsqueeze(-1)
    if x_img.dim() != 2:
        raise ValueError(f'x_img must be a 2D node feature tensor. Current shape: {tuple(x_img.shape)}')
    if x_img.size(-1) != graph_input_dim:
        if graph_input_dim == 1 and x_img.size(-1) > 1:
            x_img = x_img[:, :1]
        else:
            raise ValueError(f'x_img feature dimension mismatch. Expected {graph_input_dim}, received {x_img.size(-1)}')
    return x_img


class SpatialEdgeEnhancementMixin:
    def _init_spatial_edge_enhancement(self, use_spatial_edge_enhancement: bool, spatial_gate_hidden_dims: Optional[Sequence[int]], activation: str, spatial_lambda_max: float, spatial_lambda_init: float, spatial_gate_use_layernorm: bool, spatial_edge_mode: str = 'roi_plus_dist') -> None:
        self.use_spatial_edge_enhancement = bool(use_spatial_edge_enhancement)
        self.spatial_lambda_max = float(spatial_lambda_max)
        self.spatial_edge_mode = str(spatial_edge_mode).lower().strip()
        self.spatial_edge_gate: Optional[nn.Module]
        self.spatial_lambda_logit: Optional[nn.Parameter]
        if not self.use_spatial_edge_enhancement:
            self.spatial_edge_gate = None
            self.spatial_lambda_logit = None
            return
        self.spatial_edge_gate = FlexibleMLP(2, spatial_gate_hidden_dims, output_dim=1, activation=activation, dropout=0.0, use_layernorm=spatial_gate_use_layernorm)
        bounded_init = min(max(float(spatial_lambda_init), 1e-4), max(float(spatial_lambda_max) - 1e-4, 1e-4))
        scaled_init = min(max(bounded_init / max(float(spatial_lambda_max), 1e-4), 1e-4), 1.0 - 1e-4)
        self.spatial_lambda_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(scaled_init)).item()), dtype=torch.float32))

    def _compute_enhanced_edge_attr(self, edge_attr: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
        if edge_attr is None:
            return None
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        edge_attr = edge_attr.to(device)
        if not getattr(self, 'use_spatial_edge_enhancement', False):
            return edge_attr[:, :1]
        if edge_attr.size(-1) < 4:
            raise ValueError('edge_attr must contain at least four channels when spatial edge gating is enabled.')
        initial_weight = edge_attr[:, 0:1]
        gate_input = edge_attr[:, 1:3]
        base_kernel = edge_attr[:, 3:4]
        gate = torch.sigmoid(self.spatial_edge_gate(gate_input))
        lambda_value = self.spatial_lambda_max * torch.sigmoid(self.spatial_lambda_logit)
        if self.spatial_edge_mode == 'dist_only':
            return initial_weight * (1.0 + lambda_value * gate * base_kernel)
        return initial_weight * (1.0 + lambda_value * gate * base_kernel)


class EqualDualGatedGraphClassifier(SpatialEdgeEnhancementMixin, nn.Module):
    def __init__(self, num_tab_features: int, graph_input_dim: int = 1, tab_hidden_dim: int = 64, tab_hidden_dims: Optional[Sequence[int]] = None, tab_output_dim: int = 64, graph_hidden_dim: int = 16, graph_heads: int = 2, graph_output_dim: int = 32, gate_hidden_dim: int = 64, classifier_hidden_dim: int = 32, dropout_tab: float = 0.2, dropout_graph: float = 0.2, dropout_cls: float = 0.2, use_edge_attr: bool = True, activation: str = 'silu', cross_gate_scale_init: float = 0.25, fusion_type: str = 'dual_gate_adaptive', fusion_mlp_hidden_dims: Optional[Sequence[int]] = None, use_spatial_edge_enhancement: bool = False, spatial_lambda_max: float = 1.0, spatial_lambda_init: float = 0.1, spatial_gate_hidden_dims: Optional[Sequence[int]] = None, spatial_gate_use_layernorm: bool = False, spatial_edge_mode: str = 'roi_plus_dist', **_: object) -> None:
        super().__init__()
        self.graph_input_dim = int(graph_input_dim)
        self.use_edge_attr = bool(use_edge_attr)
        self.activation_name = str(activation)
        self.fusion_type = str(fusion_type).lower().strip()
        self._init_spatial_edge_enhancement(use_spatial_edge_enhancement, spatial_gate_hidden_dims, activation, spatial_lambda_max, spatial_lambda_init, spatial_gate_use_layernorm, spatial_edge_mode)
        resolved_tab_dims = resolve_tab_hidden_dims(tab_hidden_dim, tab_hidden_dims, tab_output_dim)
        self.fusion_dim = int(resolved_tab_dims[-1])
        self.tab_encoder = build_tab_encoder(num_tab_features, resolved_tab_dims, dropout_tab, activation)
        self.graph_input_proj = nn.Linear(self.graph_input_dim, int(graph_hidden_dim))
        self.graph_input_norm = nn.LayerNorm(int(graph_hidden_dim))
        self.graph_input_dropout = nn.Dropout(dropout_graph)
        self.graph_conv1 = _GATConv(**self._build_gat_kwargs(int(graph_hidden_dim), int(graph_hidden_dim), int(graph_heads), True, dropout_graph, 1 if use_edge_attr else None))
        self.graph_conv1_norm = nn.LayerNorm(int(graph_hidden_dim) * int(graph_heads))
        self.graph_conv2 = _GATConv(**self._build_gat_kwargs(int(graph_hidden_dim) * int(graph_heads), int(graph_output_dim), 1, False, dropout_graph, 1 if use_edge_attr else None))
        self.graph_conv2_norm = nn.LayerNorm(int(graph_output_dim))
        self.graph_branch_dropout = nn.Dropout(dropout_graph)
        self.image_to_fusion_projection = nn.Sequential(nn.Linear(int(graph_output_dim), self.fusion_dim), nn.LayerNorm(self.fusion_dim))
        self.tab_to_image_gate = nn.Sequential(nn.Linear(self.fusion_dim * 2, int(gate_hidden_dim)), make_activation(activation), nn.Linear(int(gate_hidden_dim), self.fusion_dim), nn.Sigmoid())
        self.image_to_tab_gate = nn.Sequential(nn.Linear(self.fusion_dim * 2, int(gate_hidden_dim)), make_activation(activation), nn.Linear(int(gate_hidden_dim), self.fusion_dim), nn.Sigmoid())
        self.tab_to_image_scale = nn.Parameter(torch.tensor(float(cross_gate_scale_init), dtype=torch.float32))
        self.image_to_tab_scale = nn.Parameter(torch.tensor(float(cross_gate_scale_init), dtype=torch.float32))
        fusion_hidden_dims = tuple(int(v) for v in (fusion_mlp_hidden_dims or (64, 32)))
        if self.fusion_type == 'concat_mlp':
            self.concat_mlp = build_concat_mlp(self.fusion_dim * 2, self.fusion_dim, fusion_hidden_dims, dropout_cls, activation)
            classifier_input_dim = self.fusion_dim
        else:
            self.concat_mlp = nn.Identity()
            classifier_input_dim = self.fusion_dim * 2
        self.classifier = nn.Sequential(nn.LayerNorm(classifier_input_dim), nn.Linear(classifier_input_dim, int(classifier_hidden_dim)), make_activation(activation), nn.Dropout(dropout_cls), nn.Linear(int(classifier_hidden_dim), 1))

    @staticmethod
    def _build_gat_kwargs(in_channels: int, out_channels: int, heads: int, concat: bool, dropout: float, edge_dim: Optional[int]) -> dict:
        signature = inspect.signature(_GATConv.__init__)
        kwargs = {'in_channels': in_channels, 'out_channels': out_channels, 'heads': heads, 'concat': concat, 'dropout': dropout}
        if edge_dim is not None and 'edge_dim' in signature.parameters:
            kwargs['edge_dim'] = edge_dim
        return kwargs

    @staticmethod
    def _apply_gat_layer(conv: nn.Module, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor]) -> torch.Tensor:
        if edge_attr is None:
            return conv(x, edge_index)
        signature = inspect.signature(conv.forward)
        if 'edge_attr' in signature.parameters:
            return conv(x, edge_index, edge_attr=edge_attr)
        return conv(x, edge_index)

    @staticmethod
    def _apply_gat_layer_with_attention(conv: nn.Module, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor]):
        signature = inspect.signature(conv.forward)
        kwargs = {}
        if edge_attr is not None and 'edge_attr' in signature.parameters:
            kwargs['edge_attr'] = edge_attr
        if 'return_attention_weights' in signature.parameters:
            kwargs['return_attention_weights'] = True
        result = conv(x, edge_index, **kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            node_out, attention_info = result
            if isinstance(attention_info, tuple) and len(attention_info) == 2:
                attn_edge_index, attn_weights = attention_info
            else:
                attn_edge_index, attn_weights = edge_index, attention_info
            return node_out, attn_edge_index, attn_weights
        return result, edge_index, None

    def _graph_encode(self, x_img: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor) -> torch.Tensor:
        payload = self.explain_graph_payload(x_img, edge_index, edge_attr, batch)
        return payload['graph_embedding']

    def explain_graph_payload(self, x_img: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor) -> dict:
        x_img = ensure_node_feature_shape(x_img, self.graph_input_dim)
        x0 = self.graph_input_proj(x_img)
        x0 = self.graph_input_norm(x0)
        x0 = make_activation(self.activation_name)(x0)
        x0 = self.graph_input_dropout(x0)
        edge_attr_prepared = self._compute_enhanced_edge_attr(edge_attr, x0.device) if self.use_edge_attr else None

        x1, attn_edge_index1, attn_weights1 = self._apply_gat_layer_with_attention(self.graph_conv1, x0, edge_index, edge_attr_prepared)
        x1 = self.graph_conv1_norm(x1)
        x1 = make_activation(self.activation_name)(x1)
        x1 = self.graph_branch_dropout(x1)

        x2, attn_edge_index2, attn_weights2 = self._apply_gat_layer_with_attention(self.graph_conv2, x1, edge_index, edge_attr_prepared)
        x2 = self.graph_conv2_norm(x2)
        x2 = make_activation(self.activation_name)(x2)
        x2 = self.graph_branch_dropout(x2)
        graph_embedding = global_mean_pool(x2, batch)

        base_edge_attr = edge_attr[:, 0] if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
        if attn_weights1 is not None:
            attn1 = attn_weights1.mean(dim=1) if attn_weights1.dim() > 1 else attn_weights1
        else:
            attn1 = None
        if attn_weights2 is not None:
            attn2 = attn_weights2.mean(dim=1) if attn_weights2.dim() > 1 else attn_weights2
        else:
            attn2 = None
        return {
            'graph_encoder_type': 'gat',
            'edge_index': edge_index,
            'base_edge_attr': base_edge_attr,
            'effective_edge_weight': base_edge_attr,
            'node_embedding_l1': x1,
            'node_embedding_l2': x2,
            'attention_payload': {
                'layer1': {'edge_index': attn_edge_index1, 'weights': attn1},
                'layer2': {'edge_index': attn_edge_index2, 'weights': attn2},
                'lambda_attention': 0.5,
                'beta': 1.0,
                'gamma': 1.0,
            },
            'relation_payload': None,
            'family_edge_weight': None,
            'graph_embedding': graph_embedding,
        }

    def forward(self, x_img: torch.Tensor, x_tab: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor):
        z_tab = self.tab_encoder(x_tab)
        z_img = self.image_to_fusion_projection(self._graph_encode(x_img, edge_index, edge_attr, batch))
        pair = torch.cat([z_tab, z_img], dim=-1)
        gate_img = self.tab_to_image_gate(pair)
        gate_tab = self.image_to_tab_gate(pair)
        z_img_enhanced = z_img + self.tab_to_image_scale * gate_img * z_tab
        z_tab_enhanced = z_tab + self.image_to_tab_scale * gate_tab * z_img
        fused = self.concat_mlp(torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1)) if self.fusion_type == 'concat_mlp' else torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1)
        logits = self.classifier(fused)
        edge_attr_out = edge_attr[:, 0].to(logits.device) if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
        return logits, edge_index, edge_attr_out


class EqualDualGatedGCNClassifier(SpatialEdgeEnhancementMixin, nn.Module):
    def __init__(self, num_tab_features: int, graph_input_dim: int = 1, tab_hidden_dim: int = 64, tab_hidden_dims: Optional[Sequence[int]] = None, tab_output_dim: int = 64, graph_hidden_dim: int = 16, graph_heads: int = 1, graph_output_dim: int = 32, gate_hidden_dim: int = 64, classifier_hidden_dim: int = 32, dropout_tab: float = 0.2, dropout_graph: float = 0.2, dropout_cls: float = 0.2, use_edge_attr: bool = True, activation: str = 'silu', cross_gate_scale_init: float = 0.25, fusion_type: str = 'dual_gate_adaptive', fusion_mlp_hidden_dims: Optional[Sequence[int]] = None, use_spatial_edge_enhancement: bool = False, spatial_lambda_max: float = 1.0, spatial_lambda_init: float = 0.1, spatial_gate_hidden_dims: Optional[Sequence[int]] = None, spatial_gate_use_layernorm: bool = False, spatial_edge_mode: str = 'roi_plus_dist', graph_encoder_type: str = 'gcn', **_: object) -> None:
        del graph_heads, graph_encoder_type
        super().__init__()
        self.graph_input_dim = int(graph_input_dim)
        self.use_edge_attr = bool(use_edge_attr)
        self.activation_name = str(activation)
        self.fusion_type = str(fusion_type).lower().strip()
        self._init_spatial_edge_enhancement(use_spatial_edge_enhancement, spatial_gate_hidden_dims, activation, spatial_lambda_max, spatial_lambda_init, spatial_gate_use_layernorm, spatial_edge_mode)
        resolved_tab_dims = resolve_tab_hidden_dims(tab_hidden_dim, tab_hidden_dims, tab_output_dim)
        self.fusion_dim = int(resolved_tab_dims[-1])
        self.tab_encoder = build_tab_encoder(num_tab_features, resolved_tab_dims, dropout_tab, activation)
        self.graph_input_proj = nn.Linear(self.graph_input_dim, int(graph_hidden_dim))
        self.graph_input_norm = nn.LayerNorm(int(graph_hidden_dim))
        self.graph_input_dropout = nn.Dropout(dropout_graph)
        self.graph_conv1 = GCNConv(int(graph_hidden_dim), int(graph_hidden_dim))
        self.graph_conv1_norm = nn.LayerNorm(int(graph_hidden_dim))
        self.graph_conv2 = GCNConv(int(graph_hidden_dim), int(graph_output_dim))
        self.graph_conv2_norm = nn.LayerNorm(int(graph_output_dim))
        self.graph_branch_dropout = nn.Dropout(dropout_graph)
        self.image_to_fusion_projection = nn.Sequential(nn.Linear(int(graph_output_dim), self.fusion_dim), nn.LayerNorm(self.fusion_dim))
        self.tab_to_image_gate = nn.Sequential(nn.Linear(self.fusion_dim * 2, int(gate_hidden_dim)), make_activation(activation), nn.Linear(int(gate_hidden_dim), self.fusion_dim), nn.Sigmoid())
        self.image_to_tab_gate = nn.Sequential(nn.Linear(self.fusion_dim * 2, int(gate_hidden_dim)), make_activation(activation), nn.Linear(int(gate_hidden_dim), self.fusion_dim), nn.Sigmoid())
        self.tab_to_image_scale = nn.Parameter(torch.tensor(float(cross_gate_scale_init), dtype=torch.float32))
        self.image_to_tab_scale = nn.Parameter(torch.tensor(float(cross_gate_scale_init), dtype=torch.float32))
        fusion_hidden_dims = tuple(int(v) for v in (fusion_mlp_hidden_dims or (64, 32)))
        if self.fusion_type == 'concat_mlp':
            self.concat_mlp = build_concat_mlp(self.fusion_dim * 2, self.fusion_dim, fusion_hidden_dims, dropout_cls, activation)
            classifier_input_dim = self.fusion_dim
        else:
            self.concat_mlp = nn.Identity()
            classifier_input_dim = self.fusion_dim * 2
        self.classifier = nn.Sequential(nn.LayerNorm(classifier_input_dim), nn.Linear(classifier_input_dim, int(classifier_hidden_dim)), make_activation(activation), nn.Dropout(dropout_cls), nn.Linear(int(classifier_hidden_dim), 1))

    def _graph_encode(self, x_img: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor) -> torch.Tensor:
        payload = self.explain_graph_payload(x_img, edge_index, edge_attr, batch)
        return payload['graph_embedding']

    def explain_graph_payload(self, x_img: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor) -> dict:
        x_img = ensure_node_feature_shape(x_img, self.graph_input_dim)
        x0 = self.graph_input_proj(x_img)
        x0 = self.graph_input_norm(x0)
        x0 = make_activation(self.activation_name)(x0)
        x0 = self.graph_input_dropout(x0)
        edge_weight = self._compute_enhanced_edge_attr(edge_attr, x0.device) if self.use_edge_attr else None
        if edge_weight is not None:
            edge_weight = edge_weight.view(-1)
        x1 = self.graph_conv1(x0, edge_index, edge_weight=edge_weight)
        x1 = self.graph_conv1_norm(x1)
        x1 = make_activation(self.activation_name)(x1)
        x1 = self.graph_branch_dropout(x1)
        x2 = self.graph_conv2(x1, edge_index, edge_weight=edge_weight)
        x2 = self.graph_conv2_norm(x2)
        x2 = make_activation(self.activation_name)(x2)
        x2 = self.graph_branch_dropout(x2)
        graph_embedding = global_mean_pool(x2, batch)

        relation_l1 = None
        relation_l2 = None
        if edge_index is not None and edge_index.numel() > 0:
            src = edge_index[0].long()
            dst = edge_index[1].long()
            relation_l1 = torch.nn.functional.cosine_similarity(x1[src], x1[dst], dim=-1)
            relation_l2 = torch.nn.functional.cosine_similarity(x2[src], x2[dst], dim=-1)
        base_edge_attr = edge_attr[:, 0] if edge_attr is not None and edge_attr.dim() > 1 else edge_attr

        return {
            'graph_encoder_type': 'gcn',
            'edge_index': edge_index,
            'base_edge_attr': base_edge_attr,
            'effective_edge_weight': edge_weight if edge_weight is not None else base_edge_attr,
            'node_embedding_l1': x1,
            'node_embedding_l2': x2,
            'attention_payload': None,
            'relation_payload': {
                'layer1': relation_l1,
                'layer2': relation_l2,
                'mu': 0.5,
                'beta': 1.0,
                'gamma': 1.0,
            },
            'family_edge_weight': None,
            'graph_embedding': graph_embedding,
        }

    def forward(self, x_img: torch.Tensor, x_tab: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor], batch: torch.Tensor):
        z_tab = self.tab_encoder(x_tab)
        z_img = self.image_to_fusion_projection(self._graph_encode(x_img, edge_index, edge_attr, batch))
        pair = torch.cat([z_tab, z_img], dim=-1)
        gate_img = self.tab_to_image_gate(pair)
        gate_tab = self.image_to_tab_gate(pair)
        z_img_enhanced = z_img + self.tab_to_image_scale * gate_img * z_tab
        z_tab_enhanced = z_tab + self.image_to_tab_scale * gate_tab * z_img
        fused = self.concat_mlp(torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1)) if self.fusion_type == 'concat_mlp' else torch.cat([z_tab_enhanced, z_img_enhanced], dim=-1)
        logits = self.classifier(fused)
        edge_attr_out = edge_attr[:, 0].to(logits.device) if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
        return logits, edge_index, edge_attr_out


def build_model_from_config(model_config: dict, num_tab_features: int) -> nn.Module:
    config = dict(model_config)
    config.pop('num_tab_features', None)
    graph_encoder_type = str(config.get('graph_encoder_type', 'gcn')).lower().strip()
    if graph_encoder_type == 'gat':
        return EqualDualGatedGraphClassifier(num_tab_features=num_tab_features, **config)
    return EqualDualGatedGCNClassifier(num_tab_features=num_tab_features, **config)
