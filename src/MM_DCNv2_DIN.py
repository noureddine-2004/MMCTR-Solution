import torch
from torch import nn
import torch.nn.functional as F
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding, MLP_Block, DIN_Attention, Dice
from fuxictr.utils import not_in_whitelist


class CrossNetV2(nn.Module):
    def __init__(self, input_dim, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.w = nn.ModuleList([nn.Linear(input_dim, input_dim, bias=True) for _ in range(num_layers)])

    def forward(self, x0):
        xl = x0
        for i in range(self.num_layers):
            xl = x0 * self.w[i](xl) + xl
        return xl


class MM_DCNv2_DIN(BaseModel):
    def __init__(self, feature_map, model_id='MM_DCNv2_DIN', gpu=-1, dnn_hidden_units=[1024, 512, 256], dnn_activations='Dice', attention_hidden_units=[512, 256], attention_hidden_activations='Dice', attention_output_activation=None, attention_dropout=0.1, cross_layers=3, learning_rate=1e-3, embedding_dim=64, net_dropout=0.15, batch_norm=True, din_use_softmax=True, accumulation_steps=1, embedding_regularizer=1e-6, net_regularizer=0, **kwargs):
        super().__init__(feature_map, model_id=model_id, gpu=gpu, embedding_regularizer=embedding_regularizer, net_regularizer=net_regularizer, **kwargs)
        if isinstance(dnn_activations, str) and dnn_activations.lower() == 'dice':
            dnn_activations = [Dice(units) for units in dnn_hidden_units]
        self.feature_map = feature_map
        self.embedding_dim = embedding_dim
        self.accumulation_steps = accumulation_steps
        self.item_info_dim = sum(spec.get('embedding_dim', embedding_dim) for feat, spec in self.feature_map.features.items() if spec.get('source') == 'item')
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        self.attention_layers = DIN_Attention(self.item_info_dim, attention_units=attention_hidden_units, hidden_activations=attention_hidden_activations, output_activation=attention_output_activation, dropout_rate=attention_dropout, use_softmax=din_use_softmax)
        self.sim_proj = nn.Sequential(nn.Linear(self.item_info_dim, 128), nn.LayerNorm(128), nn.GELU())
        ctx_dim = sum(spec.get('embedding_dim', embedding_dim) for feat, spec in self.feature_map.features.items() if spec.get('source') != 'item' and spec.get('type') != 'meta' and feat not in self.feature_map.labels)
        base_dim = ctx_dim + 3 * self.item_info_dim + 4
        self.input_norm = nn.LayerNorm(base_dim)
        self.cross_net = CrossNetV2(base_dim, num_layers=cross_layers)
        self.dnn = MLP_Block(input_dim=base_dim * 2, output_dim=1, hidden_units=dnn_hidden_units, hidden_activations=dnn_activations, output_activation=self.output_activation, dropout_rates=net_dropout, batch_norm=batch_norm)
        self.compile(kwargs['optimizer'], kwargs['loss'], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        emb_list = [self.embedding_layer(batch_dict, flatten_emb=True)] if batch_dict else []
        item_feat_emb = self.embedding_layer(item_dict, flatten_emb=True).view(mask.shape[0], -1, self.item_info_dim)
        target_emb, sequence_emb, mask_f = item_feat_emb[:, -1, :], item_feat_emb[:, :-1, :], mask.unsqueeze(-1)
        pooling_emb = self.attention_layers(target_emb, sequence_emb, mask)
        seq_len_valid = mask_f.sum(dim=1).clamp(min=1.0)
        mean_hist_emb = (sequence_emb * mask_f).sum(dim=1) / seq_len_valid
        t_norm = F.normalize(self.sim_proj(target_emb), dim=-1).unsqueeze(1)
        s_norm = F.normalize(self.sim_proj(sequence_emb), dim=-1)
        cos_sim = (t_norm * s_norm).sum(dim=-1)
        sim_mean = (cos_sim * mask).sum(dim=1, keepdim=True) / seq_len_valid
        sim_max = cos_sim.masked_fill(mask == 0, -1.0).max(dim=1, keepdim=True)[0]
        recent_mask = mask[:, -5:]
        recent_sim = (cos_sim[:, -5:] * recent_mask).sum(dim=1, keepdim=True) / recent_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        concat_feat = torch.cat(emb_list + [target_emb, pooling_emb, mean_hist_emb, sim_mean, sim_max, recent_sim, seq_len_valid / 64.0], dim=-1)
        x0 = self.input_norm(concat_feat)
        return {'y_pred': self.dnn(torch.cat([x0, self.cross_net(x0)], dim=-1))}

    def get_inputs(self, inputs, feature_source=None):
        batch_dict, item_dict, mask = inputs
        X_dict = {f: v.to(self.device) for f, v in batch_dict.items() if f not in self.feature_map.labels and self.feature_map.features[f]['type'] != 'meta' and (not feature_source or not_in_whitelist(self.feature_map.features[f]['source'], feature_source))}
        for k, v in item_dict.items(): item_dict[k] = v.to(self.device)
        return X_dict, item_dict, mask.to(self.device)

    def get_labels(self, inputs):
        return inputs[0][self.feature_map.labels[0]].to(self.device).float().view(-1, 1)

    def get_group_id(self, inputs):
        return inputs[0][self.feature_map.group_id]

    def train_step(self, batch_data):
        loss = self.compute_loss(self.forward(batch_data), self.get_labels(batch_data)) / self.accumulation_steps
        loss.backward()
        if (self._batch_index + 1) % self.accumulation_steps == 0:
            nn.utils.clip_grad_norm_(self.parameters(), self._max_gradient_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
        return loss
