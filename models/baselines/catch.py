from __future__ import annotations
from types import SimpleNamespace
import math
import torch
from torch import nn
from torch.nn import functional as F


class RevIN(nn.Module):
    """Reversible normalization layer used by CATCH."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, subtract_last: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))
        else:
            self.register_parameter('affine_weight', None)
            self.register_parameter('affine_bias', None)
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('stdev', torch.ones(1))
        self.register_buffer('last', torch.zeros(1))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == 'norm':
            self._collect_stats(x)
            return self._normalize(x)
        if mode == 'denorm':
            return self._denormalize(x)
        if mode == 'transform':
            return self._normalize(x)
        raise NotImplementedError(f"Unsupported RevIN mode: {mode}")

    def _collect_stats(self, x: torch.Tensor) -> None:
        dims = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dims, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dims, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        ref = self.last if self.subtract_last else self.mean
        x = x - ref
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


class DynamicalContrastiveLoss(nn.Module):
    """Channel-level contrastive regularization used by CATCH."""

    def __init__(self, temperature: float = 0.5, k: float = 0.3):
        super().__init__()
        self.temperature = temperature
        self.k = k

    def forward(self, scores: torch.Tensor, attn_mask: torch.Tensor, norm_matrix: torch.Tensor) -> torch.Tensor:
        batch_size = scores.shape[0]
        num_vars = scores.shape[-1]

        cosine = (scores / norm_matrix.clamp(min=1e-8)).mean(1)
        pos_scores = torch.exp(cosine / self.temperature) * attn_mask
        all_scores = torch.exp(cosine / self.temperature)

        clustering_loss = -torch.log(pos_scores.sum(dim=-1) / all_scores.sum(dim=-1))

        eye = torch.eye(attn_mask.shape[-1], device=attn_mask.device).unsqueeze(0).repeat(batch_size, 1, 1)
        regular_loss = torch.norm(eye.reshape(batch_size, -1) - attn_mask.reshape(batch_size, -1), p=1, dim=-1)
        regular_loss = regular_loss / (num_vars * max(num_vars - 1, 1))

        return (clustering_loss.mean(1) + self.k * regular_loss).mean()


class channel_mask_generator(nn.Module):
    """Generates learnable channel masks for cross-channel attention."""

    def __init__(self, input_size: int, n_vars: int):
        super().__init__()
        self.generator = nn.Sequential(nn.Linear(input_size * 2, n_vars, bias=False), nn.Sigmoid())
        with torch.no_grad():
            self.generator[0].weight.zero_()
        self.n_vars = n_vars

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = self.generator(x)
        mask = self._bernoulli_gumbel_rsample(probs)

        inverse_eye = 1 - torch.eye(self.n_vars, device=x.device)
        diag = torch.eye(self.n_vars, device=x.device)
        mask = mask * inverse_eye + diag
        return mask

    def _bernoulli_gumbel_rsample(self, distribution_matrix: torch.Tensor) -> torch.Tensor:
        b, c, d = distribution_matrix.shape
        flat = distribution_matrix.reshape(-1, 1)
        eps = 1e-8
        logit = torch.log(flat.clamp(min=eps)) - torch.log((1 - flat).clamp(min=eps))
        logits = torch.stack([logit, -logit], dim=-1)
        samples = F.gumbel_softmax(logits, hard=True, dim=-1)
        samples = samples[..., 0]
        return samples.reshape(b, c, d)


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class c_Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float = 0.8, regular_lambda: float = 0.3, temperature: float = 0.1):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads
        self.scale = 1.0 / math.sqrt(dim_head)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        self.attend = nn.Softmax(dim=-1)
        self.contrastive = DynamicalContrastiveLoss(temperature=temperature, k=regular_lambda)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        batch, seq_len, _ = x.shape
        h = self.heads
        d = self.dim_head

        def reshape_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, seq_len, h, d).permute(0, 2, 1, 3).contiguous()

        q = reshape_heads(self.to_q(x))
        k = reshape_heads(self.to_k(x))
        v = reshape_heads(self.to_v(x))

        scores = torch.einsum('bhid,bhjd->bhij', q, k)

        q_norm = torch.norm(q, dim=-1, keepdim=True)
        k_norm = torch.norm(k, dim=-1, keepdim=True)
        norm_matrix = torch.einsum('bhid,bhjd->bhij', q_norm, k_norm).clamp(min=1e-8)

        if attn_mask is not None:
            large_negative = -math.log(1e10)
            mask = torch.where(attn_mask == 0, large_negative, 0.0)
            masked_scores = scores * attn_mask.unsqueeze(1) + mask.unsqueeze(1)
            reg_loss = self.contrastive(scores, attn_mask, norm_matrix)
        else:
            masked_scores = scores
            reg_loss = torch.tensor(0.0, device=x.device)

        attn = self.attend(masked_scores * self.scale)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.permute(0, 2, 1, 3).reshape(batch, seq_len, h * d)
        return self.to_out(out), attn, reg_loss


class c_Transformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, dropout: float, regular_lambda: float = 0.3, temperature: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            attn = c_Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout, regular_lambda=regular_lambda, temperature=temperature)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(nn.ModuleList([PreNorm(dim, attn), PreNorm(dim, ff)]))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        total_reg = 0.0
        for attn, ff in self.layers:
            attn_out, _, reg_loss = attn(x, attn_mask=attn_mask)
            x = x + attn_out
            x = x + ff(x)
            total_reg = total_reg + reg_loss
        avg_reg = total_reg / max(len(self.layers), 1)
        return x, avg_reg


class Trans_C(nn.Module):
    def __init__(self, *, dim: int, depth: int, heads: int, mlp_dim: int, dim_head: int, dropout: float, patch_dim: int, horizon: int, d_model: int, regular_lambda: float = 0.3, temperature: float = 0.1):
        super().__init__()
        self.to_patch_embedding = nn.Sequential(nn.Linear(patch_dim, dim), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)
        self.transformer = c_Transformer(dim, depth, heads, dim_head, mlp_dim, dropout, regular_lambda=regular_lambda, temperature=temperature)
        self.mlp_head = nn.Linear(dim, d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        x = self.to_patch_embedding(x)
        x, reg_loss = self.transformer(x, attn_mask)
        x = self.dropout(x)
        x = self.mlp_head(x)
        return x, reg_loss


class Flatten_Head(nn.Module):
    def __init__(self, individual: bool, n_vars: int, nf: int, seq_len: int, head_dropout: float = 0.0):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars
        if self.individual:
            self.linears1 = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for _ in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears1.append(nn.Linear(nf, seq_len))
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear1 = nn.Linear(nf, nf)
            self.linear2 = nn.Linear(nf, nf)
            self.linear3 = nn.Linear(nf, nf)
            self.linear4 = nn.Linear(nf, seq_len)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.individual:
            outputs = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])
                z = self.linears1[i](z)
                z = self.dropouts[i](z)
                outputs.append(z)
            return torch.stack(outputs, dim=1)
        x = self.flatten(x)
        x = F.relu(self.linear1(x)) + x
        x = F.relu(self.linear2(x)) + x
        x = F.relu(self.linear3(x)) + x
        x = self.linear4(x)
        return x


class CATCHModel(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.revin_layer = RevIN(configs.c_in, affine=configs.affine, subtract_last=configs.subtract_last)
        self.patch_size = configs.patch_size
        self.patch_stride = configs.patch_stride
        self.seq_len = configs.seq_len
        self.horizon = configs.seq_len
        patch_num = max(1, (self.seq_len - self.patch_size) // self.patch_stride + 1)
        self.mask_generator = channel_mask_generator(input_size=self.patch_size, n_vars=configs.c_in)
        self.frequency_transformer = Trans_C(
            dim=configs.cf_dim,
            depth=configs.e_layers,
            heads=configs.n_heads,
            mlp_dim=configs.d_ff,
            dim_head=configs.head_dim,
            dropout=configs.dropout,
            patch_dim=self.patch_size * 2,
            horizon=self.horizon * 2,
            d_model=configs.d_model * 2,
            regular_lambda=configs.regular_lambda,
            temperature=configs.temperature
        )
        self.head_nf_f = configs.d_model * 2 * patch_num
        self.n_vars = configs.c_in
        self.individual = configs.individual
        self.head_f1 = Flatten_Head(self.individual, self.n_vars, self.head_nf_f, configs.seq_len, head_dropout=configs.head_dropout)
        self.head_f2 = Flatten_Head(self.individual, self.n_vars, self.head_nf_f, configs.seq_len, head_dropout=configs.head_dropout)
        self.ircom = nn.Linear(self.seq_len * 2, self.seq_len)
        self.rfftlayer = nn.Linear(self.seq_len * 2 - 2, self.seq_len)
        self.final = nn.Linear(self.seq_len * 2, self.seq_len)
        self.get_r = nn.Linear(configs.d_model * 2, configs.d_model * 2)
        self.get_i = nn.Linear(configs.d_model * 2, configs.d_model * 2)

    def forward(self, z: torch.Tensor):
        z = self.revin_layer(z, 'norm')
        z = z.permute(0, 2, 1)
        z_fft = torch.fft.fft(z)
        z_real = z_fft.real
        z_imag = z_fft.imag
        z_real = z_real.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        z_imag = z_imag.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        z_real = z_real.permute(0, 2, 1, 3)
        z_imag = z_imag.permute(0, 2, 1, 3)
        batch_size = z_real.shape[0]
        patch_num = z_real.shape[1]
        num_vars = z_real.shape[2]
        z_real = z_real.reshape(batch_size * patch_num, num_vars, -1)
        z_imag = z_imag.reshape(batch_size * patch_num, num_vars, -1)
        z_cat = torch.cat((z_real, z_imag), dim=-1)
        channel_mask = self.mask_generator(z_cat)
        freq_out, reg_loss = self.frequency_transformer(z_cat, channel_mask)
        z1 = self.get_r(freq_out)
        z2 = self.get_i(freq_out)
        z1 = z1.reshape(batch_size, patch_num, num_vars, -1).permute(0, 2, 1, 3)
        z2 = z2.reshape(batch_size, patch_num, num_vars, -1).permute(0, 2, 1, 3)
        z1 = self.head_f1(z1)
        z2 = self.head_f2(z2)
        complex_z = torch.complex(z1, z2)
        z_time = torch.fft.ifft(complex_z)
        zr = z_time.real
        zi = z_time.imag
        z_out = self.ircom(torch.cat((zr, zi), dim=-1))
        z_out = z_out.permute(0, 2, 1)
        z_out = self.revin_layer(z_out, 'denorm')
        return z_out, complex_z.permute(0, 2, 1), reg_loss


class LSTMAutoencoder(nn.Module):
    """Compatibility wrapper: keeps original autoencoder API but delegates to CATCHModel."""

    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, pred_len: int = 1, channel_independence: str = '1', dropout: float = 0.1):
        super().__init__()
        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')

        self.seq_len = int(seq_len) if seq_len is not None else 1
        self.pred_len = max(1, int(pred_len))

        patch_size = max(1, min(self.seq_len, 8))
        patch_stride = max(1, patch_size // 2)
        hidden = int(getattr(parameters, 'hidden_dim', 32))
        cfg = SimpleNamespace(
            c_in=self.input_size,
            affine=True,
            subtract_last=False,
            patch_size=patch_size,
            patch_stride=patch_stride,
            seq_len=self.seq_len,
            cf_dim=hidden,
            e_layers=2,
            n_heads=4,
            d_ff=hidden,
            head_dim=max(1, hidden // 4),
            dropout=dropout,
            d_model=hidden,
            regular_lambda=0.3,
            temperature=0.1,
            head_dropout=dropout,
            individual=False
        )
        self.model = CATCHModel(cfg)

    def forward(self, x):
        x = x.float()
        preds, _, _ = self.model(x)
        return preds[:, -1, :]
