from __future__ import annotations
from types import SimpleNamespace
import torch
from torch import nn


class FITSModel(nn.Module):

    def __init__(self, configs):
        super(FITSModel, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in

        self.dominance_freq = configs.cut_freq
        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len

        if self.individual:
            self.freq_upsampler = nn.ModuleList()
            for i in range(self.channels):

                self.freq_upsampler.append(nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio)).to(torch.cfloat))
        else:

            self.freq_upsampler = nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio)).to(torch.cfloat)

    def forward(self, x):

        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)

        low_specx = torch.fft.rfft(x, dim=1)
        low_specx[:, self.dominance_freq:] = 0
        low_specx = low_specx[:, 0:self.dominance_freq, :]

        if self.individual:
            low_specxy_ = torch.zeros([low_specx.size(0), int(self.dominance_freq * self.length_ratio), low_specx.size(2)],
                                      dtype=low_specx.dtype).to(low_specx.device)
            for i in range(self.channels):
                low_specxy_[:, :, i] = self.freq_upsampler[i](low_specx[:, :, i].permute(0, 1)).permute(0, 1)
        else:
            low_specxy_ = self.freq_upsampler(low_specx.permute(0, 2, 1)).permute(0, 2, 1)

        target_len = max(1, self.seq_len + self.pred_len)
        target_freq_bins = target_len // 2 + 1
        low_specxy = torch.zeros([low_specxy_.size(0), target_freq_bins, low_specxy_.size(2)],
                     dtype=low_specxy_.dtype).to(low_specxy_.device)
        low_specxy[:, 0:low_specxy_.size(1), :] = low_specxy_
        low_xy = torch.fft.irfft(low_specxy, n=target_len, dim=1)
        low_xy = low_xy * self.length_ratio

        xy = (low_xy) * torch.sqrt(x_var) + x_mean
        return xy, low_xy * torch.sqrt(x_var)


class LSTMAutoencoder(nn.Module):
    """Compatibility wrapper: preserves the original LSTMAutoencoder API but uses FITSModel internally.

    - Input: x of shape [batch, timesteps, features]
    - Output: reconstructed last-timestep features with shape [batch, features]
    """
    def __init__(self, parameters, lstm_layers: int = 1, bidirectional: bool = False, seq_len: int = None, pred_len: int = 0, individual: bool = False, cut_freq: int = None):
        super(LSTMAutoencoder, self).__init__()

        self.input_size = getattr(parameters, 'num_features', None)
        if self.input_size is None:
            raise ValueError('parameters.num_features is required')

        self.seq_len = int(seq_len) if seq_len is not None else 1
        self.pred_len = int(pred_len)

        _max_freq = max(1, self.seq_len // 2 + 1)
        self.cut_freq = int(cut_freq) if cut_freq is not None else _max_freq
        if self.cut_freq > _max_freq:
            self.cut_freq = _max_freq

        cfg = SimpleNamespace(seq_len=self.seq_len, pred_len=self.pred_len, individual=individual, enc_in=self.input_size, cut_freq=self.cut_freq)
        self.model = FITSModel(cfg)

        if self.seq_len < 2:
            import warnings
            warnings.warn("FITS wrapper instantiated with seq_len<2 — behavior may be degenerate.", UserWarning)

    def forward(self, x):

        x = x.float()
        xy, _low = self.model(x)

        idx = min(self.seq_len - 1, xy.size(1) - 1)
        out = xy[:, idx, :]
        return out
