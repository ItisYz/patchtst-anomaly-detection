import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, stride, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.linear = nn.Linear(patch_size, d_model)

    def forward(self, x):
        # x: [B, L, 1]
        B, L, C = x.shape
        x = x.squeeze(-1)
        patches = x.unfold(1, self.patch_size, self.stride)
        return self.linear(patches)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class PatchTSTAE(nn.Module):
    def __init__(self, window_len=24, patch_size=4, stride=4, d_model=64, nhead=2, n_layers=2):
        super().__init__()
        self.window_len = window_len
        self.patch_size = patch_size
        self.stride = stride
        self.num_patch = window_len // patch_size  # 24/4=6

        self.patch_embed = PatchEmbedding(patch_size, stride, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patch, d_model))

        self.encoder = nn.Sequential(*[TransformerBlock(d_model, nhead, d_model*2) for _ in range(n_layers)])
        self.decoder = nn.Sequential(*[TransformerBlock(d_model, nhead, d_model*2) for _ in range(n_layers)])

        self.head = nn.Linear(d_model, patch_size)

    def forward(self, x):
        # x: [B,24,1]
        B = x.shape[0]
        x = self.patch_embed(x)          # [B,6,64]
        x = x + self.pos_emb             # pos_emb [1,6,64] 匹配！
        x = self.encoder(x)
        x = self.decoder(x)
        x = self.head(x)                 # [B,6,4]
        x = x.reshape(B, -1)             # [B,24]
        return x.unsqueeze(-1)           # [B,24,1]
