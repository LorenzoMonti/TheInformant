import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super(CausalConv1d, self).__init__(*args, **kwargs)
        self.causal_padding = (self.kernel_size[0] - 1) * self.dilation[0]

    def forward(self, x):
        return super(CausalConv1d, self).forward(F.pad(x, (self.causal_padding, 0)))

class InformantLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Causal mask for attention (does not look at the future)
        mask = torch.triu(torch.ones(x.size(1), x.size(1)), diagonal=1).bool().to(x.device)
        attn_out, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x

class TheInformant(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        # Initial encoder (Causal Conv)
        self.embedding = CausalConv1d(1, d_model, kernel_size=3, stride=1)
        
        # Stack of Informer Layers
        self.layers = nn.ModuleList([
            InformantLayer(d_model, n_heads) for _ in range(n_layers)
        ])
        
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x shape: [Batch, Seq_Len, 1]
        x = x.transpose(1, 2) # [Batch, 1, Seq_Len]
        x = F.gelu(self.embedding(x))
        x = x.transpose(1, 2) # [Batch, Seq_Len, d_model]
        
        for layer in self.layers:
            x = layer(x)
            
        return self.head(x)