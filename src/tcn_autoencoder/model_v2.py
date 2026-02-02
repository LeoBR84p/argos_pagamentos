"""
TCN Autoencoder v2 - Arquitetura Redesenhada
- Bottleneck Temporal Estruturado: (batch, 16, 5)
- Redução Temporal: 30 → 10 → 5
- 2 Blocos Encoder, 2 Blocos Decoder
- Sem Flatten, Sem Clamp, Sem Crutches
- ~32k parâmetros
"""

import torch
import torch.nn as nn
from typing import Tuple


class ConvBlock(nn.Module):
    """Bloco de convolução: Conv1d → ReLU → Dropout"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dropout: float = 0.10
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,  # 'same' padding
            dilation=1
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, time)
        Returns:
            (batch, out_channels, time)
        """
        return self.dropout(self.relu(self.conv(x)))


class UpsampleBlock(nn.Module):
    """Bloco de upsampling: Repeat Interleave → Conv1d → ReLU → Dropout"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_factor: int,
        kernel_size: int = 3,
        dropout: float = 0.10
    ):
        super().__init__()
        self.upsample_factor = upsample_factor
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            dilation=1
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, time)
        Returns:
            (batch, out_channels, time * upsample_factor)
        """
        # Upsampling via repeat interleave
        x = torch.repeat_interleave(x, self.upsample_factor, dim=-1)
        return self.dropout(self.relu(self.conv(x)))


class TCNAutoencoderV2(nn.Module):
    """
    TCN Autoencoder v2 - Temporal Bottleneck Estruturado
    
    Arquitetura:
    - Input: (batch, time=30, channels=12)
    - Encoder: 2 blocos com pooling progressivo
    - Bottleneck: (batch, channels=16, time=5) ⭐ ESTRUTURADO
    - Decoder: Upsampling simétrico + 2 blocos
    - Output: (batch, time=30, channels=12)
    
    Redução Temporal: 30 → 10 → 5 (fatores: 3, 2)
    Parâmetros: ~32k (9× AE baseline)
    """
    
    def __init__(
        self,
        input_dim: int = 12,
        sequence_length: int = 30,
        bottleneck_channels: int = 16,
        bottleneck_time: int = 5,
        dropout: float = 0.10
    ):
        super().__init__()
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.bottleneck_channels = bottleneck_channels
        self.bottleneck_time = bottleneck_time
        self.dropout = dropout
        
        # ================================================================
        # ENCODER
        # ================================================================
        
        # Bloco 1: 12 → 24 (channels), time: 30 → 30
        self.encoder_block1 = nn.Sequential(
            ConvBlock(input_dim, 24, kernel_size=3, dropout=dropout),
            ConvBlock(24, 24, kernel_size=3, dropout=dropout)
        )
        # Pooling 1: time 30 → 10 (fator 3)
        self.pool1 = nn.AvgPool1d(kernel_size=3, stride=3)
        
        # Bloco 2: 24 → 16 (channels), time: 10 → 10
        self.encoder_block2 = nn.Sequential(
            ConvBlock(24, bottleneck_channels, kernel_size=3, dropout=dropout),
            ConvBlock(bottleneck_channels, bottleneck_channels, kernel_size=3, dropout=dropout)
        )
        # Pooling 2: time 10 → 5 (fator 2)
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        
        # ================================================================
        # DECODER
        # ================================================================
        
        # Upsampling 1: time 5 → 10 (fator 2)
        self.upsample1 = UpsampleBlock(
            bottleneck_channels,
            bottleneck_channels,
            upsample_factor=2,
            kernel_size=3,
            dropout=dropout
        )
        
        # Bloco 1: 16 → 24 (channels), time: 10 → 10
        self.decoder_block1 = nn.Sequential(
            ConvBlock(bottleneck_channels, 24, kernel_size=3, dropout=dropout),
            ConvBlock(24, 24, kernel_size=3, dropout=dropout)
        )
        
        # Upsampling 2: time 10 → 30 (fator 3)
        self.upsample2 = UpsampleBlock(
            24,
            24,
            upsample_factor=3,
            kernel_size=3,
            dropout=dropout
        )
        
        # Bloco 2: 24 → 12 (channels), time: 30 → 30
        self.decoder_block2 = nn.Sequential(
            ConvBlock(24, 12, kernel_size=3, dropout=dropout),
            # Output layer: sem ativação (regressão)
            nn.Conv1d(12, input_dim, kernel_size=3, stride=1, padding=1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass completo (encoder + decoder)
        
        Args:
            x: Input tensor de shape (batch, time=30, channels=12)
        
        Returns:
            recon: Reconstructed tensor (batch, time=30, channels=12)
            latent: Bottleneck tensor (batch, channels=16, time=5)
        """
        # Transpose para formato Conv1d: (batch, time, channels) → (batch, channels, time)
        x = x.transpose(1, 2)  # (batch, 12, 30)
        
        # === ENCODER ===
        enc1 = self.encoder_block1(x)  # (batch, 24, 30)
        pool1 = self.pool1(enc1)       # (batch, 24, 10)
        
        enc2 = self.encoder_block2(pool1)  # (batch, 16, 10)
        latent = self.pool2(enc2)      # (batch, 16, 5) ⭐ BOTTLENECK ESTRUTURADO
        
        # === DECODER ===
        up1 = self.upsample1(latent)   # (batch, 16, 10)
        dec1 = self.decoder_block1(up1)    # (batch, 24, 10)
        
        up2 = self.upsample2(dec1)     # (batch, 24, 30)
        recon = self.decoder_block2(up2)   # (batch, 12, 30)
        
        # Transpose back: (batch, channels, time) → (batch, time, channels)
        recon = recon.transpose(1, 2)  # (batch, 30, 12)
        
        return recon, latent
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apenas encoder (para análise do latent space)
        
        Args:
            x: (batch, time=30, channels=12)
        
        Returns:
            latent: (batch, channels=16, time=5)
        """
        x = x.transpose(1, 2)  # (batch, 12, 30)
        enc1 = self.encoder_block1(x)
        pool1 = self.pool1(enc1)
        enc2 = self.encoder_block2(pool1)
        latent = self.pool2(enc2)
        return latent
    
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Apenas decoder (para reconstrução a partir do latent)
        
        Args:
            latent: (batch, channels=16, time=5)
        
        Returns:
            recon: (batch, time=30, channels=12)
        """
        up1 = self.upsample1(latent)
        dec1 = self.decoder_block1(up1)
        up2 = self.upsample2(dec1)
        recon = self.decoder_block2(up2)
        recon = recon.transpose(1, 2)  # (batch, 30, 12)
        return recon
    
    def get_config(self) -> dict:
        """Retorna configuração do modelo para salvamento"""
        return {
            'input_dim': self.input_dim,
            'sequence_length': self.sequence_length,
            'bottleneck_channels': self.bottleneck_channels,
            'bottleneck_time': self.bottleneck_time,
            'dropout': self.dropout
        }


class TCNAutoencoderV2Simplified(nn.Module):
    """
    Versão Simplificada (copy-paste direto no trainer)
    Ideal para debugging rápido
    """
    
    def __init__(self, input_dim=12, seq_len=30, latent_c=16, latent_t=5, dropout=0.10):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.latent_c = latent_c
        self.latent_t = latent_t
        
        # ENCODER
        self.enc1 = nn.Sequential(
            nn.Conv1d(input_dim, 24, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.pool1 = nn.AvgPool1d(3, 3)  # 30 → 10
        
        self.enc2 = nn.Sequential(
            nn.Conv1d(24, latent_c, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(latent_c, latent_c, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.pool2 = nn.AvgPool1d(2, 2)  # 10 → 5
        
        # DECODER
        self.up1 = nn.Sequential(
            nn.Conv1d(latent_c, latent_c, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.dec1 = nn.Sequential(
            nn.Conv1d(latent_c, 24, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.up2 = nn.Sequential(
            nn.Conv1d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.dec2 = nn.Sequential(
            nn.Conv1d(24, input_dim, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(input_dim, input_dim, 3, padding=1)
        )
    
    def forward(self, x):
        """Forward pass"""
        x = x.transpose(1, 2)  # (batch, 30, 12) → (batch, 12, 30)
        
        # Encoder
        enc1 = self.pool1(self.enc1(x))  # (batch, 24, 10)
        latent = self.pool2(self.enc2(enc1))  # (batch, 16, 5)
        
        # Decoder
        up1 = torch.repeat_interleave(latent, 2, dim=-1)  # (batch, 16, 10)
        up1 = self.up1(up1)  # (batch, 16, 10)
        
        dec1 = self.dec1(up1)  # (batch, 24, 10)
        up2 = torch.repeat_interleave(dec1, 3, dim=-1)  # (batch, 24, 30)
        up2 = self.up2(up2)  # (batch, 24, 30)
        
        recon = self.dec2(up2)  # (batch, 12, 30)
        recon = recon.transpose(1, 2)  # (batch, 30, 12)
        
        return recon, latent
    
    def encode(self, x):
        """Encoder only"""
        x = x.transpose(1, 2)
        enc1 = self.pool1(self.enc1(x))
        latent = self.pool2(self.enc2(enc1))
        return latent
    
    def decode(self, latent):
        """Decoder only"""
        up1 = torch.repeat_interleave(latent, 2, dim=-1)
        up1 = self.up1(up1)
        dec1 = self.dec1(up1)
        up2 = torch.repeat_interleave(dec1, 3, dim=-1)
        up2 = self.up2(up2)
        recon = self.dec2(up2)
        return recon.transpose(1, 2)
