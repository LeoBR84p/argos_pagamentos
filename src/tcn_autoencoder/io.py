"""
Módulo consolidado para TCN Autoencoder v2 - Detecção de Anomalias Temporais.

Classes:
    - ConvBlock, UpsampleBlock: Blocos base da arquitetura
    - TCNAutoencoderV2: Arquitetura principal (bottleneck temporal estruturado)
    - TCNAutoencoderV2Simplified: Versão simplificada para debugging
    - TCNDataProcessor: Carrega, processa dados e cria sequências temporais
    - TCNTrainer: Treina modelo com early stopping
    - TCNScorer: Detecta anomalias e calcula SHAP values
    - ResultsExporter: Exporta resultados padronizados

Estrutura consolidada:
    - Configurações de config.py
    - Output padronizado via AnomalyOutputStandardizer
    - SHAP explainability integrado
    - Arquitetura: TCNAutoencoderV2 (bottleneck temporal estruturado)
"""

from typing import Tuple, List, Optional, Any
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import os
import json

from src.utils.logger import setup_logger
from src.config import get_tcn_config
from src.utils.output_standardizer import AnomalyOutputStandardizer

logger = setup_logger(__name__)


# ============================================================================
# TCN ARCHITECTURE V2 - TEMPORAL BOTTLENECK
# ============================================================================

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


# ============================================================================
# DATA PROCESSOR
# ============================================================================

class TCNDataset(Dataset):
    """Dataset para sequências temporais."""
    
    def __init__(self, sequences: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.sequences[idx]


class TCNDataProcessor:
    """Processa dados e cria sequências temporais para TCN."""
    
    def __init__(self) -> None:
        self.cfg = get_tcn_config()
        self.conn = duckdb.connect(':memory:')
        self.scaler = StandardScaler()
        self.feature_cols: List[str] = []
        logger.info("TCNDataProcessor inicializado")

    def load_and_process(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Carregar e processar dados do CSV.
        
        Args:
            start_date: Data inicial (DD/MM/YYYY)
            end_date: Data final (DD/MM/YYYY)
            
        Returns:
            DataFrame processado com features
        """
        logger.info(f"Carregando dados: {start_date} a {end_date}")
        
        # Load CSV
        self.conn.execute(f"""
            CREATE OR REPLACE TABLE raw_data AS 
            SELECT * FROM read_csv(
                '{str(self.cfg.input_file)}',
                sep=';',
                all_varchar=true,
                auto_detect=true
            );
        """)

        # Clean and Filter
        query = f"""
            CREATE OR REPLACE TABLE processed_data AS 
            SELECT 
                id,
                no_doc,
                CASE 
                    WHEN nome_lotacao IS NULL OR nome_lotacao = '' THEN 'AUTO'
                    WHEN len(string_split(nome_lotacao, '/')) > 2 THEN 
                        list_extract(string_split(nome_lotacao, '/'), 1) || '/' || list_extract(string_split(nome_lotacao, '/'), 2)
                    ELSE nome_lotacao 
                END as nome_lotacao,
                "user",
                destino,
                COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE as data_lancto,
                emp,
                CAST(REPLACE(REPLACE(mont_mi, '.', ''), ',', '.') AS DECIMAL(18,2)) as mont_mi,
                doc_tipo
            FROM raw_data
            WHERE (estorno IS NULL OR estorno = '')
              AND emp = '{self.cfg.target_company}'
              AND COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE BETWEEN strptime('{start_date}', '%d/%m/%Y')::DATE AND strptime('{end_date}', '%d/%m/%Y')::DATE;
        """
        self.conn.execute(query)
        
        # Apply Exceptions
        if self.cfg.exceptions:
            logger.info(f"Aplicando {len(self.cfg.exceptions)} regras de exceção")
            for lotacao, data in self.cfg.exceptions:
                self.conn.execute(f"""
                    DELETE FROM processed_data 
                    WHERE nome_lotacao = '{lotacao}' 
                      AND data_lancto = strptime('{data}', '%d/%m/%Y')::DATE
                """)
        
        return self.generate_features()

    def generate_features(self) -> pd.DataFrame:
        """Gerar features de engenharia."""
        logger.info("Gerando features")
        
        query = """
            CREATE OR REPLACE TABLE features AS
            WITH ordered_payments AS (
                SELECT 
                    *,
                    DAY(data_lancto) as day_of_month,
                    LAG(data_lancto, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_date,
                    LAG(data_lancto, 2) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as penultimate_date,
                    LAG(mont_mi, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_amount,
                    ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as payment_rank
                FROM processed_data
            ),
            calculated_diffs AS (
                SELECT 
                    *,
                    (data_lancto - last_date) as days_since_last,
                    (data_lancto - penultimate_date) as days_since_penultimate,
                    AVG(mont_mi) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as rolling_avg_amount,
                    STDDEV(mont_mi) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as rolling_std_amount,
                    AVG(day_of_month) OVER (PARTITION BY nome_lotacao, destino) as avg_day_of_month
                FROM ordered_payments
            )
            SELECT
                id, no_doc, nome_lotacao, "user", destino, data_lancto, mont_mi, doc_tipo, emp,
                COALESCE(days_since_last, -1) as days_since_last_payment,
                COALESCE(days_since_penultimate, -1) as days_since_penultimate_payment,
                ABS(day_of_month - avg_day_of_month) as day_of_month_regularity,
                ABS(COALESCE(days_since_last, 30) - 30) as deviation_from_monthly,
                ABS(COALESCE(days_since_last, 7) - 7) as deviation_from_weekly,
                CASE 
                    WHEN rolling_std_amount IS NULL OR rolling_std_amount = 0 THEN 0 
                    ELSE (mont_mi - rolling_avg_amount) / rolling_std_amount 
                END as amount_z_score,
                CASE 
                    WHEN last_amount IS NULL OR last_amount = 0 THEN 1.0 
                    ELSE mont_mi / last_amount 
                END as ratio_to_last_amount,
                CASE 
                    WHEN rolling_avg_amount IS NULL OR rolling_avg_amount = 0 THEN 0
                    ELSE rolling_std_amount / rolling_avg_amount 
                END as coefficient_of_variation_amount,
                CASE WHEN payment_rank = 1 THEN 1 ELSE 0 END as is_new_destination,
                payment_rank as total_payments_to_dest_so_far,
                CASE WHEN doc_tipo IN ('DA', 'DO', 'GR') THEN 1 ELSE 0 END as doc_manual,
                CASE WHEN doc_tipo IN ('LN', 'LC', 'NP') THEN 1 ELSE 0 END as doc_auto
            FROM calculated_diffs;
        """
        self.conn.execute(query)
        
        df = self.conn.execute("SELECT * FROM features").fetchdf()
        
        # Handle NaNs
        num_cols = df.select_dtypes(include=['number']).columns
        df[num_cols] = df[num_cols].fillna(0)
        
        # Add Log Amount (with inf protection)
        df['log_mont_mi'] = np.log1p(np.maximum(df['mont_mi'], 1e-10))
        df['ratio_to_last_amount'] = np.log1p(np.maximum(df['ratio_to_last_amount'], 1e-10))
        df['amount_z_score'] = df['amount_z_score'].clip(-10, 10)
        
        # Replace any remaining inf/-inf with 0
        for col in df.columns:
            if df[col].dtype in ['float64', 'float32']:
                df[col] = df[col].replace([np.inf, -np.inf], 0)
        
        # Define feature columns
        exclude_cols = ['id', 'no_doc', 'nome_lotacao', 'user', 'destino', 'data_lancto', 'emp', 'doc_tipo', 'mont_mi']
        self.feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        logger.info(f"Features geradas: {df.shape[0]} linhas, {len(self.feature_cols)} features")
        return df

    def create_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Criar sequências temporais para TCN.
        
        Args:
            df: DataFrame com features
            
        Returns:
            Tupla (sequences, scaled_features)
        """
        logger.info(f"Criando sequências de tamanho {self.cfg.sequence_length}")
        
        features = df[self.feature_cols].values
        scaled_features = self.scaler.fit_transform(features)
        
        sequences = []
        
        if len(scaled_features) < self.cfg.sequence_length:
            # Pad if too short
            padding = np.zeros((self.cfg.sequence_length - len(scaled_features), scaled_features.shape[1]))
            seq = np.vstack([padding, scaled_features])
            sequences.append(seq)
        else:
            for i in range(len(scaled_features) - self.cfg.sequence_length + 1):
                seq = scaled_features[i:i+self.cfg.sequence_length]
                sequences.append(seq)
        
        logger.info(f"Criadas {len(sequences)} sequências")
        return np.array(sequences), scaled_features

    def load_scaler(self) -> bool:
        """
        Carregar parâmetros do scaler salvos.
        
        Returns:
            True se scaler foi carregado, False caso contrário
        """
        metadata_path = self.cfg.model_dir / 'scaler_metadata.json'
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                self.scaler.mean_ = np.array(metadata['scaler_mean'])
                self.scaler.scale_ = np.array(metadata['scaler_scale'])
                logger.info(f"Parâmetros do scaler carregados: {metadata_path}")
                return True
            except Exception as e:
                logger.warning(f"Erro ao carregar parâmetros do scaler: {e}")
                return False
        return False

    def get_train_loader(self) -> Tuple[DataLoader, DataLoader, pd.DataFrame]:
        """Obter dataloaders de treino e validação."""
        df = self.load_and_process(self.cfg.train_start_date, self.cfg.train_end_date)
        
        # Temporal split
        split_idx = int(len(df) * (1 - self.cfg.val_split_ratio))
        train_df = df.iloc[:split_idx].copy()
        val_df = df.iloc[split_idx:].copy()
        
        logger.info(f"Treino: {len(train_df)} registros, Validação: {len(val_df)} registros")
        
        # Create sequences
        train_sequences, _ = self.create_sequences(train_df)
        val_sequences, _ = self.create_sequences(val_df)
        
        train_dataset = TCNDataset(train_sequences)
        val_dataset = TCNDataset(val_sequences)
        
        train_loader = DataLoader(train_dataset, batch_size=self.cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.cfg.batch_size, shuffle=False)
        
        return train_loader, val_loader, train_df

    def get_score_data(self) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
        """
        Obter dados de score com sequências temporais.
        
        Returns:
            Tupla (sequences, df_full, feature_cols)
        """
        logger.info("Carregando dados de score com histórico completo")
        df_full = self.load_and_process(self.cfg.train_start_date, self.cfg.score_end_date)
        
        features = df_full[self.feature_cols].values
        # Usar scaler JÁ TREINADO (sem refittar em dados de score)
        scaled_features = self.scaler.transform(features)
        
        # Pad beginning
        padding = np.zeros((self.cfg.sequence_length - 1, scaled_features.shape[1]))
        padded_features = np.vstack([padding, scaled_features])
        
        # Generate sequences
        sequences = []
        for i in range(len(scaled_features)):
            seq = padded_features[i : i + self.cfg.sequence_length]
            sequences.append(seq)
        
        sequences = np.array(sequences)
        logger.info(f"Sequências de score: {len(sequences)}")
        
        return sequences, df_full, self.feature_cols


# ============================================================================
# TRAINER
# ============================================================================

class TCNTrainer:
    """Treina modelo TCN Autoencoder v2."""
    
    def __init__(self, input_dim: int, device: str = 'cpu'):
        self.cfg = get_tcn_config()
        # Create TCNAutoencoderV2 with config parameters
        self.model = TCNAutoencoderV2(
            input_dim=input_dim,
            sequence_length=self.cfg.sequence_length,
            bottleneck_channels=self.cfg.bottleneck_channels,
            bottleneck_time=self.cfg.bottleneck_time,
            dropout=self.cfg.dropout
        ).to(device)
        self.device = device
        self.criterion = nn.HuberLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)
        logger.info(f"TCNTrainer v2 inicializado (device={device})")
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        """Treinar modelo com early stopping."""
        logger.info(f"Iniciando treinamento: {self.cfg.epochs} epochs")
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.cfg.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_samples = 0
            
            for batch_idx, batch in enumerate(train_loader):
                batch = batch.to(self.device)
                
                # Validate batch for NaN/Inf
                if torch.isnan(batch).any() or torch.isinf(batch).any():
                    logger.warning(f"Batch {batch_idx} contém NaN/Inf. Pulando...")
                    continue
                
                # v2 returns (reconstruction, latent) tuple
                recon, latent = self.model(batch)
                
                # Validate output for NaN/Inf
                if torch.isnan(recon).any() or torch.isinf(recon).any():
                    logger.warning(f"Output no batch {batch_idx} contém NaN/Inf. Pulando...")
                    continue
                
                # Use reconstruction for loss computation
                loss = self.criterion(recon, batch)
                
                # Validate loss
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"Loss no batch {batch_idx} é NaN/Inf. Pulando...")
                    continue
                
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping with 0.0 means no clipping (new config)
                if self.cfg.gradient_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clip)
                    if grad_norm > 1.0:
                        logger.debug(f"Gradient norm alto: {grad_norm:.4f}")
                
                self.optimizer.step()
                
                train_loss += loss.item() * batch.size(0)
                train_samples += batch.size(0)
                
            avg_train_loss = train_loss / train_samples if train_samples > 0 else 0
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            val_samples = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(self.device)
                    
                    # Validate batch
                    if torch.isnan(batch).any() or torch.isinf(batch).any():
                        continue
                    
                    # v2 returns (reconstruction, latent) tuple
                    recon, latent = self.model(batch)
                    
                    # Validate output
                    if torch.isnan(recon).any() or torch.isinf(recon).any():
                        continue
                    
                    # Use reconstruction for loss computation
                    loss = self.criterion(recon, batch)
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    
                    val_loss += loss.item() * batch.size(0)
                    val_samples += batch.size(0)
            
            avg_val_loss = val_loss / val_samples if val_samples > 0 else 0
            
            logger.info(f"Epoch {epoch+1}/{self.cfg.epochs} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check NaN
            if np.isnan(avg_train_loss) or np.isnan(avg_val_loss):
                logger.warning("Loss é NaN. Parando treinamento")
                break
            
            # Scheduler
            self.scheduler.step(avg_val_loss)
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                self.save_model()
                logger.info("Modelo salvo (melhoria na validação)")
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    logger.info(f"Early stopping após {epoch+1} epochs")
                    break
    
    def save_model(self, scaler_mean: Optional[np.ndarray] = None, scaler_scale: Optional[np.ndarray] = None) -> None:
        """Salvar modelo treinado e parâmetros do scaler."""
        self.cfg.model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(self.cfg.model_path))
        logger.debug(f"Modelo salvo: {self.cfg.model_path}")
        
        # Salvar parâmetros do scaler
        if scaler_mean is not None and scaler_scale is not None:
            metadata_path = self.cfg.model_dir / 'scaler_metadata.json'
            metadata = {
                'scaler_mean': scaler_mean.tolist() if isinstance(scaler_mean, np.ndarray) else scaler_mean,
                'scaler_scale': scaler_scale.tolist() if isinstance(scaler_scale, np.ndarray) else scaler_scale
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=4)
            logger.debug(f"Metadados do scaler salvos: {metadata_path}")


# ============================================================================
# SCORER WITH SHAP
# ============================================================================

class TCNScorer:
    """Detecta anomalias e calcula SHAP values usando TCNAutoencoderV2."""
    
    def __init__(self, model: TCNAutoencoderV2, feature_names: List[str]):
        self.cfg = get_tcn_config()
        self.model = model
        self.feature_names = feature_names
        logger.info("TCNScorer v2 inicializado")
    
    def score(self, sequences: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detectar anomalias por reconstruction error.
        
        Args:
            sequences: Array de sequências (N, L, C)
            df: DataFrame original
            
        Returns:
            DataFrame com anomalias e scores
        """
        logger.info(f"Scoring {len(sequences)} sequências")
        device = next(self.model.parameters()).device
        self.model.eval()
        
        # Predict in batches
        dataset = TCNDataset(sequences)
        loader = DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=False)
        
        reconstructions = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                # v2 returns (reconstruction, latent) tuple
                recon, latent = self.model(batch)
                reconstructions.append(recon.cpu().numpy())
        
        reconstructions = np.vstack(reconstructions)
        
        # Calculate reconstruction error (MSE per sample)
        # Bottleneck is (batch, 16, 5) for latent, reconstruction is (batch, 30, 12)
        mse = np.mean((sequences - reconstructions) ** 2, axis=(1, 2))
        
        # Add to dataframe
        df_score = df.copy()
        df_score['reconstruction_error'] = mse
        df_score['anomaly_score'] = mse
        
        # Anomaly threshold (99th percentile)
        threshold = np.percentile(mse, 99)
        df_score['is_anomaly'] = (mse > threshold).astype(int)
        
        anomalies = df_score[df_score['is_anomaly'] == 1].copy()
        logger.info(f"Detectadas {len(anomalies)} anomalias (threshold={threshold:.6f})")
        
        # Calculate SHAP for all anomalies (using positional indices to avoid mismatch)
        if len(anomalies) > 0:
            anomaly_positions = df_score.index.get_indexer(anomalies.index)
            # Filter out any invalid positions (-1) just in case
            anomaly_positions = [int(pos) for pos in anomaly_positions if pos >= 0]
            shap_values = self._calculate_shap(sequences, anomaly_positions)
            if shap_values is not None:
                for i, feature in enumerate(self.feature_names):
                    if i < shap_values.shape[1]:
                        anomalies[f'shap_{feature}'] = shap_values[:, i]
        
        return anomalies
    
    def _calculate_shap(self, sequences: np.ndarray, anomaly_indices: List[int]) -> Optional[np.ndarray]:
        """
        Calcular SHAP values para todas as anomalias usando v2.
        
        Args:
            sequences: Todas as sequências
            anomaly_indices: Índices posicionais das anomalias (baseado em df_score)
            
        Returns:
            SHAP values (N, C) ou None
        """
        try:
            import shap  # Import only when needed
            logger.info(f"Calculando SHAP values para {len(anomaly_indices)} anomalias")
            
            # Use small background sample
            background_indices = np.random.choice(len(sequences), min(10, len(sequences)), replace=False)
            background = sequences[background_indices]
            
            # Prepare sequences for SHAP
            N, L, C = background.shape
            background_flat = background.reshape(background.shape[0], -1)
            
            # Wrapper function for v2 (uses reconstruction from tuple)
            def model_predict(data_flat: np.ndarray) -> np.ndarray:
                data_reshaped = data_flat.reshape(-1, L, C)
                data_tensor = torch.FloatTensor(data_reshaped).to(next(self.model.parameters()).device)
                with torch.no_grad():
                    recon, latent = self.model(data_tensor)  # v2 returns tuple
                return recon[:, -1, :].cpu().numpy()
            
            # KernelExplainer
            explainer = shap.KernelExplainer(model_predict, background_flat)
            
            # Calculate SHAP for ALL anomalies
            data_to_explain = sequences[anomaly_indices]
            data_flat = data_to_explain.reshape(data_to_explain.shape[0], -1)
            
            shap_values_flat = explainer.shap_values(data_flat, nsamples=100)
            
            # Aggregate SHAP values
            if isinstance(shap_values_flat, list):
                total_shap_flat = np.zeros_like(shap_values_flat[0])
                for sv in shap_values_flat:
                    total_shap_flat += np.abs(sv)
                total_shap = total_shap_flat.reshape(-1, L, C)
            else:
                if len(shap_values_flat.shape) == 3:
                    total_shap_flat = np.sum(np.abs(shap_values_flat), axis=2)
                else:
                    total_shap_flat = np.abs(shap_values_flat)
                total_shap = total_shap_flat.reshape(-1, L, C)
            
            # Average over time
            shap_values = np.mean(total_shap, axis=1)
            logger.info(f"SHAP calculado para {len(anomaly_indices)} anomalias")
            return shap_values
            
        except Exception as e:
            logger.warning(f"Erro ao calcular SHAP: {e}")
            return None


# ============================================================================
# RESULTS EXPORTER
# ============================================================================

class ResultsExporter:
    """Exporta resultados de anomalias."""
    
    def __init__(self) -> None:
        self.cfg = get_tcn_config()
        logger.info("ResultsExporter inicializado")
    
    def export(self, df: pd.DataFrame) -> None:
        """
        Exportar anomalias para CSV e DuckDB.
        
        Args:
            df: DataFrame com anomalias
        """
        if df.empty:
            logger.warning("Nenhuma anomalia para exportar")
            return
        
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        
        logger.info(f"Exportando {len(df)} anomalias")
        
        # Standardize output
        export_df = AnomalyOutputStandardizer.standardize_output(df, 'tcn')
        
        # Export CSV
        AnomalyOutputStandardizer.export_standardized(export_df, self.cfg.output_csv, format='csv')
        logger.info(f"CSV exportado: {self.cfg.output_csv}")
        
        # Export DuckDB
        con = duckdb.connect(str(self.cfg.output_duckdb))
        try:
            con.execute("CREATE OR REPLACE TABLE tcn_anomalies AS SELECT * FROM export_df")
            logger.info(f"DuckDB exportado: {self.cfg.output_duckdb}")
        except Exception as e:
            logger.error(f"Erro ao exportar DuckDB: {e}")
            raise
        finally:
            con.close()
        
        logger.info("Exportação concluída")
