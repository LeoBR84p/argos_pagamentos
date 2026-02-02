"""
Módulo consolidado para entrada/saída de dados do Autoencoder.
"""

from typing import Tuple, Dict, List, Optional, Any
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import duckdb
import json
import os
import shap
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.utils.logger import setup_logger
from src.utils.cache import cache_dataframe
from src.config import get_autoencoder_config

logger = setup_logger(__name__)


# ============================================================================
# MODEL DEFINITION
# ============================================================================

class Autoencoder(nn.Module):
    """Autoencoder PyTorch com arquitetura simétrica encoder-decoder."""
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_layers: List[int], 
        bottleneck_dim: int, 
        dropout_rate: float
    ) -> None:
        """Inicializar autoencoder.
        
        Args:
            input_dim: Dimensão de entrada
            hidden_layers: Lista de dimensões das camadas ocultas
            bottleneck_dim: Dimensão do bottleneck
            dropout_rate: Taxa de dropout
        """
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        in_dim = input_dim
        for h_dim in hidden_layers:
            encoder_layers.append(nn.Linear(in_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        
        encoder_layers.append(nn.Linear(in_dim, bottleneck_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        in_dim = bottleneck_dim
        reversed_hidden = hidden_layers[::-1]
        
        for h_dim in reversed_hidden:
            decoder_layers.append(nn.Linear(in_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
            
        decoder_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ============================================================================
# DATA PIPELINE
# ============================================================================

class DataPipeline:
    """Pipeline de processamento de dados."""
    
    def __init__(self, input_dir: str = 'input') -> None:
        """Inicializar pipeline.
        
        Args:
            input_dir: Diretório de entrada
        """
        self.cfg = get_autoencoder_config()
        self.input_dir = input_dir
        self.base_db = os.path.join(input_dir, 'dq_basepagamentos.duckdb')
        self.features_db = os.path.join(input_dir, 'dq_features.duckdb')
        self.input_csv = os.path.join(input_dir, 'basepagamentos.csv')
        self.training_data = os.path.join(input_dir, 'training_data.parquet')
        logger.debug(f"DataPipeline inicializado. Input: {input_dir}")

    def convert_csv_to_duckdb(self) -> None:
        """Converter CSV para DuckDB aplicando filtros."""
        logger.info(f"Convertendo {self.input_csv} para {self.base_db}...")
        
        if os.path.exists(self.base_db):
            os.remove(self.base_db)
            logger.debug(f"Removido {self.base_db} existente")

        con = duckdb.connect(self.base_db)
        try:
            con.execute(f"""
                CREATE TEMP TABLE raw_data AS 
                SELECT * FROM read_csv(
                    '{self.input_csv}',
                    sep=';',
                    all_varchar=true,
                    auto_detect=true
                );
            """)
            
            # Usar config unificada
            manual_docs_sql = ", ".join([f"'{x}'" for x in self.cfg.manual_doc_types])

            con.execute(f"""
                CREATE TABLE basepagamentos AS 
                SELECT 
                    id,
                    no_doc,
                    CASE 
                        WHEN nome_lotacao IS NULL OR nome_lotacao = '' THEN 'AUTO'
                        WHEN len(string_split(nome_lotacao, '/')) >= 3 THEN 
                            list_extract(string_split(nome_lotacao, '/'), 1) || '/' || list_extract(string_split(nome_lotacao, '/'), 2)
                        ELSE nome_lotacao 
                    END as nome_lotacao,
                    "user",
                    destino,
                    COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE as data_lancto,
                    emp,
                    CAST(REPLACE(REPLACE(mont_mi, '.', ''), ',', '.') AS DECIMAL(18,2)) as mont_mi,
                    CASE WHEN doc_tipo IN ({manual_docs_sql}) THEN 1 ELSE 0 END as doc_manual,
                    CASE WHEN doc_tipo NOT IN ({manual_docs_sql}) OR doc_tipo IS NULL THEN 1 ELSE 0 END as doc_auto,
                    doc_tipo
                FROM raw_data
                WHERE (estorno IS NULL OR estorno = '')
                  AND emp = '{self.cfg.target_company}'
                  AND COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE 
                      BETWEEN strptime('{self.cfg.train_start_date}', '%d/%m/%Y')::DATE 
                      AND strptime('{self.cfg.train_end_date}', '%d/%m/%Y')::DATE;
            """)
            logger.info("Conversão concluída com sucesso")
        except Exception as e:
            logger.error(f"Erro durante conversão: {e}", exc_info=True)
            raise
        finally:
            con.close()

    def create_features(self) -> None:
        """Gerar features de engenharia."""
        logger.info(f"Gerando features em {self.features_db}...")
        
        if os.path.exists(self.features_db):
            try:
                os.remove(self.features_db)
            except OSError:
                logger.warning(f"Não foi possível remover {self.features_db}")

        con = duckdb.connect(self.features_db)
        try:
            con.execute(f"ATTACH '{self.base_db}' AS source (READ_ONLY)")
            
            query = """
            CREATE TABLE features_training AS
            WITH ordered_payments AS (
                SELECT 
                    *,
                    DAY(data_lancto) as day_of_month,
                    LAG(data_lancto, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_date,
                    LAG(data_lancto, 2) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as penultimate_date,
                    LAG(mont_mi, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_amount,
                    ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as payment_rank
                FROM source.basepagamentos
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
                id, no_doc, nome_lotacao, "user", destino, data_lancto, mont_mi,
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
                doc_manual,
                doc_auto
            FROM calculated_diffs;
            """
            con.execute(query)
            logger.info("Geração de features concluída")
        except Exception as e:
            logger.error(f"Erro ao gerar features: {e}", exc_info=True)
            raise
        finally:
            con.close()

    def export_data(self) -> None:
        """Exportar features para Parquet."""
        logger.info(f"Exportando features para {self.training_data}...")
        con = duckdb.connect(self.features_db, read_only=True)
        try:
            con.execute(f"COPY features_training TO '{self.training_data}' (FORMAT PARQUET)")
            logger.info("Exportação concluída")
        except Exception as e:
            logger.error(f"Erro durante exportação: {e}", exc_info=True)
            raise
        finally:
            con.close()

    def process_scoring_data(self) -> None:
        """Processar dados de scoring."""
        scoring_input = os.path.join(self.input_dir, 'basepagamentos.csv')
        scoring_features_out = os.path.join(self.input_dir, 'scoring_features.parquet')
        
        logger.info(f"Processando dados de scoring de {scoring_input}...")
        
        if not os.path.exists(scoring_input):
            raise FileNotFoundError(f"{scoring_input} não encontrado.")

        con = duckdb.connect(self.features_db)
        try:
            # 1. Carregar dados de scoring
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE raw_scoring AS 
                SELECT * FROM read_csv(
                    '{scoring_input}',
                    sep=';',
                    all_varchar=true,
                    auto_detect=true
                );
            """)
            
            manual_docs_sql = ", ".join([f"'{x}'" for x in self.cfg.manual_doc_types])
            
            # 2. Aplicar filtros
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE scoring_base AS 
                SELECT 
                    id,
                    no_doc,
                    CASE 
                        WHEN nome_lotacao IS NULL OR nome_lotacao = '' THEN 'AUTO'
                        WHEN len(string_split(nome_lotacao, '/')) >= 3 THEN 
                            list_extract(string_split(nome_lotacao, '/'), 1) || '/' || list_extract(string_split(nome_lotacao, '/'), 2)
                        ELSE nome_lotacao 
                    END as nome_lotacao,
                    "user",
                    destino,
                    COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE as data_lancto,
                    emp,
                    CAST(REPLACE(REPLACE(mont_mi, '.', ''), ',', '.') AS DECIMAL(18,2)) as mont_mi,
                    CASE WHEN doc_tipo IN ({manual_docs_sql}) THEN 1 ELSE 0 END as doc_manual,
                    CASE WHEN doc_tipo NOT IN ({manual_docs_sql}) OR doc_tipo IS NULL THEN 1 ELSE 0 END as doc_auto,
                    doc_tipo
                FROM raw_scoring
                WHERE (estorno IS NULL OR estorno = '')
                  AND emp = '{self.cfg.target_company}'
                  AND COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE 
                      BETWEEN strptime('{self.cfg.score_start_date}', '%d/%m/%Y')::DATE 
                      AND strptime('{self.cfg.score_end_date}', '%d/%m/%Y')::DATE;
            """)
            
            # 3. Combinar com histórico
            con.execute(f"ATTACH '{self.base_db}' AS source (READ_ONLY)")
            
            con.execute("""
                CREATE OR REPLACE TEMP TABLE combined_data AS
                SELECT *, 0 as is_new FROM source.basepagamentos
                UNION ALL
                SELECT *, 1 as is_new FROM scoring_base
            """)
            
            # 4. Calcular features (mesma lógica do treino)
            query = """
            CREATE OR REPLACE TEMP TABLE all_features AS
            WITH ordered_payments AS (
                SELECT 
                    *,
                    DAY(data_lancto) as day_of_month,
                    LAG(data_lancto, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_date,
                    LAG(data_lancto, 2) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as penultimate_date,
                    LAG(mont_mi, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_amount,
                    ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as payment_rank
                FROM combined_data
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
                id, no_doc, nome_lotacao, "user", destino, data_lancto, mont_mi,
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
                doc_manual,
                doc_auto,
                emp,
                doc_tipo,
                is_new
            FROM calculated_diffs;
            """
            con.execute(query)
            
            # 5. Filtrar apenas novos dados e exportar
            logger.info(f"Exportando features de scoring para {scoring_features_out}...")
            con.execute(f"""
                COPY (SELECT * EXCLUDE (is_new) FROM all_features WHERE is_new = 1) 
                TO '{scoring_features_out}' (FORMAT PARQUET)
            """)
            logger.info("Processamento de dados de scoring concluído")
            
        except Exception as e:
            logger.error(f"Erro ao processar scoring: {e}", exc_info=True)
            raise
        finally:
            con.close()
    
    def run(self) -> None:
        """Executar pipeline completo de dados."""
        logger.info("Executando pipeline completo de dados")
        self.convert_csv_to_duckdb()
        self.create_features()
        self.export_data()
        logger.info("Pipeline de dados concluído")


# ============================================================================
# MODEL TRAINER
# ============================================================================

class ModelTrainer:
    """Treinador do modelo Autoencoder."""
    
    FEATURE_COLS = [
        'days_since_last_payment',
        'days_since_penultimate_payment',
        'day_of_month_regularity',
        'deviation_from_monthly',
        'deviation_from_weekly',
        'amount_z_score',
        'ratio_to_last_amount',
        'coefficient_of_variation_amount',
        'is_new_destination',
        'total_payments_to_dest_so_far',
        'doc_manual',
        'doc_auto'
    ]
    
    def __init__(self, input_dir: str = 'input', model_dir: str = 'src/models/autoencoder') -> None:
        """Inicializar trainer.
        
        Args:
            input_dir: Diretório de entrada
            model_dir: Diretório do modelo
        """
        self.cfg = get_autoencoder_config()
        self.input_dir = input_dir
        self.model_dir = model_dir
        self.data_path = os.path.join(input_dir, 'training_data.parquet')
        self.model_path = os.path.join(model_dir, 'model_checkpoint.pt')
        self.metadata_path = os.path.join(model_dir, 'training_metadata.json')
        
        # Criar diretório do modelo se não existir
        os.makedirs(model_dir, exist_ok=True)
        
        logger.debug(f"ModelTrainer inicializado. Model dir: {model_dir}")

    def train(self) -> None:
        """Treinar o modelo Autoencoder."""
        logger.info(f"Carregando dados de {self.data_path}...")
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"{self.data_path} não encontrado. Execute pipeline de dados primeiro.")

        df = pd.read_parquet(self.data_path)
        df['data_lancto'] = pd.to_datetime(df['data_lancto'])
        
        # Split de dados
        logger.info("Dividindo dados em treino/validação...")
        if 'data_lancto' in df.columns:
            df = df.sort_values('data_lancto')
            split_idx = int(len(df) * (1 - self.cfg.val_split_ratio))
            train_df = df.iloc[:split_idx]
            val_df = df.iloc[split_idx:]
        else:
            msk = np.random.rand(len(df)) < (1 - self.cfg.val_split_ratio)
            train_df = df[msk]
            val_df = df[~msk]
        
        logger.info(f"Treino: {len(train_df)} registros, Validação: {len(val_df)} registros")
            
        # Normalização
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[self.FEATURE_COLS].fillna(0))
        X_val = scaler.transform(val_df[self.FEATURE_COLS].fillna(0))
        
        train_tensor = torch.FloatTensor(X_train)
        val_tensor = torch.FloatTensor(X_val)
        
        train_loader = DataLoader(
            TensorDataset(train_tensor), 
            batch_size=self.cfg.batch_size, 
            shuffle=True
        )
        
        # Inicializar modelo
        input_dim = len(self.FEATURE_COLS)
        model = Autoencoder(
            input_dim=input_dim,
            hidden_layers=self.cfg.layer_dims,
            bottleneck_dim=self.cfg.bottleneck_dim,
            dropout_rate=self.cfg.dropout_rate
        )
        
        logger.info(f"Modelo inicializado: {input_dim} → {self.cfg.layer_dims} → {self.cfg.bottleneck_dim}")
        
        criterion = nn.HuberLoss()
        optimizer = optim.Adam(
            model.parameters(), 
            lr=self.cfg.learning_rate, 
            weight_decay=self.cfg.weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=self.cfg.scheduler_factor, 
            patience=self.cfg.scheduler_patience
        )
        
        history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Iniciando treinamento por {self.cfg.epochs} épocas...")
        model.train()
        
        for epoch in range(self.cfg.epochs):
            train_loss = 0.0
            
            for batch in train_loader:
                x_batch = batch[0]
                noise = torch.randn_like(x_batch) * self.cfg.noise_std
                x_noisy = x_batch + noise
                
                optimizer.zero_grad()
                output = model(x_noisy)
                loss = criterion(output, x_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * x_batch.size(0)
                
            train_loss /= len(train_loader.dataset)  # type: ignore
            
            # Validação
            model.eval()
            with torch.no_grad():
                val_output = model(val_tensor)
                val_loss = criterion(val_output, val_tensor).item()
            model.train()
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"Época {epoch+1}/{self.cfg.epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_val_loss,
                    'config': {
                        'bottleneck_size': self.cfg.bottleneck_dim,
                        'hidden_layers': self.cfg.layer_dims,
                        'learning_rate': self.cfg.learning_rate,
                        'weight_decay': self.cfg.weight_decay,
                        'batch_size': 32,
                        'epochs': self.cfg.epochs,
                        'noise_level': self.cfg.noise_std,
                        'dropout_rate': self.cfg.dropout_rate
                    },
                    'feature_cols': self.FEATURE_COLS
                }, self.model_path)
                logger.debug(f"Melhor modelo salvo (val_loss: {best_val_loss:.6f})")
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.early_stopping_patience:
                    logger.info(f"Early stopping acionado na época {epoch+1}")
                    break
                    
        logger.info("Treinamento concluído")
        
        # Carregar melhor modelo e calcular métricas
        checkpoint = torch.load(self.model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        with torch.no_grad():
            val_reconstructed = model(val_tensor)
            mse_per_sample = torch.mean((val_tensor - val_reconstructed) ** 2, dim=1).numpy()
        
        # Salvar metadados
        metadata = {
            'config': checkpoint['config'],
            'features': self.FEATURE_COLS,
            'history': history,
            'final_epoch': checkpoint['epoch'],
            'best_val_loss': best_val_loss,
            'scaler_mean': scaler.mean_.tolist() if scaler.mean_ is not None else [],
            'scaler_scale': scaler.scale_.tolist() if scaler.scale_ is not None else [],
            'validation_mse_stats': {
                'mean': float(np.mean(mse_per_sample)),
                'std': float(np.std(mse_per_sample)),
                'min': float(np.min(mse_per_sample)),
                'max': float(np.max(mse_per_sample))
            }
        }
        
        with open(self.metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
            
        logger.info(f"Artefatos salvos: {self.model_path}, {self.metadata_path}")


# ============================================================================
# MODEL SCORER
# ============================================================================

class ModelScorer:
    """Scorer para detectar anomalias com modelo treinado."""
    
    def __init__(
        self, 
        input_dir: str = 'input', 
        model_dir: str = 'src/models/autoencoder', 
        output_dir: str = 'output'
    ) -> None:
        """Inicializar scorer.
        
        Args:
            input_dir: Diretório de entrada
            model_dir: Diretório do modelo
            output_dir: Diretório de saída
        """
        self.cfg = get_autoencoder_config()
        self.input_dir = input_dir
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.data_path = os.path.join(input_dir, 'scoring_features.parquet')
        self.model_path = os.path.join(model_dir, 'model_checkpoint.pt')
        self.metadata_path = os.path.join(model_dir, 'training_metadata.json')
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        logger.debug(f"ModelScorer inicializado. Output: {output_dir}")

    def score(self) -> None:
        """Executar scoring e detectar anomalias."""
        logger.info(f"Carregando modelo de {self.model_path}...")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"{self.model_path} não encontrado. Treine o modelo primeiro.")
            
        try:
            checkpoint = torch.load(self.model_path)
            if 'config' not in checkpoint or 'model_state_dict' not in checkpoint:
                raise KeyError("Checkpoint sem 'config' e 'model_state_dict'")
            config = checkpoint['config']
        except Exception as e:
            logger.error(f"Erro ao carregar checkpoint: {e}", exc_info=True)
            raise

        feature_cols = checkpoint['feature_cols']
        
        # Carregar metadados do scaler
        with open(self.metadata_path, 'r') as f:
            metadata = json.load(f)
            
        scaler_mean = np.array(metadata['scaler_mean'])
        scaler_scale = np.array(metadata['scaler_scale'])
        
        logger.info(f"Carregando dados de scoring de {self.data_path}...")
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"{self.data_path} não encontrado. Execute pipeline de scoring primeiro.")
            
        df = pd.read_parquet(self.data_path)
        logger.info(f"Dados carregados: {len(df)} registros")
        
        # Pré-processamento
        X = df[feature_cols].fillna(0).values
        X_scaled = (X - scaler_mean) / scaler_scale
        X_tensor = torch.FloatTensor(X_scaled)
        
        # Carregar modelo
        input_dim = len(feature_cols)
        model = Autoencoder(
            input_dim=input_dim,
            hidden_layers=config['hidden_layers'],
            bottleneck_dim=config['bottleneck_size'],
            dropout_rate=0.0  # Sem dropout em inferência
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Calcular erro de reconstrução
        logger.info("Calculando erro de reconstrução...")
        with torch.no_grad():
            reconstructed = model(X_tensor)
            mse_per_sample = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()
            
        df['reconstruction_error'] = mse_per_sample
        
        # Filtrar anomalias baseado em significance level
        percentile = 100 * (1 - self.cfg.anomaly_significance_level)
        threshold = np.percentile(mse_per_sample, percentile)
        logger.info(f"Threshold (percentil {percentile:.1f}%): {threshold:.6f}")
        
        anomalies_df = df[df['reconstruction_error'] >= threshold].copy()
        anomalies_df = anomalies_df.sort_values('reconstruction_error', ascending=False)
        logger.info(f"Detectadas {len(anomalies_df)} anomalias ({len(anomalies_df)/len(df)*100:.2f}%)")
        
        if len(anomalies_df) > 0:
            # SHAP para explicabilidade
            logger.info("Calculando SHAP values para anomalias...")
            
            # Background sample
            background = X_tensor[:min(100, len(X_tensor))]
            
            # Função wrapper para SHAP explicar MSE
            def model_loss(data: np.ndarray) -> np.ndarray:
                data_t = torch.FloatTensor(data)
                with torch.no_grad():
                    rec = model(data_t)
                return torch.mean((data_t - rec) ** 2, dim=1).numpy()
                
            # KernelExplainer
            explainer_kernel = shap.KernelExplainer(model_loss, background.numpy())
            
            # Calcular SHAP apenas para anomalias (limite para performance)
            anomalies_sample = anomalies_df.head(min(50, len(anomalies_df)))
            anomalies_tensor = torch.FloatTensor(
                (anomalies_sample[feature_cols].fillna(0).values - scaler_mean) / scaler_scale
            )
            
            shap_values_mse = explainer_kernel.shap_values(anomalies_tensor.numpy())
            
            # Adicionar SHAP values ao dataframe
            for i, col in enumerate(feature_cols):
                # Preencher com 0 para as anomalias não calculadas
                anomalies_df[f'shap_{col}'] = 0.0
                anomalies_df.loc[anomalies_sample.index, f'shap_{col}'] = shap_values_mse[:, i]
            
            logger.info("SHAP values calculados")
                
        # Exportar resultados
        self.export_results(anomalies_df)

    def export_results(self, df: pd.DataFrame) -> None:
        """Exportar resultados em formato padronizado.
        
        Args:
            df: DataFrame com anomalias
        """
        from src.utils.output_standardizer import AnomalyOutputStandardizer
        
        duckdb_out = os.path.join(self.output_dir, 'ae_pagamentos_anomalias.duckdb')
        csv_out = os.path.join(self.output_dir, 'ae_pagamentos_anomalias.csv')
        
        logger.info(f"Exportando para {csv_out}...")
        
        # Padronizar output
        df_std = AnomalyOutputStandardizer.standardize_output(df, 'autoencoder')
        
        # DuckDB
        if os.path.exists(duckdb_out):
            os.remove(duckdb_out)
            
        con = duckdb.connect(duckdb_out)
        try:
            con.execute("CREATE TABLE anomalies AS SELECT * FROM df_std")
            logger.debug(f"Exportado para DuckDB: {duckdb_out}")
        finally:
            con.close()
        
        # CSV
        AnomalyOutputStandardizer.export_standardized(df_std, csv_out, format='csv')
        
        logger.info("Exportação concluída")
