# doc_config_autoencoder.md

Última versão em: 28/09/2026

## Configuração - Autoencoder

### Contexto

Parametros de treino e inferencia do autoencoder denso com embeddings treinados de destino e area_depto.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| AUTOENCODER_CONFIG.device | cpu | dispositivo de execução | define backend torch | ambiente atual sem GPU dedicada | PyTorch docs |
| AUTOENCODER_CONFIG.random_state | 67 | semente global | reproducibilidade | auditoria | PyTorch randomness |
| AUTOENCODER_CONFIG.score_batch_size | 32768 | lote de inferencia | maior -> mais throughput e memoria | equilibrio memoria/tempo | Decisão de dominio |
| AUTOENCODER_CONFIG.shap_sample | 200 | amostra de background SHAP | maior -> explicacao mais estavel e mais custo | explicabilidade operacional | SHAP docs |
| AUTOENCODER_CONFIG.train_num_workers | 0 | workers do DataLoader; 0 = fatiamento de tensores residentes no próprio processo (sem spawn/IPC) | workers só compensam quando __getitem__ é caro (I/O) | não é o caso aqui (comentário em config.py) | PyTorch DataLoader |
| AUTOENCODER_CONFIG.torch_num_threads | TORCH_NUM_THREADS (= N_JOBS) | threads do torch por processo | maior -> mais paralelismo, risco de oversubscription | ver N_JOBS em doc_config_global | PyTorch docs |
| AUTOENCODER_CONFIG.batch_progress | False | barra de progresso por lote | só exibição | - | Decisão de dominio |
| AUTOENCODER_CONFIG.log_epoch_metrics | True | registra métricas por época | só log | rastreabilidade do treino | Decisão de dominio |
| AUTOENCODER_CONFIG.warm_start | False | carrega os pesos de AUTOENCODER_MODEL_PATH antes do treino | True reaproveita pesos quando o checkpoint existe e é compatível | sem checkpoint ou incompatível: treino do zero com motivo em `warm_start_fallback_reason` | Decisão de dominio |
| AUTOENCODER_CONFIG.strict_warm_start | False | falha em vez de treinar do zero quando o warm start não é possível | True -> RuntimeError em checkpoint sem state_dict ou pesos incompatíveis | auditoria de continuidade do modelo | Decisão de dominio |
| AUTOENCODER_CONFIG.batch_size | 4096 | lote de treino | maior -> melhor throughput | limite de memoria | Decisão de dominio |
| AUTOENCODER_CONFIG.noise_std | 0.05 | ruido gaussiano | regularizacao | robustez a variacoes locais | Denoising AE |
| AUTOENCODER_CONFIG.noise_fraction_train | 0.1 | fracao de treino com ruido | regularizacao parcial | nao degradar todo batch | Decisão de dominio |
| AUTOENCODER_CONFIG.noise_resample_each_epoch | True | True: ruído novo por lote/época; False: ruído fixo por amostra (gerado uma vez com seed) | regularização mais variada | regularização mais variada | Denoising AE |
| AUTOENCODER_CONFIG.dropout_rate | 0.20 | dropout no encoder | combate overfit | robustez | Deep Learning practice |
| AUTOENCODER_CONFIG.learning_rate | 1e-3 | passo de otimização | maior -> convergencia rápida/instavel | baseline AdamW | PyTorch AdamW |
| AUTOENCODER_CONFIG.weight_decay | 5e-4 | regularizacao L2 | maior -> mais suavizacao | generalização | AdamW |
| AUTOENCODER_CONFIG.scheduler_factor | 0.3 | fator de reducao LR | menor -> reducao mais forte | ajuste fino | ReduceLROnPlateau |
| AUTOENCODER_CONFIG.scheduler_patience | 3 | paciencia do scheduler | maior -> menos reducoes | estabilidade | ReduceLROnPlateau |
| AUTOENCODER_CONFIG.early_stopping_patience | 6 | paciencia early stop (>= scheduler_patience + 2) | o LR e reduzido na 4a epoca sem melhora e ainda ha 2 epocas com LR reduzido antes de parar | evita overfit prolongado sem parar antes de testar o LR menor | Decisão de dominio (teste `test_early_stopping_patience_leaves_epochs_with_reduced_lr`) |
| AUTOENCODER_CONFIG.epochs | 100 | maximo de epocas | teto operacional | controle de tempo | Decisão de dominio |
| AUTOENCODER_CONFIG.layer_dims | [16, 8] | largura encoder/decoder (entrada derivada = scalar_dim + 2 x EMBEDDING_DIM) | controla capacidade | baseline compacto | Arquitetura projeto |
| AUTOENCODER_CONFIG.bottleneck_dim | 6 | gargalo latente | menor -> maior compressão | assinatura de normalidade | Arquitetura projeto |
| AUTOENCODER_CONFIG.standardize_features | True | padronização por feature (média/desvio do treino, persistidos no .pt) antes do encoder | False -> erro de reconstrução dominado por features de maior escala (ex.: dias_ultimo) | comentário em config.py | Decisão de dominio |
| AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | nivel para quantil de threshold | menor -> threshold mais extremo | corresponde a 0,5% superior | Decisão de dominio |
| AUTOENCODER_OOV_TRAIN_RATE | 0.01 | fração das linhas de cada lote de treino com destino/area_depto trocadas por OOV | maior -> embedding OOV mais treinado, menos sinal das categorias | treina o embedding OOV | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes de arquitetura/otimização exigem retreino completo do modulo e atualização dos dicts de embedding.
2. Alteracoes no significance level alteram threshold; devem ser avaliadas via log de drift.
3. Revalidar SHAP e cobertura de testes apos qualquer ajuste estrutural.
