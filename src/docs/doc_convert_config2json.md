# doc_convert_config2json.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/convert_config2json.py
- **Tipo:** Utilitário de configuração (exporta src/config.py para JSON e calcula o hash de sincronismo)
- **Tempo de execução (benchmark):** não identificado no pipeline_log.jsonl atual; o script não registra eventos em `log/pipeline_log.jsonl` [VERIFICAR COM AUTOR]

## 2. Objetivo

Gerar `src/config.json` com todos os parâmetros de `src/config.py`, agrupados em bloco global e blocos por modelo, e fornecer o SHA-256 de `config.py` (fins de linha normalizados) que amarra o JSON ao `.py`. `probability.py` confere esse hash; `set_contamination.py` regenera o JSON após editar `config.py`.

## 3. Posição no pipeline completo

```text
config.py --(edição manual ou set_contamination.py)--> convert_config2json.py -> src/config.json
                                                                                   |
                                                    probability.py (_check_config_json_sync)
```

Dependências: `src/config.py` importável.

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| src/config.py (`CONFIG_PATH`) | Carregado como módulo isolado (`spec_from_file_location`) para ler as constantes |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| src/config.json (`OUTPUT_PATH`) | `_meta` (`generator`, `source`, `generated_at`, `description`, `config_sha256`), `globals` e `models` |

## 6. Funcionamento

1. `_load_config_module` executa `config.py` num módulo próprio; falha de spec -> `RuntimeError`.
2. `_partition_constants` percorre os nomes em ordem alfabética e mantém só constantes em maiúsculas que não sejam chamáveis, classes ou módulos:
   - `AUTOENCODER_CONFIG` e `TCN_AUTOENCODER_CONFIG` (dataclasses) viram `models.autoencoder` e `models.tcn_autoencoder` completos;
   - prefixos `ISOFOR_`, `EIF_`, `IK_`, `KNN_`, `FABOD_`, `MCD_`, `GMM_`, `LOF_`, `ECOD_`, `HBOS_`, `COPOD_`, `BENFORDREGRESSION_`, `KDEADAPTIVE_`, `ENSEMBLER_`, `BENFORD_` vão para `models.<grupo>` sem o prefixo e em minúsculas (o primeiro prefixo que casa vence);
   - o restante vai para `globals` em minúsculas; grupos vazios são removidos.
3. `_to_plain_value` converte dataclass/dict/list/tuple/set/Path em tipos JSON (tuplas viram listas; sets ordenados por `str`).
4. `config_text_sha256` calcula SHA-256 com `\r\n` -> `\n`, para o mesmo `config.py` com CRLF (checkout Windows) não ser tratado como alterado. `config_sha256(path)` devolve `None` quando o arquivo não existe ou não pode ser lido.
5. `write_config_json` exige `config.py` existente (`FileNotFoundError`) e grava o JSON (UTF-8, `indent=2`, `ensure_ascii=False`) ao lado do `config.py` ou em `output_path`.
6. `main()` regenera `src/config.json` e imprime o caminho.

## 7. Parâmetros relevantes

Não usa parâmetros específicos; exporta todos os de `src/config.py` (ver `doc_config_*.md`).

## 8. Premissas e limitações

- O JSON é derivado; a fonte de verdade é `config.py` (probability.py lê os valores do import e só verifica o hash).
- Deve ser executado sempre que `config.py` for editado à mão (`set_contamination.py` já o executa).
- Constantes sem prefixo de modelo (ex.: `IQR_MULTIPLIER`, `N_JOBS`, `START_TRAIN`) ficam em `globals`.

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_convert_config2json.py | 33 | partição por prefixo e dataclasses, conversão de tipos, hash com CRLF/LF, arquivo ausente, gravação do JSON e `main()` |
