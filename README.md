# Argos Pagamentos

Detecção de pagamentos atípicos (SAP FBL1N) com um ensemble de 15 modelos
de anomalia, Benford, cálculo de probabilidade conjunta (Wi, k, ScoreR),
análise com IA e planilha de resultados para a equipe.

O passo a passo completo está em [readme_v2.md](readme_v2.md). Para guardar uma versão do treino e retreinar com outro período sem score, veja a seção "Versões de treino" do readme_v2.md.

## Ambiente

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\activate
```

Dependências fixadas em `pyproject.toml` e `requirements.txt` (Python da
`.python-version`). O `pywin32` só é instalado no Windows: ele é usado pela
ingestão para automatizar o SAP GUI.

## Resumo do fluxo

1. Ajuste `src/config.py` (períodos de treino e score, parâmetros da
   extração SAP) e rode `python src/convert_config2json.py`.
2. Ingestão manual, com o SAP aberto:

   ```powershell
   # FBL1N -> input/base_pagamentos_raw.parquet
   python src/ingestion.py
   # input/users/*.xlsx -> input/processed/base_users.parquet
   python src/base_users.py
   python src/base_users.py --squash
   # destinos novos -> input/processed/base_bp.parquet
   python src/base_bp.py
   # nome, termo e cpf_cnpj via transação BP
   python src/base_bp.py --updatesap
   ```

3. Pipeline orquestrado (começa em `features` e exige a base de pagamentos
   e a base de usuários):

   ```powershell
   python src/run_pipeline.py full --to analyze_embedding
   python src/run_pipeline.py full --from set_embedding `
       --to analyze_contamination --decisions-embedding <arquivo.json>
   python src/run_pipeline.py full --from set_contamination `
       --decisions-contamination <arquivo.json>
   ```

4. Análise com IA e planilha:

   ```powershell
   python src/proxy.py --run "python src/analyze_ia.py"
   python src/export_xlsx.py
   ```

## Testes

```powershell
python -m pytest
python tests/run_smoke_tests.py
python tests/run_unit_tests.py
```
