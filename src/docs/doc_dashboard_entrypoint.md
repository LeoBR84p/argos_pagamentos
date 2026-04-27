# doc_dashboard_entrypoint.md

Ultima versao em: 25/04/2026

## 1. Objetivo

Definir um entrypoint na raiz do projeto para executar o dashboard Argos com o comando unico:

uv run dashboard.py

## 2. Arquivo

- dashboard.py

## 3. Comportamento

- Monta o caminho absoluto de src/dashboard/main.py.
- Invoca streamlit.web.cli com argv equivalente a:
  - streamlit run src/dashboard/main.py
- Encerra com o mesmo codigo de saida do Streamlit.

## 4. Teste

Arquivo de teste associado:

- tests/test_dashboard_entrypoint.py

Validacao coberta:

- argv montado com streamlit run;
- destino do app apontando para src/dashboard/main.py.
