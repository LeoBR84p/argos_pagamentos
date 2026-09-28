# doc_proxy.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/proxy.py
- **Tipo:** Utilitário de infraestrutura (proxy corporativo HTTP/HTTPS) com CLI própria e funções importadas por analyze_ia.py
- **Tempo de execução (benchmark):** não aplicável (configuração de ambiente); o script não registra eventos em `log/pipeline_log.jsonl` [VERIFICAR COM AUTOR]

## 2. Objetivo

Configurar as variáveis de proxy corporativo (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `PROXY` e minúsculas, além de `NO_PROXY`) com credenciais do usuário, sem expor a senha, para que chamadas HTTP externas (Bedrock, em analyze_ia.py) atravessem o proxy.

## 3. Posição no pipeline completo

```text
features.py -> _modelos.py -> outcome_reader.py -> analyze_ia.py (import proxy: configure_proxy*)
                                                   ^
                          python src/proxy.py --run "python src/analyze_ia.py"
```

Dependências: nenhuma etapa anterior. Usado apenas por analyze_ia.py (import) ou como envoltório de linha de comando.

## 4. Dados de entrada

| Fonte | Motivo |
| --- | --- |
| `--user` ou variável `PROXY_USER` ou prompt | Usuário do proxy |
| variável `PROXY_PASSWORD` ou prompt `getpass` | Senha (não ecoa); `--password` é aceito só por compatibilidade, com AVISO de deprecação |
| `--host` / `--port` | Host e porta do proxy (padrões `DEFAULT_HOST` e `DEFAULT_PORT = 8080` definidos no código) |
| `--no-proxy` | `NO_PROXY` (padrão `localhost,127.0.0.1`) |

## 5. Saídas produzidas

| Saída | Conteúdo |
| --- | --- |
| Ambiente do processo filho (`--run`) | Cópia do ambiente atual + variáveis de proxy com credenciais; `PROXY_PASSWORD` removida do filho |
| Ambiente do processo atual (`configure_proxy`, `configure_proxy_interactive`) | Variáveis de proxy aplicadas em `os.environ` (uso por import) |
| Variáveis de usuário do Windows (`--persist`, via `setx`) | Apenas `HTTP_PROXY`/`HTTPS_PROXY` = `http://host:porta` (sem credenciais) e `NO_PROXY` |
| stdout | URL do proxy mascarada (`http://usuario:***@host:porta`) |

## 6. Funcionamento

1. `main()` resolve usuário (argumento, `PROXY_USER` ou prompt) e senha (`_resolve_password`); vazio -> mensagem em stderr e código de saída 2.
2. `_build_proxy_url` monta `http://usuario:senha@host:porta` com `urllib.parse.quote` em usuário e senha.
3. `--persist` chama `_persist_windows_env`: fora do Windows só imprime aviso; no Windows executa `setx` para host:porta e `NO_PROXY` (a senha nunca é persistida).
4. `--run`: `_split_command` divide o comando sem shell (`shlex.split`; no Windows `posix=False` e remoção das aspas de cada token); comando inválido ou vazio -> código 2. `_resolve_executable` troca `python`/`py` pelo interpretador atual (`sys.executable`) e resolve os demais via `shutil.which`. O comando roda com `subprocess.run(..., shell=False, env=_child_env(...))` e o código de saída do filho é devolvido.
5. Sem `--run`: apenas valida e informa que nada foi aplicado.
6. Funções de import: `configure_proxy(user_id, password, host, port, no_proxy, persist)` aplica no processo atual e devolve a URL; `configure_proxy_interactive()` pede usuário e senha (vazio -> `ValueError`) e imprime a URL mascarada.

## 7. Parâmetros relevantes

Não usa src/config.py. Constantes do módulo: `DEFAULT_HOST` (host interno, ver código), `DEFAULT_PORT = 8080`, `DEFAULT_NO_PROXY = "localhost,127.0.0.1"`, `PROXY_ENV_KEYS`, `PASSWORD_ENV = "PROXY_PASSWORD"`, `USER_ENV = "PROXY_USER"`.

## 8. Premissas e limitações

- A senha nunca é gravada em disco nem no ambiente do processo pai quando se usa `--run`.
- `--password` fica visível no histórico do shell e na lista de processos (deprecado).
- `_persist_windows_env` ignora o código de retorno do `setx` (`check=False`).

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_proxy.py | 39 | montagem e máscara da URL, resolução de senha (env/prompt/deprecado), split sem shell (POSIX e Windows), resolução do executável Python, ambiente do filho sem senha, `--persist` sem credenciais, `configure_proxy` e modo interativo |
