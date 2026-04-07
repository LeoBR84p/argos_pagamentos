from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from analyze_ia import _build_bedrock_client, _extract_text_from_bedrock_response, _prepare_token
from paths import AWS_KEY_PATH


def main() -> None:
    """Entrada simples para validar configuração do cliente Bedrock."""
    result = query_dashboard_ia("Teste de conectividade", context={"source": "dashboard2_main"})
    print(result)


def query_dashboard_ia(
    question: str,
    *,
    context: dict[str, Any],
    model_id: str | None = None,
    region: str | None = None,
    token_file: Path | None = None,
) -> str:
    """Executa consulta ad-hoc ao Bedrock com fallback seguro para indisponibilidade."""
    q = str(question or "").strip()
    if not q:
        return "Pergunta vazia."

    try:
        _prepare_token(_resolve_token_file(token_file))
        client = _build_bedrock_client(region or os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
        model = model_id or os.getenv("BEDROCK_MODEL_ID", "mistral.mistral-large-3-675b-instruct")

        system_prompt = (
            "Voce e um analista contabil-financeiro. "
            "Responda de forma objetiva, sem markdown, focando em risco financeiro, consenso de modelos e proximos passos de auditoria."
        )
        prompt_user = (
            f"Contexto:\n{json.dumps(context, ensure_ascii=False, default=str)}\n\n"
            f"Pergunta:\n{q}"
        )
        response = client.converse(
            modelId=model,
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [{"text": prompt_user}],
                }
            ],
            inferenceConfig={"temperature": 0.1, "topP": 0.9, "maxTokens": 700},
        )

        parsed = _extract_text_from_bedrock_response(response)
        return parsed or "Resposta vazia do modelo."
    except Exception as exc:
        return f"IA indisponivel no momento: {exc}"


def _resolve_token_file(token_file: Path | None) -> Path | None:
    """Resolve caminho da chave AWS com fallback em root de runtime e diretório atual."""
    candidates: list[Path] = []
    if token_file is not None:
        candidates.append(token_file)
    candidates.extend([AWS_KEY_PATH, Path.cwd() / "aws.key"])

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand.resolve())
        if key in seen:
            continue
        seen.add(key)
        if cand.exists():
            return cand

    return token_file or AWS_KEY_PATH


if __name__ == "__main__":
    main()
