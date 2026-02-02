import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from src.config import BenfordConfig, get_benford_config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def _benford_first_digit_probs() -> Dict[int, float]:
    """Distribuição teórica para o primeiro dígito (0-9, 0 recebe 0)."""
    probs = {0: 0.0}
    probs.update({d: math.log10(1 + 1 / d) for d in range(1, 10)})
    return probs


def _benford_first_two_digits_probs() -> Dict[int, float]:
    """Distribuição teórica para os dois primeiros dígitos (10-99)."""
    return {n: math.log10(1 + 1 / n) for n in range(10, 100)}


def _benford_second_digit_probs() -> Dict[int, float]:
    """Distribuição teórica para o segundo dígito isolado (0-9)."""
    probs: Dict[int, float] = {}
    for d in range(10):
        probs[d] = sum(math.log10(1 + 1 / (10 * k + d)) for k in range(1, 10))
    return probs


def _extract_first_digit(value: float) -> int:
    """Obter primeiro dígito significativo de um valor numérico."""
    v = abs(value)
    if v == 0:
        return 0
    digits = str(int(v)) if v >= 1 else str(v).replace(".", "").lstrip("0")
    return int(digits[0]) if digits else 0


def _extract_first_two_digits(value: float) -> int:
    """Obter os dois primeiros dígitos significativos; retorna -1 se não existirem."""
    v = abs(value)
    if v < 10:
        return -1
    digits = str(int(v)) if v >= 1 else str(v).replace(".", "").lstrip("0")
    if len(digits) < 2:
        return -1
    return int(digits[:2])


def _extract_second_digit(value: float) -> int:
    """Obter o segundo dígito significativo; retorna -1 se não existir."""
    v = abs(value)
    if v < 10:
        return -1
    digits = str(int(v)) if v >= 1 else str(v).replace(".", "").lstrip("0")
    return int(digits[1]) if len(digits) >= 2 else -1


@dataclass
class BenfordResult:
    label: str
    digit: int
    theoretical: float
    observed: float


class BenfordAnalyzer:
    """Executa análise da Lei de Benford sobre a base de pagamentos."""

    def __init__(self, cfg: BenfordConfig | None = None) -> None:
        self.cfg = cfg or get_benford_config()
        self.input_path = self.cfg.input_file
        self.output_path = self.cfg.output_csv
        self.date_col = self.cfg.col_date
        self.emp_col = self.cfg.col_emp
        self.value_col = self.cfg.col_amount

    def load_data(self) -> pd.DataFrame:
        """Carregar e filtrar dados conforme configuração."""
        if not self.input_path.exists():
            raise FileNotFoundError(f"Arquivo de entrada não encontrado: {self.input_path}")

        logger.info("Carregando base de pagamentos para análise Benford")
        # Usa engine python para autodetectar separador e tolerar CSV grande
        df = pd.read_csv(self.input_path, sep=None, engine="python")

        # Garantir tipos
        if self.date_col not in df.columns or self.emp_col not in df.columns or self.value_col not in df.columns:
            raise KeyError("Colunas necessárias não encontradas na base de pagamentos")

        df[self.date_col] = pd.to_datetime(df[self.date_col], dayfirst=True, errors="coerce")
        start_date = pd.to_datetime(self.cfg.start_date, dayfirst=True)
        end_date = pd.to_datetime(self.cfg.end_date, dayfirst=True)

        mask = (
            (df[self.emp_col] == self.cfg.target_company)
            & (df[self.date_col] >= start_date)
            & (df[self.date_col] <= end_date)
        )
        filtered = df.loc[mask].copy()
        filtered[self.value_col] = pd.to_numeric(filtered[self.value_col], errors="coerce")
        filtered = filtered.dropna(subset=[self.value_col])

        logger.info(
            "Registros filtrados para empresa %s entre %s e %s: %d",
            self.cfg.target_company,
            self.cfg.start_date,
            self.cfg.end_date,
            len(filtered),
        )
        return filtered

    def _observed_first_digit(self, values: Iterable[float]) -> Dict[int, float]:
        digits = [_extract_first_digit(v) for v in values]
        total = len(digits)
        counts = {d: 0 for d in range(10)}
        for d in digits:
            counts[d] = counts.get(d, 0) + 1
        return {d: counts[d] / total if total else 0.0 for d in counts}

    def _observed_first_two_digits(self, values: Iterable[float]) -> Dict[int, float]:
        digits = [_extract_first_two_digits(v) for v in values]
        digits = [d for d in digits if d >= 10]
        total = len(digits)
        counts: Dict[int, int] = {n: 0 for n in range(10, 100)}
        for d in digits:
            counts[d] = counts.get(d, 0) + 1
        return {n: counts[n] / total if total else 0.0 for n in counts}

    def _observed_second_digit(self, values: Iterable[float]) -> Dict[int, float]:
        digits = [_extract_second_digit(v) for v in values]
        digits = [d for d in digits if d >= 0]
        total = len(digits)
        counts = {d: 0 for d in range(10)}
        for d in digits:
            counts[d] = counts.get(d, 0) + 1
        return {d: counts[d] / total if total else 0.0 for d in counts}

    def analyze(self) -> List[BenfordResult]:
        df = self.load_data()
        values = df[self.value_col].tolist()

        theo_first = _benford_first_digit_probs()
        obs_first = self._observed_first_digit(values)

        theo_two = _benford_first_two_digits_probs()
        obs_two = self._observed_first_two_digits(values)

        theo_second = _benford_second_digit_probs()
        obs_second = self._observed_second_digit(values)

        results: List[BenfordResult] = []
        for digit in range(10):
            results.append(
                BenfordResult(
                    label="primeiro_digito",
                    digit=digit,
                    theoretical=theo_first.get(digit, 0.0),
                    observed=obs_first.get(digit, 0.0),
                )
            )

        for digit in range(10, 100):
            results.append(
                BenfordResult(
                    label="segundo_digito",
                    digit=digit,
                    theoretical=theo_two.get(digit, 0.0),
                    observed=obs_two.get(digit, 0.0),
                )
            )

        for digit in range(10):
            results.append(
                BenfordResult(
                    label="segundo_digito_isolado",
                    digit=digit,
                    theoretical=theo_second.get(digit, 0.0),
                    observed=obs_second.get(digit, 0.0),
                )
            )

        return results

    def export(self) -> Path:
        results = self.analyze()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        df_out = pd.DataFrame(
            {
                "label": [r.label for r in results],
                "digit": [r.digit for r in results],
                "theoretical": [r.theoretical for r in results],
                "observed": [r.observed for r in results],
            }
        )
        df_out.to_csv(self.output_path, index=False)
        logger.info("Arquivo Benford gerado em %s", self.output_path)
        return self.output_path


def run_benford() -> Path:
    """Executar a análise Benford usando a configuração padrão."""
    analyzer = BenfordAnalyzer()
    return analyzer.export()
