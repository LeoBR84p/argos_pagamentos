"""
Modelos ARIMA/SARIMA para previsão de pagamentos mensais - v2 com otimizações.
Implementa: validação de dados, fallback simples, busca limitada, detecção de resíduos.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings

from src.utils.logger import setup_logger

logger = setup_logger(__name__)
warnings.filterwarnings('ignore', category=UserWarning)


class SarimaModel:
    """Modelo SARIMA/ARIMA univariado com validações e estratégia otimizada de fitting."""
    
    def __init__(self, series_name: str, config: Any) -> None:
        """Inicializar modelo."""
        self.series_name = series_name
        self.config = config
        self.model = None
        self.results = None
        self.order = None
        self.seasonal_order = None
        self.is_sarima = False
        self.fitted = False
        self.forecast_value = None  # Para séries com dados insuficientes
        
    def _validate_series(self, y: np.ndarray) -> Tuple[bool, str]:
        """
        Validar série. Se inválida, retorna valor fixo para forecast.
        
        Returns: (válida, mensagem)
        """
        n_months = len(y)
        
        # 1. Total é zero
        if np.sum(y) == 0:
            self.forecast_value = 0.0
            return False, "Total zero"
        
        # 2. Últimos 6 meses são zero
        last_n = min(6, n_months)
        if np.sum(y[-last_n:]) == 0:
            self.forecast_value = 0.0
            return False, f"Últimos {last_n} meses zero"
        
        # 3. % de zeros > 80%
        zero_pct = np.sum(y == 0) / len(y)
        if zero_pct > self.config.zero_threshold_pct:
            # Mediana dos últimos 6 não-zero
            nonzero = y[y > 0]
            if len(nonzero) > 0:
                last_nonzero = nonzero[-min(6, len(nonzero)):]
                self.forecast_value = float(np.median(last_nonzero))
            else:
                self.forecast_value = 0.0
            return False, f"Zero pct {zero_pct:.1%}"
        
        return True, "OK"
    
    def _baseline_aic(self, y: np.ndarray) -> float:
        """Calcular AIC baseline (modelo simples AR(1))."""
        try:
            model = SARIMAX(y, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
                          enforce_stationarity=False, enforce_invertibility=False)
            results = model.fit(disp=False, maxiter=100)
            return results.aic
        except:
            return np.inf
    
    def _check_residuals_quality(self, results) -> bool:
        """Verificar qualidade dos resíduos."""
        try:
            resid = results.resid
            if len(resid) < 2:
                return True
            
            # Variância excessiva
            if np.var(resid) > self.config.residual_variance_threshold * np.var(results.fittedvalues + 1e-9):
                return False
            
            # Média não nula
            if np.abs(np.mean(resid)) > self.config.residual_mean_threshold:
                return False
            
            # ACF lag1 forte
            acf_lag1 = np.correlate(resid - np.mean(resid), resid - np.mean(resid), mode='full')[len(resid)-2]
            acf_lag1 /= (np.var(resid) * len(resid) + 1e-9)
            if np.abs(acf_lag1) > self.config.residual_acf_lag1_threshold:
                return False
            
            return True
        except:
            return True
    
    def _try_fallback(self, y: np.ndarray, n_months: int) -> bool:
        """Tentar fallback fixo: (0,1,1) ARIMA e (0,1,1)(1,1,1,12) SARIMA."""
        baseline_aic = self._baseline_aic(y)
        
        # SARIMA fallback
        if n_months >= self.config.sarima_min_months:
            try:
                model = SARIMAX(y, order=(0, 1, 1), seasonal_order=(1, 1, 1, 12),
                              enforce_stationarity=False, enforce_invertibility=False)
                results = model.fit(disp=False, maxiter=200)
                
                # Validar AIC e resíduos
                if (results.aic <= baseline_aic + self.config.fallback_aic_threshold and
                    self._check_residuals_quality(results)):
                    self.model = model
                    self.results = results
                    self.order = (0, 1, 1)
                    self.seasonal_order = (1, 1, 1, 12)
                    self.is_sarima = True
                    logger.debug(f"{self.series_name}: Fallback SARIMA OK, AIC={results.aic:.1f}")
                    return True
            except:
                pass
        
        # ARIMA fallback
        try:
            model = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 0, 0, 0),
                          enforce_stationarity=False, enforce_invertibility=False)
            results = model.fit(disp=False, maxiter=200)
            
            if (results.aic <= baseline_aic + self.config.fallback_aic_threshold and
                self._check_residuals_quality(results)):
                self.model = model
                self.results = results
                self.order = (0, 1, 1)
                self.seasonal_order = (0, 0, 0, 0)
                self.is_sarima = False
                logger.debug(f"{self.series_name}: Fallback ARIMA OK, AIC={results.aic:.1f}")
                return True
        except:
            pass
        
        return False
    
    def _search_limited(self, y: np.ndarray, n_months: int) -> bool:
        """Busca limitada se fallback falhou."""
        best_aic = np.inf
        best_config = None
        
        # SARIMA grid reduzido
        if n_months >= self.config.sarima_min_months:
            for p, d, q in [(0,1,0), (0,1,1), (1,1,0), (1,1,1), (0,2,1), (1,0,1)]:
                for P, D, Q in [(0,1,0), (0,1,1), (1,0,1), (1,1,1)]:
                    try:
                        model = SARIMAX(y, order=(p, d, q), seasonal_order=(P, D, Q, 12),
                                      enforce_stationarity=False, enforce_invertibility=False)
                        results = model.fit(disp=False, maxiter=150)
                        if results.aic < best_aic:
                            best_aic = results.aic
                            best_config = ('SARIMA', (p, d, q), (P, D, Q, 12), model, results)
                    except:
                        continue
        
        # ARIMA grid reduzido
        for p, d, q in [(0,1,0), (0,1,1), (1,1,0), (1,1,1), (1,0,1), (0,2,1)]:
            try:
                model = SARIMAX(y, order=(p, d, q), seasonal_order=(0, 0, 0, 0),
                              enforce_stationarity=False, enforce_invertibility=False)
                results = model.fit(disp=False, maxiter=150)
                if results.aic < best_aic:
                    best_aic = results.aic
                    best_config = ('ARIMA', (p, d, q), (0, 0, 0, 0), model, results)
            except:
                continue
        
        if best_config:
            mtype, order, seasonal, model, results = best_config
            self.model = model
            self.results = results
            self.order = order
            self.seasonal_order = seasonal
            self.is_sarima = (mtype == 'SARIMA')
            logger.debug(f"{self.series_name}: Busca encontrou {mtype} {order}, AIC={results.aic:.1f}")
            return True
        
        return False
    
    def fit(self, y: np.ndarray, n_months: int) -> bool:
        """Ajustar com estratégia otimizada."""
        try:
            # 1. Validar
            valid, msg = self._validate_series(y)
            if not valid:
                logger.debug(f"{self.series_name}: {msg}, forecast={self.forecast_value}")
                self.fitted = True
                return True
            
            # 2. Tentar fallback simples
            if self.config.use_simple_fallback_first:
                if self._try_fallback(y, n_months):
                    self.fitted = True
                    return True
            
            # 3. Busca limitada se fallback falhou
            if self._search_limited(y, n_months):
                self.fitted = True
                return True
            
            # 4. Se tudo falhar, usar zero
            self.forecast_value = 0.0
            self.fitted = True
            logger.warning(f"{self.series_name}: Todos ajustes falharam")
            return True
            
        except Exception as e:
            logger.error(f"{self.series_name}: {e}")
            self.forecast_value = 0.0
            self.fitted = True
            return True
    
    def forecast(self, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gerar previsões."""
        if self.forecast_value is not None:
            val = float(self.forecast_value)
            return np.full(steps, val), np.full(steps, val), np.full(steps, val)
        
        if self.results is None:
            return np.zeros(steps), np.zeros(steps), np.zeros(steps)
        
        try:
            forecast_res = self.results.get_forecast(steps=steps)
            pred = forecast_res.predicted_mean.values
            ci = forecast_res.conf_int(alpha=0.05)
            lower = ci.iloc[:, 0].values
            upper = ci.iloc[:, 1].values
            
            # Proteger contra negativos
            pred = np.maximum(pred, 0)
            lower = np.maximum(lower, 0)
            upper = np.maximum(upper, 0)
            
            return pred, lower, upper
        except:
            return np.zeros(steps), np.zeros(steps), np.zeros(steps)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Informações do modelo."""
        return {
            'model_type': 'SARIMA' if self.is_sarima else 'ARIMA',
            'order': self.order or (0, 1, 1),
            'seasonal_order': self.seasonal_order or (0, 0, 0, 0),
            'aic': self.results.aic if self.results else None,
            'bic': self.results.bic if self.results else None,
            'fitted': self.fitted,
            'forecast_value': self.forecast_value,
        }
