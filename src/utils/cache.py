"""
Sistema de cache para dados da aplicação.
Implementa cache em memória com TTL (time-to-live).
"""

import time
import hashlib
import pickle
from typing import Any, Optional, Callable, Dict
from pathlib import Path
from functools import wraps
import pandas as pd


class DataCache:
    """Cache em memória para dados com suporte a TTL."""
    
    def __init__(self, ttl_seconds: int = 300):
        """
        Inicializar cache.
        
        Args:
            ttl_seconds: Tempo de vida do cache em segundos (default: 5 min)
        """
        self._cache: Dict[str, tuple] = {}
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0
    
    def _generate_key(self, *args, **kwargs) -> str:
        """Gerar chave única a partir de argumentos."""
        key_data = str((args, sorted(kwargs.items())))
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """
        Obter valor do cache.
        
        Args:
            key: Chave do cache
        
        Returns:
            Valor se encontrado e não expirado, None caso contrário
        """
        if key not in self._cache:
            self.misses += 1
            return None
        
        value, timestamp = self._cache[key]
        
        # Verificar expiração
        if time.time() - timestamp > self.ttl_seconds:
            del self._cache[key]
            self.misses += 1
            return None
        
        self.hits += 1
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Armazenar valor no cache.
        
        Args:
            key: Chave do cache
            value: Valor a armazenar
        """
        self._cache[key] = (value, time.time())
    
    def clear(self) -> None:
        """Limpar todo o cache."""
        self._cache.clear()
        self.hits = 0
        self.misses = 0
    
    def size(self) -> int:
        """Obter tamanho do cache."""
        return len(self._cache)
    
    def stats(self) -> Dict[str, Any]:
        """Obter estatísticas do cache."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate": f"{hit_rate:.1f}%",
            "size": self.size(),
            "ttl_seconds": self.ttl_seconds
        }


class DiskCache:
    """Cache em disco para dados persistentes."""
    
    def __init__(self, cache_dir: str = "cache", ttl_seconds: int = 3600):
        """
        Inicializar cache em disco.
        
        Args:
            cache_dir: Diretório para armazenar cache
            ttl_seconds: Tempo de vida do cache em segundos (default: 1 hora)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.ttl_seconds = ttl_seconds
    
    def _generate_filename(self, key: str) -> Path:
        """Gerar nome de arquivo para chave."""
        return self.cache_dir / f"{key}.cache"
    
    def get(self, key: str) -> Optional[Any]:
        """
        Obter valor do cache em disco.
        
        Args:
            key: Chave do cache
        
        Returns:
            Valor se encontrado e não expirado
        """
        cache_file = self._generate_filename(key)
        
        if not cache_file.exists():
            return None
        
        # Verificar expiração
        mtime = cache_file.stat().st_mtime
        if time.time() - mtime > self.ttl_seconds:
            cache_file.unlink()
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    
    def set(self, key: str, value: Any) -> None:
        """Armazenar valor no cache em disco."""
        cache_file = self._generate_filename(key)
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(value, f)
        except Exception as e:
            print(f"[WARNING] Erro ao salvar cache: {e}")
    
    def clear(self) -> None:
        """Limpar todo o cache em disco."""
        for cache_file in self.cache_dir.glob("*.cache"):
            cache_file.unlink()
    
    def size(self) -> int:
        """Obter número de arquivos em cache."""
        return len(list(self.cache_dir.glob("*.cache")))


# Instância global de cache
_memory_cache = DataCache(ttl_seconds=300)


def cache_dataframe(ttl_seconds: int = 300) -> Callable:
    """
    Decorator para cachear resultado de funções que retornam DataFrames.
    
    Args:
        ttl_seconds: Tempo de vida do cache
    
    Example:
        @cache_dataframe(ttl_seconds=600)
        def load_data():
            return pd.read_csv('data.csv')
    """
    cache = DataCache(ttl_seconds=ttl_seconds)
    
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Gerar chave baseada na função e argumentos
            key_data = f"{func.__name__}_{str(args)}_{str(kwargs)}"
            cache_key = hashlib.md5(key_data.encode()).hexdigest()
            
            # Tentar obter do cache
            result = cache.get(cache_key)
            if result is not None:
                print(f"[CACHE] Cache hit para {func.__name__}")
                return result
            
            # Executar função e cachear resultado
            print(f"[CACHE] Cache miss para {func.__name__}, executando...")
            result = func(*args, **kwargs)
            cache.set(cache_key, result)
            
            return result
        
        # Adicionar métodos de cache ao wrapper
        wrapper.clear_cache = cache.clear  # type: ignore
        wrapper.cache_stats = cache.stats  # type: ignore
        
        return wrapper
    
    return decorator


def clear_all_caches() -> None:
    """Limpar todos os caches em memória."""
    _memory_cache.clear()


def get_cache_stats() -> Dict[str, Any]:
    """Obter estatísticas de cache global."""
    return _memory_cache.stats()
