"""
Módulo para processamento assíncrono e background tasks.
Permite executar operações longas sem bloquear a aplicação.
"""

import asyncio
import time
from typing import Callable, Any, Optional, List, Coroutine
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import wraps
import threading
from dataclasses import dataclass
from datetime import datetime


@dataclass
class TaskResult:
    """Resultado de uma tarefa executada."""
    
    task_id: str
    status: str  # "pending", "running", "completed", "error"
    result: Optional[Any] = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration_seconds: Optional[float] = None


class TaskManager:
    """Gerenciador de tarefas background."""
    
    def __init__(self, max_workers: int = 4):
        """
        Inicializar gerenciador.
        
        Args:
            max_workers: Número máximo de workers simultâneos
        """
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.tasks: dict[str, TaskResult] = {}
        self._counter = 0
    
    def _generate_task_id(self) -> str:
        """Gerar ID único para tarefa."""
        self._counter += 1
        return f"task_{self._counter}_{int(time.time() * 1000)}"
    
    def submit(self, func: Callable, *args, task_id: Optional[str] = None, **kwargs) -> str:
        """
        Submeter tarefa para execução em background.
        
        Args:
            func: Função a executar
            task_id: ID customizado para tarefa (opcional)
            *args, **kwargs: Argumentos da função
        
        Returns:
            ID da tarefa
        """
        if task_id is None:
            task_id = self._generate_task_id()
        
        # Criar resultado
        task_result = TaskResult(
            task_id=task_id,
            status="pending",
            start_time=datetime.now()
        )
        self.tasks[task_id] = task_result
        
        # Submeter execução
        def _run():
            try:
                task_result.status = "running"
                result = func(*args, **kwargs)
                task_result.result = result
                task_result.status = "completed"
            except Exception as e:
                task_result.error = str(e)
                task_result.status = "error"
            finally:
                task_result.end_time = datetime.now()
                if task_result.start_time:
                    delta = task_result.end_time - task_result.start_time
                    task_result.duration_seconds = delta.total_seconds()
        
        self.executor.submit(_run)
        return task_id
    
    def get_result(self, task_id: str) -> Optional[TaskResult]:
        """Obter resultado de uma tarefa."""
        return self.tasks.get(task_id)
    
    def is_done(self, task_id: str) -> bool:
        """Verificar se tarefa foi completada."""
        task = self.tasks.get(task_id)
        if task is None:
            return False
        return task.status in ("completed", "error")
    
    def wait_for(self, task_id: str, timeout: Optional[float] = None) -> TaskResult:
        """Aguardar conclusão de uma tarefa."""
        start = time.time()
        
        while not self.is_done(task_id):
            if timeout and (time.time() - start) > timeout:
                raise TimeoutError(f"Tarefa {task_id} expirou")
            time.sleep(0.1)
        
        return self.tasks[task_id]
    
    def list_tasks(self) -> List[TaskResult]:
        """Listar todas as tarefas."""
        return list(self.tasks.values())
    
    def shutdown(self, wait: bool = True) -> None:
        """Encerrar gerenciador de tarefas."""
        self.executor.shutdown(wait=wait)


class AsyncProcessor:
    """Processador assíncrono usando asyncio."""
    
    @staticmethod
    async def process_batch(
        items: List[Any],
        async_func: Callable,
        batch_size: int = 10
    ) -> List[Any]:
        """
        Processar lista de itens de forma assíncrona em lotes.
        
        Args:
            items: Lista de itens a processar
            async_func: Função assíncrona para processar cada item
            batch_size: Tamanho do lote
        
        Returns:
            Lista com resultados
        """
        results = []
        
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            batch_results = await asyncio.gather(
                *[async_func(item) for item in batch],
                return_exceptions=True
            )
            results.extend(batch_results)
        
        return results
    
    @staticmethod
    def run_async(coro: Coroutine) -> Any:
        """
        Executar coroutine e retornar resultado.
        
        Args:
            coro: Coroutine a executar
        
        Returns:
            Resultado da coroutine
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def async_task(func: Callable) -> Callable:
    """
    Decorator para executar função em background sem bloquear.
    
    Example:
        @async_task
        def long_running_task():
            time.sleep(10)
            return "done"
        
        task_id = long_running_task()
        # Função retorna imediatamente com ID da tarefa
    """
    
    @wraps(func)
    def wrapper(*args, **kwargs) -> str:
        manager = TaskManager()
        task_id = manager.submit(func, *args, **kwargs)
        wrapper.task_manager = manager  # type: ignore
        wrapper.task_id = task_id  # type: ignore
        return task_id
    
    return wrapper


def parallel_execution(functions: List[Callable]) -> List[Any]:
    """
    Executar múltiplas funções em paralelo usando threads.
    
    Args:
        functions: Lista de funções a executar
    
    Returns:
        Lista com resultados de cada função
    """
    with ThreadPoolExecutor(max_workers=len(functions)) as executor:
        futures = [executor.submit(func) for func in functions]
        return [future.result() for future in futures]


# Instância global de task manager
default_task_manager = TaskManager()
