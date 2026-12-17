"""Run jobs on Kaggle (GPU or long CPU work) from the command line. See AGENTS.md."""

from .executor import KaggleKernelExecutor
from .models import KernelConfig, RunStatus

__all__ = ["KaggleKernelExecutor", "KernelConfig", "RunStatus"]
