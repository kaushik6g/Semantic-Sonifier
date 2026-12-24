"""
Utility functions for Semantic Sonifier
"""

from .config import config, save_config, load_config
from .logging import logger, setup_logging, TimingLogger
def __getattr__(name):
    if name == "DeviceManager":
        from .device_manager import DeviceManager
        return DeviceManager
    raise AttributeError(name)

__all__ = [
    "config", "save_config", "load_config",
    "logger", "setup_logging", "TimingLogger",
    "DeviceManager"
]
