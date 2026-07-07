"""
hf_config.py - Environment detection and configuration helper.

Handles differences between:
  - local_dev   : Windows machine, no GPU, .env file
  - amd_cloud   : AMD Developer Cloud MI300X, GPU available
  - huggingface : Hugging Face Spaces, SPACE_ID env var set
"""
import os
import sys


def get_fireworks_key() -> str:
    # Try .env file first (local dev)
    key = os.getenv('FIREWORKS_API_KEY', '')
    if key:
        return key
    # Try Hugging Face Secrets (production)
    try:
        import huggingface_hub  # noqa: F401
        key = os.environ.get('FIREWORKS_API_KEY', '')
    except ImportError:
        pass
    return key


def is_gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def get_device_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return 'CPU (no GPU detected)'
    except ImportError:
        return 'CPU (PyTorch not available)'


def get_environment() -> str:
    if os.getenv('SPACE_ID'):
        return 'huggingface'
    elif is_gpu_available():
        return 'amd_cloud'
    else:
        return 'local_dev'


ENV = get_environment()
