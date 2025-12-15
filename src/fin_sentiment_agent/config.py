"""Configuration settings for Financial Sentiment Analysis agent.

This module centralizes all configuration parameters for easy management
and customization without modifying the core code.
"""

from typing import Dict, Any


INPUT_FILE = "datasets/financial_sentiment_data.csv"
OUTPUT_FILE = "results/financial_sentiment_gpt_oss_20b_results.csv"

# Data Processing Configuration
N_SAMPLES = 100

# API Configuration
OPENROUTER_MODEL_NAME = "openai/gpt-oss-20b"
OPENROUTER_TEMPERATURE = 0
OPENROUTER_TOP_P = 1.0
OPENROUTER_SEED = 42  # Fixed seed for reproducibility
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# HTTP Headers Configuration
HTTP_REFERER = "https://github.com/plan-agent"
X_TITLE = "Financial Sentiment Analysis Agent"

# Batch Processing Configuration
DEFAULT_BATCH_SIZE = 5

# Retry Configuration
MAX_RETRY_ATTEMPTS = 5
RETRY_MIN_WAIT = 5
RETRY_MAX_WAIT = 30
RETRY_BACKOFF_MULTIPLIER = 2.0

# Graph Configuration
DEFAULT_RECURSION_LIMIT = 200

# File Configuration
DEFAULT_OUTPUT_FORMAT = "xlsx"
SUPPORTED_INPUT_FORMATS = [".csv", ".xlsx", ".xls"]

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def get_openrouter_config() -> Dict[str, Any]:
    """Get OpenRouter API configuration.

    Returns:
        Dictionary with OpenRouter configuration
    """
    import os
    return {
        "model_name": OPENROUTER_MODEL_NAME,
        "temperature": OPENROUTER_TEMPERATURE,
        "top_p": OPENROUTER_TOP_P,
        "seed": OPENROUTER_SEED,
        "base_url": OPENROUTER_BASE_URL,
        "api_key": os.getenv("OPENROUTER_API_KEY"),  # Only API key needs env var
    }


def get_batch_config() -> Dict[str, Any]:
    """Get batch processing configuration.

    Returns:
        Dictionary with batch configuration
    """
    return {
        "default_size": DEFAULT_BATCH_SIZE,
        "n_samples": N_SAMPLES
    }


def get_retry_config() -> Dict[str, Any]:
    """Get retry configuration.

    Returns:
        Dictionary with retry configuration
    """
    return {
        "max_attempts": MAX_RETRY_ATTEMPTS,
        "min_wait": RETRY_MIN_WAIT,
        "max_wait": RETRY_MAX_WAIT,
        "backoff_multiplier": RETRY_BACKOFF_MULTIPLIER
    }


def get_graph_config() -> Dict[str, Any]:
    """Get graph configuration.

    Returns:
        Dictionary with graph configuration
    """
    return {"recursion_limit": DEFAULT_RECURSION_LIMIT}
