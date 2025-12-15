"""Configuration settings for Financial QA evaluation agent.

This module centralizes all configuration parameters for easy management
and customization without modifying the core code.
"""

from typing import Dict, Any


# Data Processing Configuration
N_SAMPLES = 100
DEFAULT_BATCH_SIZE = 5

# API Configuration - Primary Generation Model (OpenRouter)
OPENROUTER_MODEL_NAME = "meta-llama/llama-4-maverick"
OPENROUTER_TEMPERATURE = 0
OPENROUTER_TOP_P = 1
OPENROUTER_SEED = 0  # Fixed seed for reproducibility
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MAX_TOKENS = DEFAULT_BATCH_SIZE*800  # Limit output tokens to prevent long responses

# API Configuration - Secondary Grader Model (Gemini)
GEMINI_MODEL_NAME = "gemini-2.5-flash"
GEMINI_TEMPERATURE = 0.0
GEMINI_TOP_P = 1.0
GEMINI_MAX_TOKENS = 3000  # Limit output tokens for grader

# HTTP Headers Configuration
HTTP_REFERER = "https://github.com/plan-agent"
X_TITLE = "Financial QA Evaluation Agent"

# Retry Configuration
MAX_RETRY_ATTEMPTS = 5
RETRY_MIN_WAIT = 3  # Increased from 2 to 3 seconds
RETRY_MAX_WAIT = 60  # Increased from 30 to 60 seconds
RETRY_BACKOFF_MULTIPLIER = 2.0

# Rate Limiting Configuration
RATE_LIMIT_DELAY = 2  # Delay between API calls in seconds
RATE_LIMIT_BACKOFF_MULTIPLIER = 3.0  # Multiplier for rate limit errors

# Strategy Specific Configuration
EXTEND_PLAN_TIMEOUT = 180  # 3 minutes for initial attempt (increased)
SIMPLE_PLAN_TIMEOUT = 120  # 2 minutes for initial attempt (increased)
ZERO_SHOT_TIMEOUT = 90     # 1.5 minutes for initial attempt (increased)

# Graph Configuration
DEFAULT_RECURSION_LIMIT = 200

# File Configuration
INPUT_FILE = "datasets/finqa.csv"
OUTPUT_FILE = "results/finqa_llama_4_maverick_results_1.xlsx"


def get_openrouter_config() -> Dict[str, Any]:
    """Get OpenRouter API configuration for primary generation model."""
    import os
    return {
        "model_name": OPENROUTER_MODEL_NAME,
        "temperature": OPENROUTER_TEMPERATURE,
        "top_p": OPENROUTER_TOP_P,
        "seed": OPENROUTER_SEED,
        "base_url": OPENROUTER_BASE_URL,
        "api_key": os.getenv("OPENROUTER_API_KEY"),
        "max_tokens": OPENROUTER_MAX_TOKENS,
    }


def get_gemini_config() -> Dict[str, Any]:
    """Get Gemini API configuration for secondary grader model."""
    import os
    return {
        "model_name": GEMINI_MODEL_NAME,
        "temperature": GEMINI_TEMPERATURE,
        "top_p": GEMINI_TOP_P,
        "api_key": os.getenv("GEMINI_API_KEY"),
        "max_tokens": GEMINI_MAX_TOKENS,
    }


def get_graph_config() -> Dict[str, Any]:
    """Get graph configuration."""
    return {"recursion_limit": DEFAULT_RECURSION_LIMIT}
