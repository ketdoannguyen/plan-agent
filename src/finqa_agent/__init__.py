"""Financial QA Evaluation Pipeline.

This module provides a LangGraph-based pipeline for evaluating
financial question answering using three parallel generation strategies and evaluation.
"""

from .config import (
    get_openrouter_config,
    get_gemini_config,
    get_graph_config,
)
from .graph import graph
from .prompts import (
    get_generation_prompts,
    get_finqa_zero_shot_prompt,
    get_finqa_simple_plan_prompt,
    get_finqa_extend_plan_prompt,
    get_finqa_grader_prompt,
)
from .state import AgentState
from .utils import load_dataset, save_results, setup_openrouter_client, setup_gemini_client

__all__ = [
    "graph",
    "AgentState",
    "get_openrouter_config",
    "get_gemini_config",
    "get_graph_config",
    "get_generation_prompts",
    "get_finqa_zero_shot_prompt",
    "get_finqa_simple_plan_prompt",
    "get_finqa_extend_plan_prompt",
    "get_finqa_grader_prompt",
    "load_dataset",
    "save_results",
    "setup_openrouter_client",
    "setup_gemini_client",
]
