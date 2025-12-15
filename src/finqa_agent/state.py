"""State management for Financial QA evaluation pipeline."""

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict):
    """State for the Financial QA evaluation graph.
    
    This state manages batch processing of financial questions and accumulates
    results from three parallel generation strategies and evaluation.
    """

    # Input data (read-only after initialization)
    input_file_path: str
    output_file_path: str
    batch_size: int

    # Current batch processing
    current_batch: List[Dict[str, Any]]  # List of questions in current batch
    all_data: List[Dict[str, Any]]  # All questions from input file
    processed_count: int  # Number of questions processed so far

    # Results from parallel generation strategies
    zero_shot_results: Optional[List[Dict[str, Any]]]
    simple_plan_results: Optional[List[Dict[str, Any]]]
    extend_plan_results: Optional[List[Dict[str, Any]]]

    # Evaluation results for each strategy separately
    zero_shot_evaluations: Optional[List[Dict[str, Any]]]
    simple_plan_evaluations: Optional[List[Dict[str, Any]]]
    extend_plan_evaluations: Optional[List[Dict[str, Any]]]

    # Accumulated results from all batches
    all_final_results: List[Dict[str, Any]]  # Always initialized as empty list

    # Processing status
    is_complete: bool  # Whether all batches have been processed
    error_message: Optional[str]  # Error message if processing failed
