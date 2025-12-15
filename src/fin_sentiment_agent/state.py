"""State management for Financial Sentiment Analysis evaluation pipeline."""

from typing import Any, Dict, List, Optional, TypedDict


class GraphState(TypedDict):
    """State for the Financial Sentiment Analysis evaluation graph.

    This state manages batch processing of financial texts and accumulates
    results from three parallel classification strategies.
    """

    # Input data (read-only after initialization)
    input_file_path: str
    output_file_path: str
    batch_size: int

    # Current batch processing
    current_batch: List[Dict[str, Any]]  # List of financial texts in current batch
    all_data: List[Dict[str, Any]]  # All financial texts from input file
    processed_count: int  # Number of texts processed so far

    # Results from parallel classification strategies
    zero_shot_results: Optional[List[Dict[str, Any]]]
    simple_plan_results: Optional[List[Dict[str, Any]]]
    extended_plan_results: Optional[List[Dict[str, Any]]]

    # Accumulated results from all batches
    all_final_results: List[Dict[str, Any]]  # Always initialized as empty list

    # Processing status
    is_complete: bool  # Whether all batches have been processed
    error_message: Optional[str]  # Error message if processing failed
