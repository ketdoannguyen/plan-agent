"""Financial Sentiment Analysis evaluation pipeline using LangGraph.

This module defines a LangGraph workflow that evaluates three different
prompting strategies for Financial Sentiment Analysis using batch processing.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from loguru import logger

from .node import (
    aggregate_and_evaluate_node,
    extended_plan_inference_node,
    load_data_node,
    parallel_inference_init_node,
    prepare_next_batch_node,
    simple_plan_inference_node,
    zero_shot_inference_node,
)
from .state import GraphState




def create_financial_sentiment_graph() -> StateGraph:
    """Create the Financial Sentiment Analysis evaluation graph.
    
    The graph implements the following workflow:
    1. Load dataset and prepare first batch
    2. Initialize parallel execution for the batch
    3. Run three parallel classification strategies on the batch
    4. Aggregate and evaluate results
    5. Prepare next batch or finish if complete
    6. Loop back to parallel inference for next batch
    
    Returns:
        Compiled StateGraph for Financial Sentiment Analysis evaluation
    """
    # Create the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("load_data", load_data_node)
    workflow.add_node("parallel_inference_init", parallel_inference_init_node)
    workflow.add_node("zero_shot_inference", zero_shot_inference_node)
    workflow.add_node("simple_plan_inference", simple_plan_inference_node)
    workflow.add_node("extended_plan_inference", extended_plan_inference_node)
    workflow.add_node("aggregate_and_evaluate", aggregate_and_evaluate_node)
    workflow.add_node("prepare_next_batch", prepare_next_batch_node)
    
    # Define the workflow structure
    # Start with loading data
    workflow.set_entry_point("load_data")
    
    # From load_data, go to parallel inference initialization
    workflow.add_edge("load_data", "parallel_inference_init")
    
    # From parallel_inference_init, fan-out to all three inference nodes
    workflow.add_edge("parallel_inference_init", "zero_shot_inference")
    workflow.add_edge("parallel_inference_init", "simple_plan_inference")
    workflow.add_edge("parallel_inference_init", "extended_plan_inference")
    
    # All three inference nodes converge to aggregate_and_evaluate (fan-in)
    workflow.add_edge("zero_shot_inference", "aggregate_and_evaluate")
    workflow.add_edge("simple_plan_inference", "aggregate_and_evaluate")
    workflow.add_edge("extended_plan_inference", "aggregate_and_evaluate")
    
    # From aggregate_and_evaluate, go to prepare_next_batch
    workflow.add_edge("aggregate_and_evaluate", "prepare_next_batch")
    
    # Conditional edge from prepare_next_batch
    def should_continue(state: GraphState) -> str:
        """Determine whether to continue processing or finish."""
        if state.get("is_complete", False):
            return END
        else:
            # Go back to parallel inference initialization for next batch
            # This preserves all state and just starts parallel execution again
            return "parallel_inference_init"
    
    workflow.add_conditional_edges(
        "prepare_next_batch",
        should_continue,
        {
            END: END,
            "parallel_inference_init": "parallel_inference_init"
        }
    )
    
    return workflow


# Create the compiled graph
graph = create_financial_sentiment_graph().compile(
    name="Financial Sentiment Analysis Evaluation"
    # ✅ Không cần InMemorySaver - đây là one-time batch processing
)
