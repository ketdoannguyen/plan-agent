"""Financial QA evaluation pipeline using LangGraph.

This module defines a LangGraph workflow that evaluates financial question answering
using three parallel generation strategies and evaluation with batch processing.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .node import (
    evaluate_node,
    aggregate_node,
    extend_plan_inference_node,
    load_data_node,
    parallel_inference_init_node,
    prepare_next_batch_node,
    simple_plan_inference_node,
    zero_shot_inference_node,
)
from .state import AgentState


def create_finqa_evaluation_graph() -> StateGraph:
    """Create the Financial QA evaluation graph.
    
    The graph implements a parallel execution workflow:
    1. Load dataset and prepare first batch
    2. Initialize parallel execution for the batch
    3. Run three parallel generation strategies on the batch
    4. Evaluate each strategy separately
    5. Aggregate results from all strategies
    6. Prepare next batch or finish if complete
    7. Loop back to parallel inference for next batch
    
    Returns:
        Compiled StateGraph for Financial QA evaluation
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("load_data", load_data_node)
    workflow.add_node("parallel_inference_init", parallel_inference_init_node)
    workflow.add_node("zero_shot_inference", zero_shot_inference_node)
    workflow.add_node("simple_plan_inference", simple_plan_inference_node)
    workflow.add_node("extend_plan_inference", extend_plan_inference_node)
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("aggregate", aggregate_node)
    workflow.add_node("prepare_next_batch", prepare_next_batch_node)
    
    # Define workflow structure
    workflow.set_entry_point("load_data")
    
    # From load_data, go to parallel inference initialization
    workflow.add_edge("load_data", "parallel_inference_init")
    
    # From parallel_inference_init, fan-out to all three inference nodes
    workflow.add_edge("parallel_inference_init", "zero_shot_inference")
    workflow.add_edge("parallel_inference_init", "simple_plan_inference")
    workflow.add_edge("parallel_inference_init", "extend_plan_inference")
    
    # All three inference nodes converge to evaluate (fan-in)
    workflow.add_edge("zero_shot_inference", "evaluate")
    workflow.add_edge("simple_plan_inference", "evaluate")
    workflow.add_edge("extend_plan_inference", "evaluate")
    
    # From evaluate, go to aggregate
    workflow.add_edge("evaluate", "aggregate")
    
    # From aggregate, go to prepare_next_batch
    workflow.add_edge("aggregate", "prepare_next_batch")
    
    # Conditional edge from prepare_next_batch
    def should_continue(state: AgentState) -> str:
        """Determine whether to continue processing or finish."""
        return END if state.get("is_complete", False) else "parallel_inference_init"
    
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
graph = create_finqa_evaluation_graph().compile(name="Financial QA Evaluation")
