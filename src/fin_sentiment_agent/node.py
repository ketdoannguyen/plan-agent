"""Graph nodes for Financial Sentiment Analysis evaluation pipeline."""

import asyncio
from typing import Dict, Any

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from loguru import logger

from .config import (
    N_SAMPLES, 
    MAX_RETRY_ATTEMPTS, 
    RETRY_MIN_WAIT, 
    RETRY_MAX_WAIT, 
    RETRY_BACKOFF_MULTIPLIER
)
from .state import GraphState
from .utils import (
    calculate_accuracy,
    classify_batch_with_strategy,
    create_batches,
    create_structured_output_parser,
    load_dataset,
    setup_openrouter_client,
)




@retry(
    stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_BACKOFF_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    retry=retry_if_exception_type((Exception,)),
    before_sleep=lambda retry_state: logger.warning(
        f"🔄 Retrying LLM request (attempt {retry_state.attempt_number}/{MAX_RETRY_ATTEMPTS})"
    )
)
async def classify_batch_with_retry(client, parser, batch, strategy):
    """Classify batch with retry logic for LLM errors."""
    try:
        return await classify_batch_with_strategy(client, parser, batch, strategy)
    except Exception as e:
        logger.error(f"❌ LLM request failed for strategy '{strategy}': {e}")
        raise  # Let retry decorator handle it


async def load_data_node(state: GraphState) -> GraphState:
    """Load dataset and prepare first batch for processing.

    Args:
        state: Current graph state

    Returns:
        Updated state with loaded data and first batch
    """
    try:
        logger.info(f"Loading dataset from {state['input_file_path']}")

        # Load all data
        all_data = load_dataset(state["input_file_path"])
        all_data = all_data[:N_SAMPLES]  # Limit to configured samples

        # Create batches
        batches = create_batches(all_data, state["batch_size"])

        # Update state efficiently
        return {
            "all_data": all_data,
            "current_batch": batches[0] if batches else [],
            "processed_count": 0,
            "all_final_results": []  # Initialize as empty list
        }

    except Exception as e:
        logger.error(f"Error in load_data_node: {e}")
        return {"error_message": str(e)}


async def parallel_inference_init_node(state: GraphState) -> GraphState:
    """Initialize parallel execution for the current batch.
    
    Args:
        state: Current graph state
        
    Returns:
        State with reset inference results for new batch
    """
    try:
        current_batch = state.get('current_batch', [])
        
        if not current_batch:
            logger.warning("⚠️  No current batch to process")
            return state
        
        # Validate batch data silently
        for text_data in current_batch:
            if not text_data.get('Sentence') or not text_data.get('Sentiment'):
                logger.warning("⚠️  Invalid financial text data detected")
                break
        
        logger.info(f"🚀 Starting parallel inference for batch of {len(current_batch)} financial texts")
        
        # Reset results for new batch
        return {
            "zero_shot_results": None,
            "simple_plan_results": None,
            "extended_plan_results": None
        }
        
    except Exception as e:
        logger.error(f"❌ Error in parallel_inference_init_node: {e}")
        return state


async def _run_inference_strategy(state: GraphState, strategy: str) -> Dict[str, Any]:
    """Helper function to run inference strategy with common logic.
    
    Args:
        state: Current graph state
        strategy: Strategy name for logging and classification
        
    Returns:
        Dictionary with results and optional error
    """
    try:
        if not state["current_batch"]:
            logger.warning(f"No current batch to process for {strategy}")
            return {f"{strategy}_results": []}

        logger.info(
            f"🚀 Starting PARALLEL {strategy} classification for batch of {len(state['current_batch'])} financial texts"
        )

        # Setup LLM client and parser
        client = setup_openrouter_client()
        parser = create_structured_output_parser()

        # Classify batch
        results = await classify_batch_with_retry(
            client=client,
            parser=parser,
            batch=state["current_batch"],
            strategy=strategy,
        )

        # Calculate accuracy
        accuracy = calculate_accuracy(results)
        logger.info(f"✅ {strategy} classification completed. Accuracy: {accuracy:.3f}")

        return {f"{strategy}_results": results}

    except Exception as e:
        logger.error(f"Error in {strategy}_inference_node: {e}")
        return {f"{strategy}_results": [], "error_message": str(e)}


async def zero_shot_inference_node(state: GraphState) -> GraphState:
    """Perform zero-shot classification on current batch.

    Args:
        state: Current graph state

    Returns:
        Updated state with zero-shot results
    """
    return await _run_inference_strategy(state, "zero_shot")


async def simple_plan_inference_node(state: GraphState) -> GraphState:
    """Perform simple plan classification on current batch.

    Args:
        state: Current graph state

    Returns:
        Updated state with simple plan results
    """
    return await _run_inference_strategy(state, "simple_plan")


async def extended_plan_inference_node(state: GraphState) -> GraphState:
    """Perform extended plan classification on current batch.

    Args:
        state: Current graph state

    Returns:
        Updated state with extended plan results
    """
    return await _run_inference_strategy(state, "extended_plan")


async def aggregate_and_evaluate_node(state: GraphState) -> GraphState:
    """Aggregate results from all three strategies and prepare final output.

    Args:
        state: Current graph state

    Returns:
        Updated state with aggregated results
    """
    try:
        logger.info(
            "🔄 Waiting for all three parallel classification strategies to complete..."
        )

        # Get results from all strategies
        zero_shot_results = state.get("zero_shot_results", [])
        simple_plan_results = state.get("simple_plan_results", [])
        extended_plan_results = state.get("extended_plan_results", [])

        # Validate that we have results from all strategies
        if not all([zero_shot_results, simple_plan_results, extended_plan_results]):
            logger.info("⏳ Still waiting for results from one or more strategies...")
            state["error_message"] = "Missing results from one or more strategies"
            return state

        logger.info(
            "🎯 All three parallel strategies completed! Starting aggregation..."
        )

        # If we already have final results, don't process again
        if state.get("final_results"):
            logger.info("Final results already exist, skipping aggregation")
            return state

        # Aggregate results
        final_results = []

        for i in range(len(zero_shot_results)):
            zero_shot = zero_shot_results[i]
            simple_plan = simple_plan_results[i]
            extended_plan = extended_plan_results[i]

            # Create aggregated result
            aggregated_result = {
                "Sentence": zero_shot["Sentence"],
                "Sentiment": zero_shot["Sentiment"],
                "predicted_sentiment_zero_shot": zero_shot.get(
                    "predicted_sentiment", "ERROR"
                ),
                "is_correct_zero_shot": zero_shot.get("is_correct", False),
                "predicted_sentiment_simple_plan": simple_plan.get(
                    "predicted_sentiment", "ERROR"
                ),
                "is_correct_simple_plan": simple_plan.get("is_correct", False),
                "predicted_sentiment_extended_plan": extended_plan.get(
                    "predicted_sentiment", "ERROR"
                ),
                "is_correct_extended_plan": extended_plan.get("is_correct", False),
            }

            # Add error information if present
            if "error" in zero_shot:
                aggregated_result["zero_shot_error"] = zero_shot["error"]
            if "error" in simple_plan:
                aggregated_result["simple_plan_error"] = simple_plan["error"]
            if "error" in extended_plan:
                aggregated_result["extended_plan_error"] = extended_plan["error"]

            final_results.append(aggregated_result)

        # Update processed count
        state["processed_count"] += len(final_results)
        
        # Accumulate results from all batches
        state["all_final_results"].extend(final_results)
        
        # Calculate batch accuracies
        zero_shot_accuracy = calculate_accuracy(zero_shot_results)
        simple_plan_accuracy = calculate_accuracy(simple_plan_results)
        extended_plan_results_accuracy = calculate_accuracy(extended_plan_results)
        
        # ✅ Simplified logging - chỉ cần accuracy và progress
        logger.info(
            f"🎉 Batch completed! Accuracies - Zero-shot: {zero_shot_accuracy:.3f}, "
            f"Simple plan: {simple_plan_accuracy:.3f}, "
            f"Extended plan: {extended_plan_results_accuracy:.3f}"
        )
        
        return state

    except Exception as e:
        logger.error(f"Error in aggregate_and_evaluate_node: {e}")
        state["error_message"] = str(e)
        return state


async def prepare_next_batch_node(state: GraphState) -> GraphState:
    """Prepare the next batch for processing or mark as complete.
    
    This node prepares the next batch while preserving all accumulated
    results and progress. It ensures smooth batch progression without
    losing any processed data.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with next batch or completion flag
    """
    try:
        all_data = state['all_data']
        processed_count = state['processed_count']
        batch_size = state['batch_size']
        
        # Check if we have processed all data
        if processed_count >= len(all_data):
            logger.info(f"🎉 All {len(all_data)} financial texts processed. Marking as complete.")
            return {
                "is_complete": True,
                "current_batch": [],
                "zero_shot_results": None,
                "simple_plan_results": None,
                "extended_plan_results": None
                # Keep all_final_results and final_results from previous state
            }
        
        # Calculate next batch start index
        next_batch_start = processed_count
        next_batch_end = min(next_batch_start + batch_size, len(all_data))
        
        # Get next batch
        next_batch = all_data[next_batch_start:next_batch_end]
        
        # ✅ Simplified logging - chỉ cần thông tin quan trọng
        logger.info(f"📦 Preparing next batch: financial texts {next_batch_start}-{next_batch_end-1}")
        
        # Return only the fields that need to be updated
        return {
            "current_batch": next_batch,
            "zero_shot_results": None,
            "simple_plan_results": None,
            "extended_plan_results": None
            # Keep: all_data, processed_count, all_final_results, is_complete
        }
        
    except Exception as e:
        logger.error(f"Error in prepare_next_batch_node: {e}")
        return {"error_message": str(e)}
