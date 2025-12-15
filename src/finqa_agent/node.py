"""Graph nodes for Financial QA evaluation pipeline."""

import asyncio
from typing import Dict, Any
from loguru import logger

from .config import (
    N_SAMPLES, 
    HTTP_REFERER,
    X_TITLE,
    MAX_RETRY_ATTEMPTS, 
    RETRY_MIN_WAIT, 
    RETRY_MAX_WAIT, 
    RETRY_BACKOFF_MULTIPLIER,
    EXTEND_PLAN_TIMEOUT,
    SIMPLE_PLAN_TIMEOUT,
    ZERO_SHOT_TIMEOUT,
    RATE_LIMIT_DELAY,
    RATE_LIMIT_BACKOFF_MULTIPLIER
)
from .state import AgentState
from .utils import (
    calculate_accuracy,
    evaluate_batch_with_gemini,
    create_batches,
    create_evaluation_output_parser,
    load_dataset,
    setup_openrouter_client,
    setup_gemini_client,
    _parse_json_response,
    _create_results_from_answers,
    get_openrouter_config,
)
from .prompts import get_generation_prompts




async def load_data_node(state: AgentState) -> AgentState:
    """Load dataset and prepare first batch for processing."""
    try:
        logger.info(f"Loading dataset from {state['input_file_path']}")
        all_data = load_dataset(state["input_file_path"])
        all_data = all_data[:N_SAMPLES]
        batches = create_batches(all_data, state["batch_size"])

        return {
            "all_data": all_data,
            "current_batch": batches[0] if batches else [],
            "processed_count": 0,
            "all_final_results": []
        }
    except Exception as e:
        logger.error(f"Error in load_data_node: {e}")
        return {"error_message": str(e)}


async def parallel_inference_init_node(state: AgentState) -> AgentState:
    """Initialize parallel execution for the current batch."""
    current_batch = state.get('current_batch', [])
    
    if not current_batch:
        logger.warning("⚠️  No current batch to process")
        return state
    
    logger.info(f"🚀 Starting parallel inference for batch of {len(current_batch)} questions")
    
    return {
        "zero_shot_results": None,
        "simple_plan_results": None,
        "extend_plan_results": None,
    }


async def _run_inference_strategy(state: AgentState, strategy: str) -> AgentState:
    """Run inference for a specific strategy with retry logic."""
    if not state["current_batch"]:
        return {f"{strategy}_results": []}

    logger.info(f"🚀 Starting PARALLEL {strategy} generation for batch of {len(state['current_batch'])} questions")
    
    client = setup_openrouter_client()
    config = get_openrouter_config()
    
    timeout_config = {
        "extend_plan": EXTEND_PLAN_TIMEOUT,
        "simple_plan": SIMPLE_PLAN_TIMEOUT,
        "zero_shot": ZERO_SHOT_TIMEOUT
    }
    timeout = timeout_config.get(strategy, 60)
    
    # Format questions for batch processing
    questions_text = f"TOTAL QUESTIONS TO ANSWER: {len(state['current_batch'])}\n\n"
    for i, question_data in enumerate(state["current_batch"]):
        questions_text += f"=== QUESTION {i+1} of {len(state['current_batch'])} ===\n"
        questions_text += f"Context: {question_data['context']}\n"
        questions_text += f"Question: {question_data['question']}\n"
        questions_text += f"Expected Answer Format: numerical, percentage, or yes/no\n"
        questions_text += f"=== END QUESTION {i+1} ===\n\n"
    
    questions_text += f"IMPORTANT: You must answer exactly {len(state['current_batch'])} questions with index 0 to {len(state['current_batch'])-1}."

    prompts = get_generation_prompts()
    prompt_template = prompts[strategy]
    formatted_prompt = prompt_template.format(questions=questions_text)

    # Manual retry logic
    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            # Add delay between attempts to avoid rate limiting
            if attempt > 0:
                delay = RATE_LIMIT_DELAY * (RATE_LIMIT_BACKOFF_MULTIPLIER ** (attempt - 1))
                logger.info(f"⏳ Waiting {delay}s before retry {attempt + 1}/{MAX_RETRY_ATTEMPTS}...")
                await asyncio.sleep(delay)
            
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    client.chat.completions.create,
                    extra_headers={"HTTP-Referer": HTTP_REFERER, "X-Title": X_TITLE},
                    extra_body={},
                    model=config["model_name"],
                    temperature=config["temperature"],
                    top_p=config["top_p"],
                    seed=config["seed"],
                    max_tokens=config["max_tokens"],
                    messages=[{"role": "user", "content": formatted_prompt}],
                ),
                timeout=timeout
            )

            raw_response = response.choices[0].message.content
            logger.debug(f"📝 Raw response from {strategy}: {raw_response[:200]}...")
            
            # Check for empty or invalid responses
            if not raw_response or raw_response.strip() == "":
                logger.warning(f"⚠️ {strategy} returned empty response, will retry...")
                if attempt < MAX_RETRY_ATTEMPTS - 1:
                    raise ValueError(f"Empty response from {strategy}")
                else:
                    logger.error(f"❌ {strategy} returned empty response after all attempts")
                    break
            
            # Check for rate limit indicators in response
            if "rate limit" in raw_response.lower() or "429" in raw_response or "too many requests" in raw_response.lower():
                logger.warning(f"🚫 Rate limit detected in response for {strategy}, will retry with longer delay...")
                if attempt < MAX_RETRY_ATTEMPTS - 1:
                    raise ValueError(f"Rate limit detected in response from {strategy}")
                else:
                    logger.error(f"❌ {strategy} hit rate limit after all attempts")
                    break
            
            answers = _parse_json_response(raw_response, strategy)
            logger.debug(f"🔍 Parsed answers for {strategy}: {answers}")
            
            if answers and len(answers) == len(state["current_batch"]):
                results = _create_results_from_answers(answers, state["current_batch"])
                logger.info(f"✅ {strategy} generation completed successfully: Generated {len(results)} answers")
                return {f"{strategy}_results": results}
            else:
                logger.warning(f"❌ {strategy} parsing failed (attempt {attempt + 1}/{MAX_RETRY_ATTEMPTS})")
                logger.warning(f"   Expected {len(state['current_batch'])} answers, got {len(answers) if answers else 0}")
                logger.warning(f"   Raw response preview: {raw_response[:300]}...")
                
                # Check if response was cut off
                if raw_response and not raw_response.strip().endswith(']'):
                    logger.warning(f"⚠️ {strategy} response appears to be cut off (doesn't end with ']')")
                
                if attempt < MAX_RETRY_ATTEMPTS - 1:
                    raise ValueError(f"Parsing failed for {strategy}: Expected {len(state['current_batch'])} answers, got {len(answers) if answers else 0}")

        except Exception as e:
            # Log the specific error type and details
            if "rate limit" in str(e).lower() or "429" in str(e):
                logger.warning(f"🚫 Rate limit hit for {strategy}, waiting longer...")
                wait_time = min(RETRY_MIN_WAIT * (RETRY_BACKOFF_MULTIPLIER ** attempt) * RATE_LIMIT_BACKOFF_MULTIPLIER, RETRY_MAX_WAIT * 2)
            elif "timeout" in str(e).lower():
                logger.warning(f"⏰ Timeout for {strategy}, will retry with same timeout...")
                wait_time = min(RETRY_MIN_WAIT * (RETRY_BACKOFF_MULTIPLIER ** attempt), RETRY_MAX_WAIT)
            elif "parsing" in str(e).lower():
                logger.warning(f"🔍 Parsing error for {strategy}, will retry...")
                wait_time = min(RETRY_MIN_WAIT * (RETRY_BACKOFF_MULTIPLIER ** attempt), RETRY_MAX_WAIT)
            else:
                logger.warning(f"❌🔄 {strategy} attempt {attempt + 1}/{MAX_RETRY_ATTEMPTS} failed: {e}")
                wait_time = min(RETRY_MIN_WAIT * (RETRY_BACKOFF_MULTIPLIER ** attempt), RETRY_MAX_WAIT)
            
            if attempt < MAX_RETRY_ATTEMPTS - 1:
                logger.info(f"⏳ Waiting {wait_time}s before retry {attempt + 2}/{MAX_RETRY_ATTEMPTS}...")
                await asyncio.sleep(wait_time)
            else:
                logger.error(f"❌ {strategy} failed after {MAX_RETRY_ATTEMPTS} attempts")

    # If all retries failed, create ERROR responses
    logger.error(f"❌ {strategy} failed after all retries, creating ERROR responses")
    results = []
    for question_data in state["current_batch"]:
        result = {
            "context": question_data["context"],
            "question": question_data["question"],
            "ground_truth_answer": question_data["answer"],
            "predicted_answer": "ERROR",
        }
        results.append(result)
    return {f"{strategy}_results": results}


async def zero_shot_inference_node(state: AgentState) -> AgentState:
    """Perform zero-shot generation on current batch."""
    return await _run_inference_strategy(state, "zero_shot")


async def simple_plan_inference_node(state: AgentState) -> AgentState:
    """Perform simple plan generation on current batch."""
    return await _run_inference_strategy(state, "simple_plan")


async def extend_plan_inference_node(state: AgentState) -> AgentState:
    """Perform extend plan generation on current batch."""
    return await _run_inference_strategy(state, "extend_plan")


async def evaluate_node(state: AgentState) -> AgentState:
    """Evaluate results from all three strategies separately using Gemini."""
    try:
        logger.info("🔄 Waiting for all three parallel generation strategies to complete...")

        zero_shot_results = state.get("zero_shot_results", [])
        simple_plan_results = state.get("simple_plan_results", [])
        extend_plan_results = state.get("extend_plan_results", [])

        if not all([zero_shot_results, simple_plan_results, extend_plan_results]):
            logger.info("⏳ Still waiting for results from one or more strategies...")
            return state
            
        logger.info("🎯 All three parallel strategies completed! Starting evaluation...")

        gemini_client = setup_gemini_client()
        evaluation_parser = create_evaluation_output_parser()

        # Evaluate each strategy separately
        logger.info("🚀 Starting Gemini evaluation for zero_shot strategy...")
        zero_shot_evaluations = await evaluate_batch_with_gemini(
            client=gemini_client,
            parser=evaluation_parser,
            generation_results=zero_shot_results,
        )

        logger.info("🚀 Starting Gemini evaluation for simple_plan strategy...")
        simple_plan_evaluations = await evaluate_batch_with_gemini(
            client=gemini_client,
            parser=evaluation_parser,
            generation_results=simple_plan_results,
        )

        logger.info("🚀 Starting Gemini evaluation for extend_plan strategy...")
        extend_plan_evaluations = await evaluate_batch_with_gemini(
            client=gemini_client,
            parser=evaluation_parser,
            generation_results=extend_plan_results,
        )

        state["zero_shot_evaluations"] = zero_shot_evaluations
        state["simple_plan_evaluations"] = simple_plan_evaluations
        state["extend_plan_evaluations"] = extend_plan_evaluations

        logger.info("✅ All strategy evaluations completed!")
        return state

    except Exception as e:
        logger.error(f"Error in evaluate_node: {e}")
        state["error_message"] = str(e)
        return state
            

async def aggregate_node(state: AgentState) -> AgentState:
    """Aggregate results from all three strategies with their evaluations."""
    try:
        logger.info("🔄 Starting aggregation of results from all strategies...")

        zero_shot_results = state.get("zero_shot_results", [])
        simple_plan_results = state.get("simple_plan_results", [])
        extend_plan_results = state.get("extend_plan_results", [])
        
        zero_shot_evaluations = state.get("zero_shot_evaluations", [])
        simple_plan_evaluations = state.get("simple_plan_evaluations", [])
        extend_plan_evaluations = state.get("extend_plan_evaluations", [])

        final_results = []
        logger.info(f"🔄 Starting aggregation for {len(zero_shot_results)} questions...")

        for i in range(len(zero_shot_results)):
            zero_shot = zero_shot_results[i]
            simple_plan = simple_plan_results[i]
            extend_plan = extend_plan_results[i]

            zero_shot_eval = zero_shot_evaluations[i] if i < len(zero_shot_evaluations) else {}
            simple_plan_eval = simple_plan_evaluations[i] if i < len(simple_plan_evaluations) else {}
            extend_plan_eval = extend_plan_evaluations[i] if i < len(extend_plan_evaluations) else {}

            aggregated_result = {
                "context": zero_shot["context"],
                "question": zero_shot["question"],
                "ground_truth_answer": zero_shot["ground_truth_answer"],
                "predicted_answer_zero_shot": zero_shot.get("predicted_answer", "ERROR"),
                "predicted_answer_simple_plan": simple_plan.get("predicted_answer", "ERROR"),
                "predicted_answer_extend_plan": extend_plan.get("predicted_answer", "ERROR"),
                "is_correct_zero_shot": zero_shot_eval.get("is_correct", False),
                "is_correct_simple_plan": simple_plan_eval.get("is_correct", False),
                "is_correct_extend_plan": extend_plan_eval.get("is_correct", False),
            }
            final_results.append(aggregated_result)

        state["processed_count"] += len(final_results)
        state["all_final_results"].extend(final_results)
        
        accuracies = {
            "Zero-shot": calculate_accuracy(zero_shot_evaluations),
            "Simple plan": calculate_accuracy(simple_plan_evaluations),
            "Extend plan": calculate_accuracy(extend_plan_evaluations)
        }
        
        accuracy_str = ", ".join([f"{name}: {acc:.3f}" for name, acc in accuracies.items()])
        logger.info(f"🎉 Batch completed! Accuracies - {accuracy_str}")
        
        return state

    except Exception as e:
        logger.error(f"Error in aggregate_node: {e}")
        state["error_message"] = str(e)
        return state


async def prepare_next_batch_node(state: AgentState) -> AgentState:
    """Prepare the next batch for processing or mark as complete."""
    try:
        all_data = state['all_data']
        processed_count = state['processed_count']
        batch_size = state['batch_size']
        
        if processed_count >= len(all_data):
            logger.info(f"🎉 All {len(all_data)} questions processed. Marking as complete.")
            return {"is_complete": True, "current_batch": []}
        
        next_batch_start = processed_count
        next_batch_end = min(next_batch_start + batch_size, len(all_data))
        next_batch = all_data[next_batch_start:next_batch_end]
        
        logger.info(f"📦 Preparing next batch: questions {next_batch_start}-{next_batch_end-1}")
        
        return {"current_batch": next_batch}
        
    except Exception as e:
        logger.error(f"Error in prepare_next_batch_node: {e}")
        return {"error_message": str(e)}
