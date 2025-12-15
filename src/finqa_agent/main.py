"""Main execution script for Financial QA evaluation pipeline."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from .config import DEFAULT_BATCH_SIZE, INPUT_FILE, OUTPUT_FILE, get_openrouter_config, get_graph_config
from .graph import graph
from .state import AgentState
from .utils import save_results

load_dotenv()

# Configure loguru
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO"
)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Financial QA Evaluation Pipeline")

    parser.add_argument(
        "--input", "-i",
        type=str,
        required=False,
        default=INPUT_FILE, 
        help=f"Path to input CSV or Excel file containing Financial QA data (default: {INPUT_FILE})",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        required=False,
        default=OUTPUT_FILE, 
        help=f"Path to output CSV or Excel file for results (default: {OUTPUT_FILE})",
    )

    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for processing (default: {DEFAULT_BATCH_SIZE})",
    )

    parser.add_argument(
        "--verbose", "-v", 
        action="store_true", 
        help="Enable verbose logging"
    )

    return parser.parse_args()


def validate_environment() -> None:
    """Validate that required environment variables are set."""
    required_vars = {
        "OPENROUTER_API_KEY": "OPENROUTER_API_KEY environment variable is required",
        "GEMINI_API_KEY": "GEMINI_API_KEY environment variable is required"
    }
    
    for var, message in required_vars.items():
        if not os.getenv(var):
            raise ValueError(f"{message}. Please set it with: export {var}='your_api_key_here'")


def calculate_strategy_accuracies(final_results: list) -> dict:
    """Calculate accuracy for each strategy."""
    total_questions = len(final_results)
    if total_questions == 0:
        return {}
    
    strategies = ["zero_shot", "simple_plan", "extend_plan"]
    accuracies = {}
    
    for strategy in strategies:
        correct_count = sum(
            1 for r in final_results if r.get(f"is_correct_{strategy}", False)
        )
        accuracy = correct_count / total_questions
        accuracies[strategy] = {
            "accuracy": accuracy,
            "correct": correct_count,
            "total": total_questions
        }
    
    return accuracies


def display_final_results(accuracies: dict) -> None:
    """Display final evaluation results."""
    logger.info("=" * 60)
    logger.info("📊 FINAL EVALUATION RESULTS")
    logger.info("=" * 60)
    
    strategy_names = {
        "zero_shot": "Zero-shot",
        "simple_plan": "Simple Plan", 
        "extend_plan": "Extend Plan"
    }
    
    for strategy_key, strategy_data in accuracies.items():
        name = strategy_names[strategy_key]
        accuracy = strategy_data["accuracy"]
        correct = strategy_data["correct"]
        total = strategy_data["total"]
        logger.info(f"{name} Accuracy: {accuracy:.3f} ({correct}/{total})")
    
    logger.info("=" * 60)


async def run_evaluation_pipeline(input_file: str, output_file: str, batch_size: int) -> None:
    """Run the complete Financial QA evaluation pipeline."""
    try:
        logger.info("Starting Financial QA evaluation pipeline")
        logger.info(f"Input file: {input_file}")
        logger.info(f"Output file: {output_file}")
        logger.info(f"Batch size: {batch_size}")

        # Log configuration
        config = get_openrouter_config()
        logger.info(f"Primary Model: {config['model_name']}")
        logger.info(f"Temperature: {config['temperature']}")
        logger.info(f"Top-p: {config['top_p']}")
        logger.info(f"Seed: {config['seed']} (for reproducibility)")

        # Initialize graph state
        initial_state: AgentState = {
            "input_file_path": input_file,
            "output_file_path": output_file,
            "batch_size": batch_size,
            "current_batch": [],
            "all_data": [],
            "processed_count": 0,
            "zero_shot_results": None,
            "simple_plan_results": None,
            "extend_plan_results": None,
            "zero_shot_evaluations": None,
            "simple_plan_evaluations": None,
            "extend_plan_evaluations": None,
            "all_final_results": [],
            "is_complete": False,
            "error_message": None,
        }

        # Execute graph
        logger.info("Executing LangGraph workflow...")
        graph_config = get_graph_config()

        final_state = None
        step_count = 0
        
        async for event in graph.astream(initial_state, graph_config):
            step_count += 1
            
            # Log progress
            if "aggregate" in event:
                state = event["aggregate"]
                processed = state.get("processed_count", 0)
                total = len(state.get("all_data", []))
                
                if total > 0:
                    progress = (processed / total) * 100
                    logger.info(f"Progress: {processed}/{total} questions ({progress:.1f}%)")
                    
                    if processed >= total:
                        logger.info("🎯 All questions processed! Should complete soon...")

                if state.get("all_final_results"):
                    final_state = state
                    
            # Check completion
            if "prepare_next_batch" in event:
                state = event["prepare_next_batch"]
                if state.get("is_complete", False):
                    logger.info(f"🏁 Pipeline completed successfully after {step_count} steps")
                    if state.get("all_final_results"):
                        final_state = state
                    break
                    
            # Check for errors
            for node_name, node_output in event.items():
                if isinstance(node_output, dict) and node_output.get("error_message"):
                    logger.error(f"❌ Error in node '{node_name}': {node_output['error_message']}")

        # Handle errors
        if final_state and final_state.get("error_message"):
            raise Exception(f"Pipeline failed: {final_state['error_message']}")

        # Save results
        if final_state and final_state.get("all_final_results"):
            final_results = final_state["all_final_results"]
            
            # Calculate and display results
            accuracies = calculate_strategy_accuracies(final_results)
            display_final_results(accuracies)

            logger.info("Saving final results...")
            save_results(final_results, output_file)
            logger.info(f"Results saved to {output_file}")
        else:
            logger.warning("No final results to save")
            if not final_state:
                logger.error("Final state is None - pipeline may have failed")
            elif not final_state.get("all_final_results"):
                logger.error("No final results in state - pipeline may have failed")

        logger.info("Financial QA evaluation pipeline completed successfully")

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


def main() -> None:
    """Execute the Financial QA evaluation pipeline."""
    try:
        args = parse_arguments()

        # Set logging level
        if args.verbose:
            logger.remove()
            logger.add(
                sys.stderr,
                format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
                level="DEBUG"
            )
            logger.info("🔍 Verbose mode enabled - will show detailed recursion tracking")

        # Validate environment and input
        validate_environment()

        if not Path(args.input).exists():
            logger.error(f"Input file not found: {args.input}")
            sys.exit(1)

        # Create output directory
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Run pipeline
        asyncio.run(
            run_evaluation_pipeline(
                input_file=args.input,
                output_file=args.output,
                batch_size=args.batch_size,
            )
        )

    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
