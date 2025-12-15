"""Main execution script for Financial Sentiment Analysis evaluation pipeline."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from .config import DEFAULT_BATCH_SIZE, INPUT_FILE, OUTPUT_FILE, get_openrouter_config, get_graph_config
from .graph import graph
from .state import GraphState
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
    """Parse command line arguments.

    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="Financial Sentiment Analysis Evaluation Pipeline"
    )

    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=False,
        default=INPUT_FILE, 
        help=f"Path to input CSV or Excel file containing financial sentiment data (default: {INPUT_FILE})",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=False,
        default=OUTPUT_FILE, 
        help=f"Path to output CSV or Excel file for results (default: {OUTPUT_FILE})",
    )

    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=DEFAULT_BATCH_SIZE,  # Use DEFAULT_BATCH_SIZE from config
        help=f"Batch size for processing (default: {DEFAULT_BATCH_SIZE})",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    return parser.parse_args()


def validate_environment() -> None:
    """Validate that required environment variables are set.

    Raises:
        ValueError: If required environment variables are missing
    """
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError(
            "OPENROUTER_API_KEY environment variable is required. "
            "Please set it with: export OPENROUTER_API_KEY='your_api_key_here'"
        )


async def run_evaluation_pipeline(
    input_file: str, output_file: str, batch_size: int
) -> None:
    """Run the complete Financial Sentiment Analysis evaluation pipeline.

    Args:
        input_file: Path to input file
        output_file: Path to output file
        batch_size: Size of processing batches

    Raises:
        Exception: If pipeline execution fails
    """
    try:
        logger.info("Starting Financial Sentiment Analysis evaluation pipeline")
        logger.info(f"Input file: {input_file}")
        logger.info(f"Output file: {output_file}")
        logger.info(f"Batch size: {batch_size}")

        # Log reproducibility settings
        config = get_openrouter_config()
        logger.info(f"Model: {config['model_name']}")
        logger.info(f"Temperature: {config['temperature']}")
        logger.info(f"Top-p: {config['top_p']}")
        logger.info(f"Seed: {config['seed']} (for reproducibility)")

        # Initialize the graph state
        initial_state: GraphState = {
            "input_file_path": input_file,
            "output_file_path": output_file,
            "batch_size": batch_size,
            "current_batch": [],
            "all_data": [],
            "processed_count": 0,
            "zero_shot_results": None,
            "simple_plan_results": None,
            "extended_plan_results": None,
            "all_final_results": [],
            "is_complete": False,
            "error_message": None,
        }

        # Run the graph
        logger.info("Executing LangGraph workflow...")
        graph_config = get_graph_config()

        # Execute the graph and capture final state
        final_state = None
        step_count = 0
        async for event in graph.astream(initial_state, graph_config):
            step_count += 1
            
            # Log progress
            if "aggregate_and_evaluate" in event:
                state = event["aggregate_and_evaluate"]
                processed = state.get("processed_count", 0)
                total = len(state.get("all_data", []))
                if total > 0:
                    progress = (processed / total) * 100
                    logger.info(
                        f"Progress: {processed}/{total} financial texts ({progress:.1f}%)"
                    )
                    
                    # Check completion status
                    if processed >= total:
                        logger.info(f"🎯 All financial texts processed! Should complete soon...")

                # Capture final state when we have results
                if state.get("all_final_results"):
                    final_state = state
                    
            # Check for completion in prepare_next_batch
            if "prepare_next_batch" in event:
                state = event["prepare_next_batch"]
                is_complete = state.get("is_complete", False)
                if is_complete:
                    logger.info(f"🏁 Pipeline completed successfully after {step_count} steps")
                    break  # ✅ Exit when completion detected
                    
            # Check for errors in any node
            for node_name, node_output in event.items():
                if isinstance(node_output, dict) and node_output.get("error_message"):
                    logger.error(f"❌ Error in node '{node_name}': {node_output['error_message']}")
                    # Continue processing - let the graph handle errors

        # Check for errors
        if final_state.get("error_message"):
            raise Exception(f"Pipeline failed: {final_state['error_message']}")

        # Save results
        if final_state.get("all_final_results"):
            # Calculate and display final statistics
            final_results = final_state["all_final_results"]
            total_texts = len(final_results)

            # Calculate overall accuracies
            zero_shot_correct = sum(
                1 for r in final_results if r.get("is_correct_zero_shot", False)
            )
            simple_plan_correct = sum(
                1 for r in final_results if r.get("is_correct_simple_plan", False)
            )
            extended_plan_correct = sum(
                1 for r in final_results if r.get("is_correct_extended_plan", False)
            )

            zero_shot_accuracy = (
                zero_shot_correct / total_texts if total_texts > 0 else 0
            )
            simple_plan_accuracy = (
                simple_plan_correct / total_texts if total_texts > 0 else 0
            )
            extended_plan_accuracy = (
                extended_plan_correct / total_texts if total_texts > 0 else 0
            )

            logger.info("=" * 60)
            logger.info("📊 FINAL EVALUATION RESULTS")
            logger.info("=" * 60)
            logger.info(f"Total Financial Texts Processed: {total_texts}")
            logger.info(
                f"Zero-shot Accuracy: {zero_shot_accuracy:.3f} ({zero_shot_correct}/{total_texts})"
            )
            logger.info(
                f"Simple Plan Accuracy: {simple_plan_accuracy:.3f} ({simple_plan_correct}/{total_texts})"
            )
            logger.info(
                f"Extended Plan Accuracy: {extended_plan_accuracy:.3f} ({extended_plan_correct}/{total_texts})"
            )
            logger.info("=" * 60)

            logger.info("Saving final results...")
            save_results(final_state["all_final_results"], output_file)
            logger.info(f"Results saved to {output_file}")
        else:
            logger.warning("No final results to save")

        logger.info(
            "Financial Sentiment Analysis evaluation pipeline completed successfully"
        )

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


def main() -> None:
    """Execute the Financial Sentiment Analysis evaluation pipeline."""
    try:
        # Parse arguments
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

        # Validate environment
        validate_environment()

        # Validate input file
        if not Path(args.input).exists():
            logger.error(f"Input file not found: {args.input}")
            sys.exit(1)

        # Create output directory if it doesn't exist
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Run the pipeline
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
