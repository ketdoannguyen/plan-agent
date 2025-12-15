"""Utility functions for BBC News classification evaluation pipeline."""

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger

from .config import get_openrouter_config, get_retry_config, HTTP_REFERER, X_TITLE
from .prompts import get_classification_prompts

# Cache for storing results to ensure reproducibility
_result_cache = {}


def load_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Load BBC News dataset from Excel or CSV file.

    Args:
        file_path: Path to the input file (Excel or CSV)

    Returns:
        List of dictionaries containing 'text' and 'label_text' fields

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is not supported
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    try:
        if file_path.suffix.lower() in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
        elif file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        # Validate required columns - check for either 'label_text' or 'label'
        required_columns = ["text"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        # Handle different column names for labels
        if "label_text" in df.columns:
            label_column = "label_text"
        elif "label" in df.columns:
            # If only 'label' exists, we'll use it as label_text
            df["label_text"] = df["label"]
            label_column = "label_text"
        else:
            raise ValueError("Missing label column. Expected 'label_text' or 'label'")

        # Convert to list of dictionaries
        data = df.to_dict("records")
        logger.info(f"Loaded {len(data)} articles from {file_path}")
        logger.info(f"Label column used: {label_column}")

        return data

    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def save_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """Save evaluation results to Excel file.

    Args:
        results: List of result dictionaries
        output_path: Path for the output file

    Raises:
        ValueError: If output format is not supported
    """
    output_path = Path(output_path)

    try:
        df = pd.DataFrame(results)

        # Always save as Excel file
        if output_path.suffix.lower() not in [".xlsx", ".xls"]:
            # If not Excel extension, add .xlsx
            output_path = output_path.with_suffix(".xlsx")

        df.to_excel(output_path, index=False)
        logger.info(f"Results saved to {output_path}")

    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise


def create_batches(
    data: List[Dict[str, Any]], batch_size: int
) -> List[List[Dict[str, Any]]]:
    """Split data into batches of specified size.

    Args:
        data: List of data items
        batch_size: Size of each batch

    Returns:
        List of batches
    """
    return [data[i : i + batch_size] for i in range(0, len(data), batch_size)]


def setup_openrouter_client() -> OpenAI:
    """Initialize and configure OpenRouter client.

    Returns:
        Configured OpenAI client for OpenRouter

    Raises:
        ValueError: If OPENROUTER_API_KEY is not set
    """
    config = get_openrouter_config()
    api_key = config["api_key"]
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is required")

    return OpenAI(base_url=config["base_url"], api_key=api_key)


def create_structured_output_parser() -> StructuredOutputParser:
    """Create structured output parser for classification results.

    Returns:
        StructuredOutputParser configured for classification output
    """
    response_schemas = [
        ResponseSchema(
            name="classifications",
            description="List of classification results for each article",
            type="list",
        )
    ]

    return StructuredOutputParser.from_response_schemas(response_schemas)


@retry(
    stop=stop_after_attempt(get_retry_config()["max_attempts"]),
    wait=wait_exponential(
        multiplier=1,
        min=get_retry_config()["min_wait"],
        max=get_retry_config()["max_wait"],
    ),
    reraise=True,
)
async def classify_batch_with_strategy(
    client: OpenAI,
    parser: StructuredOutputParser,
    batch: List[Dict[str, Any]],
    strategy: str,
) -> List[Dict[str, Any]]:
    """Classify a batch of articles using a specific strategy with retry logic.

    Args:
        client: OpenRouter client
        parser: Structured output parser
        batch: List of articles to classify
        strategy: Classification strategy name

    Returns:
        List of classification results

    Raises:
        Exception: If classification fails after retries
    """
    prompts = get_classification_prompts()
    prompt_template = prompts[strategy]

    try:
        # Format articles for batch processing
        articles_text = ""
        for i, article in enumerate(batch):
            articles_text += f"Article {i}:\n{article['text']}\n\n"

        # Format prompt with all articles
        formatted_prompt = prompt_template.format(articles=articles_text)

        # Get response from LLM for entire batch
        config = get_openrouter_config()
        response = await asyncio.to_thread(
            client.chat.completions.create,
            extra_headers={
                "HTTP-Referer": HTTP_REFERER,  # Configurable
                "X-Title": X_TITLE,  # Configurable
            },
            extra_body={},
            model=config["model_name"],
            temperature=config["temperature"],
            top_p=config["top_p"],
            seed=config["seed"],
            messages=[{"role": "user", "content": formatted_prompt}],
        )

        # Log the raw response for debugging
        logger.debug(
            f"Raw response from {strategy}: {response.choices[0].message.content}"
        )

        # Try to parse JSON response directly first (since LLM returns array directly)
        classifications = []
        try:
            # Try to find JSON array in the response first
            json_match = re.search(
                r"\[.*?\]", response.choices[0].message.content, re.DOTALL
            )
            if json_match:
                try:
                    classifications = json.loads(json_match.group())
                    logger.debug(
                        f"Successfully parsed JSON array directly from {strategy}"
                    )
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse JSON array from {strategy}")
            else:
                # Fallback to structured parser
                try:
                    parsed_response = parser.parse(response.choices[0].message.content)
                    classifications = parsed_response.get("classifications", [])
                    logger.debug(
                        f"Successfully parsed using structured parser from {strategy}"
                    )
                except Exception as parse_error:
                    logger.warning(
                        f"Failed to parse JSON from {strategy}: {parse_error}"
                    )
                    logger.warning(
                        f"Raw response: {response.choices[0].message.content}"
                    )
        except Exception as e:
            logger.error(f"Error parsing response from {strategy}: {e}")
            classifications = []

        # Create results mapping
        results = []
        for i, article in enumerate(batch):
            # Find classification for this article
            predicted_category = "ERROR"
            for classification in classifications:
                if (
                    isinstance(classification, dict)
                    and classification.get("index") == i
                ):
                    predicted_category = classification.get("category", "ERROR")
                    break

            # Store result with original article data
            result = {
                "text": article["text"],
                "label_text": article["label_text"],
                "predicted_category": predicted_category,
                "is_correct": predicted_category.lower()
                == article["label_text"].lower(),
            }

            results.append(result)

        return results

    except Exception as e:
        logger.error(f"Error classifying batch with {strategy}: {e}")
        # Return error results for all articles in batch
        results = []
        for article in batch:
            result = {
                "text": article["text"],
                "label_text": article["label_text"],
                "predicted_category": "ERROR",
                "is_correct": False,
                "error": str(e),
            }
            results.append(result)
        return results


def calculate_accuracy(results: List[Dict[str, Any]]) -> float:
    """Calculate accuracy from classification results.

    Args:
        results: List of classification results

    Returns:
        Accuracy as a float between 0 and 1
    """
    if not results:
        return 0.0

    correct_predictions = sum(
        1 for result in results if result.get("is_correct", False)
    )
    return correct_predictions / len(results)
