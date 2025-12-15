"""Utility functions for Financial QA evaluation pipeline."""

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from openai import OpenAI
from loguru import logger

from .config import (
    get_openrouter_config, 
    get_gemini_config
)
from .prompts import get_finqa_grader_prompt


def load_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Load Financial QA dataset from Excel or CSV file."""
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

        required_columns = ["context", "question", "answer"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        data = df.to_dict("records")
        logger.info(f"Loaded {len(data)} questions from {file_path}")
        return data

    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def save_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """Save evaluation results to Excel file."""
    output_path = Path(output_path)

    try:
        df = pd.DataFrame(results)
        if output_path.suffix.lower() not in [".xlsx", ".xls"]:
            output_path = output_path.with_suffix(".xlsx")

        df.to_excel(output_path, index=False)
        logger.info(f"Results saved to {output_path}")

    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise


def create_batches(data: List[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, Any]]]:
    """Create batches from data."""
    return [data[i : i + batch_size] for i in range(0, len(data), batch_size)]


def setup_openrouter_client() -> OpenAI:
    """Initialize and configure OpenRouter client for primary generation model."""
    config = get_openrouter_config()
    api_key = config["api_key"]
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is required")

    return OpenAI(base_url=config["base_url"], api_key=api_key)


def setup_gemini_client() -> ChatGoogleGenerativeAI:
    """Initialize and configure Gemini client for secondary grader model."""
    config = get_gemini_config()
    api_key = config["api_key"]
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required")

    return ChatGoogleGenerativeAI(
        model=config["model_name"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        google_api_key=api_key,
        max_output_tokens=config["max_tokens"],
    )


def create_evaluation_output_parser() -> StructuredOutputParser:
    """Create structured output parser for evaluation results."""
    response_schemas = [
        ResponseSchema(
            name="evaluations",
            description="List of evaluation results for each answer",
            type="list",
        )
    ]
    return StructuredOutputParser.from_response_schemas(response_schemas)


async def evaluate_batch_with_gemini(
    client: ChatGoogleGenerativeAI,
    parser: StructuredOutputParser,
    generation_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Evaluate generated answers using the Gemini grader model."""
    try:
        # Format all prediction pairs for batch evaluation
        prediction_pairs_text = ""
        for i, result in enumerate(generation_results):
            prediction_pairs_text += f"Prediction Pair {i}:\nGround Truth: {result['ground_truth_answer']}\nPredicted: {result['predicted_answer']}\n\n"

        # Format grader prompt for batch processing
        grader_prompt = get_finqa_grader_prompt()
        formatted_prompt = grader_prompt.format(prediction_pairs=prediction_pairs_text)

        # Get response from Gemini LLM
        response = await asyncio.to_thread(client.invoke, formatted_prompt)

        # Parse the evaluation response
        evaluations = []
        
        # Strategy 1: Try to find JSON array in the response first
        json_match = re.search(r"\[.*?\]", response.content, re.DOTALL)
        if json_match:
            try:
                evaluations = json.loads(json_match.group())
                return evaluations
            except json.JSONDecodeError:
                pass
        
        # Strategy 2: Try to extract individual evaluation objects
        eval_matches = re.findall(r'\{[^}]*"is_correct"[^}]*\}', response.content)
        if eval_matches:
            for match in eval_matches:
                try:
                    eval_obj = json.loads(match)
                    evaluations.append(eval_obj)
                except json.JSONDecodeError:
                    continue
            if evaluations:
                return evaluations
        
        # Strategy 3: Manual parsing as final fallback
        is_correct_matches = re.findall(r'"is_correct"\s*:\s*(true|false)', response.content, re.IGNORECASE)
        reason_matches = re.findall(r'"reason"\s*:\s*"([^"]*)"', response.content)
        
        if is_correct_matches:
            for i, is_correct in enumerate(is_correct_matches):
                reason = reason_matches[i] if i < len(reason_matches) else "Manual parsing fallback"
                evaluations.append({
                    "index": i,
                    "is_correct": is_correct.lower() == "true",
                    "reason": reason
                })
            return evaluations
        
        # If all strategies fail, return empty list
        logger.error("All parsing strategies failed for Gemini response")
        return []

    except Exception as e:
        logger.error(f"Error evaluating answers with Gemini: {e}")
        return []


def _create_results_from_answers(answers: List[Dict[str, Any]], batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create results mapping from parsed answers."""
    results = []
    for i, question_data in enumerate(batch):
        predicted_answer = "ERROR"
        for answer in answers:
            if isinstance(answer, dict) and answer.get("index") == i:
                predicted_answer = answer.get("answer", "ERROR")
                break

        result = {
            "context": question_data["context"],
            "question": question_data["question"],
            "ground_truth_answer": question_data["answer"],
            "predicted_answer": predicted_answer,
        }
        results.append(result)

    return results


def calculate_accuracy(results: List[Dict[str, Any]]) -> float:
    """Calculate accuracy from evaluation results."""
    if not results:
        return 0.0

    correct_predictions = sum(1 for result in results if result.get("is_correct", False))
    return correct_predictions / len(results)


def _parse_json_response(response_content: str, strategy: str) -> List[Dict[str, Any]]:
    """Parse JSON response with fallback strategies."""
    answers = []
    
    # Strategy 1: Direct JSON array parsing
    try:
        json_match = re.search(r"\[.*?\]", response_content, re.DOTALL)
        if json_match:
            answers = json.loads(json_match.group())
            return answers
    except (json.JSONDecodeError, AttributeError):
        pass
    
    # Strategy 2: Individual object extraction
    try:
        answer_matches = re.findall(r'\{[^}]*"index"[^}]*"answer"[^}]*\}', response_content)
        for match in answer_matches:
            try:
                answer_obj = json.loads(match)
                answers.append(answer_obj)
            except json.JSONDecodeError:
                continue
        
        if answers:
            return answers
    except Exception:
        pass
    
    # Strategy 3: Manual pattern matching
    try:
        index_matches = re.findall(r'"index"\s*:\s*(\d+)', response_content)
        answer_matches = re.findall(r'"answer"\s*:\s*"([^"]*)"', response_content)
        
        if len(index_matches) == len(answer_matches) and len(index_matches) > 0:
            for i in range(len(index_matches)):
                try:
                    answers.append({
                        "index": int(index_matches[i]),
                        "answer": answer_matches[i]
                    })
                except (ValueError, IndexError):
                    continue
            
            if answers:
                return answers
    except Exception:
        pass
    
    return answers
