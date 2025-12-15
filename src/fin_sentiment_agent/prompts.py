"""Prompts for Financial Sentiment Analysis strategies.

This module contains the three distinct prompting strategies for classifying
financial text sentiment into categories: ["positive", "neutral", "negative"].
"""

from typing import Dict


def get_zero_shot_prompt() -> str:
    return """Based on the provided financial texts, classify each text's sentiment. The final answer for each text must be the single best-fitting label from the three provided options, with no explanatory text.

IMPORTANT: Classify each text INDEPENDENTLY. Do not use information from other texts in the batch to influence your classification. Each text must be evaluated based solely on its own content.

Financial Texts:
{texts}

List of sentiment labels: ["positive", "neutral", "negative"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the text (0, 1, 2, ..., N-1)
2. "sentiment": The classified sentiment for that text

Output format:
[
  {{"index": 0, "sentiment": "positive"}},
  {{"index": 1, "sentiment": "neutral"}},
  {{"index": 2, "sentiment": "negative"}},
  ...
]"""


def get_simple_plan_prompt() -> str:
    return """Perform these research steps for each text:
STEP 1. Analyze Text Snippet: Read and comprehend the provided financial text snippet to grasp its core message.
STEP 2. Identify Key Financial Elements: Extract relevant financial indicators, company mentions, economic data, or any other quantifiable information present in the text.
STEP 3. Evaluate Market Context and Implications: Interpret the extracted financial elements within the broader market context to understand their potential impact and implications for market sentiment.
STEP 4. Determine Sentiment Category: Based on the comprehensive analysis, assign the most appropriate sentiment category ('positive', 'neutral', or 'negative') to the text snippet.
STEP 5. Format Final Output: Present the determined sentiment category as a single, lowercase string.

IMPORTANT: Classify each text INDEPENDENTLY. Do not use information from other texts in the batch to influence your classification. Each text must be evaluated based solely on its own content.

Finally, based on the provided financial texts, classify each text's sentiment. The final answer for each text must be the single best-fitting label from the three provided options, with no explanatory text.

Financial Texts:
{texts}

List of sentiment labels: ["positive", "neutral", "negative"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the text (0, 1, 2, ..., N-1)
2. "sentiment": The classified sentiment for that text

Output format:
[
  {{"index": 0, "sentiment": "positive"}},
  {{"index": 1, "sentiment": "neutral"}},
  {{"index": 2, "sentiment": "negative"}},
  ...
]

NOTE: You must strictly follow each step one by one for each text, and use the results of each step to determine the most accurate category. Do not skip steps or return a category without completing the entire process. Each text must be classified independently without cross-referencing other texts."""


def get_extended_plan_prompt() -> str:
    return """Perform these research steps for each text:
STEP 1. Research in depth of the given topic: Financial Sentiment Analysis, Text Classification, Market Sentiment Analysis.
STEP 2. Analyze Text Snippet: Read and comprehend the provided financial text snippet to grasp its core message.
STEP 3. Identify Key Financial Elements: Extract relevant financial indicators, company mentions, economic data, or any other quantifiable information present in the text.
STEP 4. Evaluate Market Context and Implications: Interpret the extracted financial elements within the broader market context to understand their potential impact and implications for market sentiment.
STEP 5. Determine Sentiment Category: Based on the comprehensive analysis, assign the most appropriate sentiment category ('positive', 'neutral', or 'negative') to the text snippet.
STEP 6. Format Final Output: Present the determined sentiment category as a single, lowercase string.

IMPORTANT: Classify each text INDEPENDENTLY. Do not use information from other texts in the batch to influence your classification. Each text must be evaluated based solely on its own content.

Finally, based on the provided financial texts, classify each text's sentiment. The final answer for each text must be the single best-fitting label from the three provided options, with no explanatory text.

Financial Texts:
{texts}

List of sentiment labels: ["positive", "neutral", "negative"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the text (0, 1, 2, ..., N-1)
2. "sentiment": The classified sentiment for that text

Output format:
[
  {{"index": 0, "sentiment": "positive"}},
  {{"index": 1, "sentiment": "neutral"}},
  {{"index": 2, "sentiment": "negative"}},
  ...
]

NOTE: You must strictly follow each step one by one for each text, and use the results of each step to determine the most accurate category. Do not skip steps or return a category without completing the entire process. Each text must be classified independently without cross-referencing other texts."""


def get_classification_prompts() -> Dict[str, str]:
    """Get all classification prompts as a dictionary.
    
    Returns:
        Dict[str, str]: Dictionary mapping strategy names to their prompts
    """
    return {
        "zero_shot": get_zero_shot_prompt(),
        "simple_plan": get_simple_plan_prompt(),
        "extended_plan": get_extended_plan_prompt()
    }
