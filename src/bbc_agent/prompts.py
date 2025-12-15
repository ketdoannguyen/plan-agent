"""Prompts for BBC News classification strategies.

This module contains the three distinct prompting strategies for classifying
BBC News articles into categories: ["sport", "business", "entertainment", "tech", "politics"].
"""

from typing import Dict


def get_zero_shot_prompt() -> str:
    return """Based on the provided news texts, classify each article's category. The final answer for each article must be the single best-fitting label from the five provided options, with no explanatory text.

IMPORTANT: Classify each article INDEPENDENTLY. Do not use information from other articles in the batch to influence your classification. Each article must be evaluated based solely on its own content.

News Texts:
{articles}

List of news category: ["sport", "business", "entertainment", "tech", "politics"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the article (0, 1, 2, ..., N-1)
2. "category": The classified category for that article

Output format:
[
  {{"index": 0, "category": "business"}},
  {{"index": 1, "category": "politics"}},
  {{"index": 2, "category": "tech"}},
  ...
]"""


def get_simple_plan_prompt() -> str:
    return """Perform these research steps for each article:
1. Step 1: Receive and read the news article provided by the user.
2. Step 2: Analyze the article to identify its core themes, main subject, and key information using techniques like semantic analysis and feature extraction.
3. Step 3: Compare the identified themes and information with the definitions and characteristics of the five predefined categories: 'sport', 'business', 'entertainment', 'tech', or 'politics'.
4. Step 4: Assign the article to the single most appropriate category based on the analysis.

IMPORTANT: Classify each article INDEPENDENTLY. Do not use information from other articles in the batch to influence your classification. Each article must be evaluated based solely on its own content.

Finally, based on the provided news texts, classify each article's category. The final answer for each article must be the single best-fitting label from the five provided options, with no explanatory text.

News Texts:
{articles}

List of news category: ["sport", "business", "entertainment", "tech", "politics"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the article (0, 1, 2, ..., N-1)
2. "category": The classified category for that article

Output format:
[
  {{"index": 0, "category": "business"}},
  {{"index": 1, "category": "politics"}},
  {{"index": 2, "category": "tech"}},
  ...
]

NOTE: You must strictly follow each step one by one for each article, and use the results of each step to determine the most accurate category. Do not skip steps or return a category without completing the entire process. Each article must be classified independently without cross-referencing other articles."""


def get_extended_plan_prompt() -> str:
    return """Perform these research steps for each article:
Step 1. **In-depth Research:** Begin by thoroughly researching the fields of Text Classification, Semantic Analysis, Feature Extraction, and News Categorization to establish a robust theoretical and practical understanding of the techniques and principles involved.
Step 2. **Article Reception and Reading:** Receive the news article from the user and perform an initial read-through to grasp its general content and context.
Step 3. **Content Analysis:** Employ advanced techniques such as semantic analysis and feature extraction to meticulously analyze the article, identifying its core themes, main subject matter, and all pertinent key information.
Step 4. **Category Comparison:** Compare the extracted themes and information against the predefined characteristics and definitions of each of the five target categories: 'sport', 'business', 'entertainment', 'tech', or 'politics'.
Step 5. **Category Assignment:** Based on the comprehensive analysis and comparison, assign the news article to the single most appropriate category.

IMPORTANT: Classify each article INDEPENDENTLY. Do not use information from other articles in the batch to influence your classification. Each article must be evaluated based solely on its own content.

Finally, based on the provided news texts, classify each article's category. The final answer for each article must be the single best-fitting label from the five provided options, with no explanatory text.

News Texts:
{articles}

List of news category: ["sport", "business", "entertainment", "tech", "politics"]

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the article (0, 1, 2, ..., N-1)
2. "category": The classified category for that article

Output format:
[
  {{"index": 0, "category": "business"}},
  {{"index": 1, "category": "politics"}},
  {{"index": 2, "category": "tech"}},
  ...
]

NOTE: You must strictly follow each step one by one for each article, and use the results of each step to determine the most accurate category. Do not skip steps or return a category without completing the entire process. Each article must be classified independently without cross-referencing other articles."""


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
