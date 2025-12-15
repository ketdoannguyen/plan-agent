"""Prompt templates for Financial QA evaluation pipeline.

This module contains prompt templates for three different generation strategies
and the evaluation prompt for grading answers.
"""


def get_finqa_zero_shot_prompt() -> str:
    return """Based on the provided financial questions, answer each question based on its context. The final answer for each question must adhere to one of three strict formats: a numerical string, a percentage string, or a boolean string (yes or no) without explanations.

IMPORTANT: Answer each question INDEPENDENTLY. Do not use information from other questions in the batch.

Financial Questions:
{questions}

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the question (0, 1, 2, ..., N-1)
2. "answer": The final answer to the question, derived from the context. It must be strictly numerical (allowing for symbols like '.', ',', '%', '$') unless the question requires a textual response, in which case the only valid answers are 'yes' or 'no'.

Example Output format:
[
  {{"index": 0, "answer": "1250000"}},
  {{"index": 1, "answer": "2.18"}},
  {{"index": 2, "answer": "45%"}}
]

**NOTE**: 
1. The number of objects in your JSON array must exactly match the number of questions provided above.
2. You must output ONLY the JSON array, no additional text, explanations, or formatting. The response must start with '[' and end with ']'.
"""

def get_finqa_simple_plan_prompt() -> str:
    return """Perform these research steps for each question:
1. Step 1: Analyze the provided text and tabular context to understand the financial data.
2. Step 2: Interpret the given question to identify the specific information required and the expected answer format (numerical, percentage, or boolean).
3. Step 3: Extract relevant numerical and textual data points from both the table and the accompanying text that are pertinent to the question.
4. Step 4: Apply numerical reasoning to perform any necessary calculations or comparisons based on the extracted data.
5. Step 5: Formulate the final answer as a numerical string, a percentage string, or a boolean string (yes or no) as per the question's requirement.

IMPORTANT: Answer each question INDEPENDENTLY. Do not use information from other questions in the batch to influence your answer. Each question must be answered based solely on its own context and question.

Finally, based on the provided financial questions, answer each question based on its context. The final answer for each question must adhere to one of three strict formats: a numerical string, a percentage string, or a boolean string (yes or no) without explanations.

Financial Questions:
{questions}

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the question (0, 1, 2, ..., N-1)
2. "answer": The final answer to the question, derived from the context and the result of all the steps. It must be the final and only option, without any explanation included. The answer must be strictly numerical (allowing for symbols like '.', ',', '%', '$') unless the question requires a textual response, in which case the only valid answers are 'yes' or 'no'.

Example Output format:
[
  {{"index": 0, "answer": "1250000"}},
  {{"index": 1, "answer": "2.18"}},
  {{"index": 2, "answer": "45%"}}
]

**NOTE**: 
1. You must strictly follow each step one by one for each question, and use the results of each step to determine the most accurate answer. Do not skip steps or return an answer without completing the entire process. Each question must be answered independently without cross-referencing other questions.
2. The number of objects in your JSON array must exactly match the number of questions provided above.
3. You must output ONLY the JSON array, no additional text, explanations, or formatting. The response must start with '[' and end with ']'.
"""

def get_finqa_extend_plan_prompt() -> str:
    return """Perform these research steps for each question:
1. Step 1: Understand the Question and Identify Key Entities/Information Needed. Research in-depth on financial natural language understanding (NLU), entity recognition for financial terms (e.g., revenue, net income, specific line items), temporal expression identification, and question intent classification within the financial domain. Focus on parsing complex financial queries involving comparisons and trends.
2. Step 2: Analyze and Extract Relevant Information from Provided Context (Text and Table). Research in-depth on information extraction techniques for both unstructured financial text (e.g., named entity recognition for financial entities, relation extraction) and structured financial tables (e.g., table parsing, cell alignment, understanding table headers and their relationships). Investigate methods for cross-modal alignment between textual and tabular data, crucial for TAT-QA.
3. Step 3: Perform Numerical Reasoning/Calculation (if required). Research in-depth on advanced numerical reasoning models for financial calculations, including symbolic reasoning, equation generation, and multi-step arithmetic operations. Explore techniques for handling financial specific calculations like ratios, growth rates, aggregations across time periods, and currency conversions, ensuring robustness to missing or ambiguous data.
4. Step 4: Determine the Answer Type and Format. Research in-depth on predicting the optimal answer type (e.g., numerical value, text span, boolean, date) and designing appropriate formatting rules for financial answers (e.g., currency symbols, percentage signs, significant figures, units). Consider methods for presenting complex answers concisely and clearly.
5. Step 5: Formulate the Final Answer. Research in-depth on natural language generation (NLG) techniques for formulating coherent, accurate, and contextually relevant financial answers. Focus on generating explanations for derived numerical answers and ensuring the answer directly addresses the user's question, potentially including source citations from the text or table.

IMPORTANT: Answer each question INDEPENDENTLY. Do not use information from other questions in the batch to influence your answer. Each question must be answered based solely on its own context and question.

Finally, based on the provided financial questions, answer each question based on its context. The final answer for each question must adhere to one of three strict formats: a numerical string, a percentage string, or a boolean string (yes or no) without explanations.

Financial Questions:
{questions}

Generate a JSON array containing N objects, each with:
1. "index": The 0-based index of the question (0, 1, 2, ..., N-1)
2. "answer": The final answer to the question, derived from the context and the result of all the steps. It must be the final and only option, without any explanation included. The answer must be strictly numerical (allowing for symbols like '.', ',', '%', '$') unless the question requires a textual response, in which case the only valid answers are 'yes' or 'no'.

Example Output format:
[
  {{"index": 0, "answer": "1250000"}},
  {{"index": 1, "answer": "2.18"}},
  {{"index": 2, "answer": "45%"}}
]

**NOTE**: 
1. You must strictly follow each step one by one for each question, and use the results of each step to determine the most accurate answer. Do not skip steps or return an answer without completing the entire process. Each question must be answered independently without cross-referencing other questions.
2. The number of objects in your JSON array must exactly match the number of questions provided above.
3. You must output ONLY the JSON array, no additional text, explanations, or formatting. The response must start with '[' and end with ']'.
"""


def get_finqa_grader_prompt() -> str:
    """Get grader prompt for evaluating answer correctness with simple principles."""
    return """You are a Practical Grader AI. Your task is to determine if each 'Predicted Answer' is a valid, rounded representation of the corresponding 'Ground Truth Answer'.

**Core Principle:**
A prediction is considered **CORRECT (`true`)** if it meets one of these conditions:
1. **Exact or Semantic Match:** The core values are identical (e.g., "94" vs "$94 million").
2. **Valid Rounding Match:** One number is a mathematically correct rounding of the other, regardless of the number of decimal places.

**Concise Examples (Applying the Rounding Principle):**
1. **GT: "94", Pred: "$94 million"**
   -> {{"is_correct": true, "reason": "Correct. Core value '94' matches after ignoring text and symbols."}}
2. **GT: "94", Pred: "94000000"**
   -> {{"is_correct": true, "reason": "Correct. Core value '94' matches after ignoring text and symbols with 94,000,000 is 94 million, abbreviated as 94.."}}
3. **GT: "3298", Pred: "3297.67"**
   -> {{"is_correct": true, "reason": "Correct. The prediction 3297.67 correctly rounds to the ground truth 3298."}}
4. **GT: "14%", Pred: "14.46%"**
   -> {{"is_correct": true, "reason": "Correct. Prediction rounds to the nearest whole percentage, 14%."}}
5. **GT: "22.4%", Pred: "22%"**
   -> {{"is_correct": true, "reason": "Correct. Prediction is a valid rounding of the ground truth to a lower precision."}}
6. **GT: "3298", Pred: "3297.45"**
   -> {{"is_correct": false, "reason": "Incorrect. The prediction 3297.45 rounds to 3297, not the ground truth 3298."}}

**Evaluation Task:**
You will receive multiple prediction pairs. Each pair contains:
- A ground truth answer
- A predicted answer

Evaluate each prediction independently against its corresponding ground truth.

Prediction Pairs:
{prediction_pairs}

**Required Output:**
Generate a JSON array containing N objects (where N is the number of prediction pairs), each with:
1. `index`: The 0-based index of the prediction pair (0, 1, 2, ..., N-1)
2. `is_correct`: A boolean (`true` or `false`)
3. `reason`: A brief justification based on the rounding principle

**CRITICAL OUTPUT REQUIREMENTS:**
1. You must output ONLY the JSON array, no additional text, explanations, or formatting
2. The response must start with '[' and end with ']'
3. Each evaluation object must have exactly these fields: "index", "is_correct", "reason"
4. "is_correct" must be a boolean (true/false), not a string
5. "index" must be a number (0, 1, 2, ...)
6. "reason" must be a string explaining the evaluation
7. NO markdown formatting, NO code blocks, NO explanations before or after JSON
8. The response must be parseable by standard JSON parsers

**VALID OUTPUT FORMAT:**
[
  {{"index": 0, "is_correct": true, "reason": "Correct. Core value matches."}},
  {{"index": 1, "is_correct": false, "reason": "Incorrect. Prediction does not round to ground truth."}},
  ...
]

**IMPORTANT NOTES:**
- Evaluate each prediction pair INDEPENDENTLY against its ground truth
- Maintain the exact index order for proper mapping
- Do not use information from other predictions to influence your evaluation
- Focus only on the mathematical relationship between ground truth and predicted values"""


def get_generation_prompts() -> dict:
    """Get all generation prompts as a dictionary."""
    return {
        "zero_shot": get_finqa_zero_shot_prompt(),
        "simple_plan": get_finqa_simple_plan_prompt(),
        "extend_plan": get_finqa_extend_plan_prompt(),
    }
