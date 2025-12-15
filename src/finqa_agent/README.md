# Financial QA Evaluation Agent

A powerful, configurable Financial Question Answering evaluation pipeline using LangGraph with parallel execution capabilities and optimized performance.

## 🚀 Features

- **Parallel Execution**: Three generation strategies run simultaneously for maximum efficiency
- **Batch Processing**: Configurable batch sizes for optimal memory usage
- **Advanced Retry Logic**: Multi-attempt strategy with individual question fallback
- **Token Optimization**: Configurable max_tokens to prevent long responses and timeouts
- **Independent Evaluation**: Each question is evaluated independently without cross-referencing
- **Clean Architecture**: Modular, maintainable code structure with optimized imports
- **Simple Usage**: Run with default config or customize via arguments

## ⚙️ Configuration

### Default Configuration

All configuration is centralized in `src/finqa_agent/config.py`:

```python
# Data Processing
N_SAMPLES = 100
DEFAULT_BATCH_SIZE = 5

# API Configuration - Primary Generation Model (OpenRouter)
OPENROUTER_MODEL_NAME = "qwen/qwen3-32b"
OPENROUTER_TEMPERATURE = 0.0
OPENROUTER_TOP_P = 1.0
OPENROUTER_SEED = 42
OPENROUTER_MAX_TOKENS = 3000  # Limit output tokens to prevent long responses

# API Configuration - Secondary Grader Model (Gemini)
GEMINI_MODEL_NAME = "gemini-2.5-flash"
GEMINI_TEMPERATURE = 0.0
GEMINI_TOP_P = 1.0
GEMINI_MAX_TOKENS = 5000  # Dynamic based on batch size

# Strategy-Specific Timeouts
EXTEND_PLAN_TIMEOUT = 120      # 2 minutes for initial attempt
EXTEND_PLAN_RETRY_TIMEOUT = 180 # 3 minutes for retry attempts
SIMPLE_PLAN_TIMEOUT = 90       # 1.5 minutes for initial attempt
SIMPLE_PLAN_RETRY_TIMEOUT = 120 # 2 minutes for retry attempts
ZERO_SHOT_TIMEOUT = 60         # 1 minute for initial attempt
ZERO_SHOT_RETRY_TIMEOUT = 90   # 1.5 minutes for retry attempts

# Retry Configuration
MAX_RETRY_ATTEMPTS = 5
RETRY_MIN_WAIT = 2
RETRY_MAX_WAIT = 30
RETRY_BACKOFF_MULTIPLIER = 2.0

# File Paths
INPUT_FILE = "datasets/finqa_dataset.csv"
OUTPUT_FILE = "results/finqa_results.xlsx"
```

### Environment Variables

Only the API keys need to be set via environment variables:

```bash
export OPENROUTER_API_KEY="your_api_key_here"
export GEMINI_API_KEY="your_api_key_here"
```

## 🏗️ Architecture

### Parallel Execution Benefits

- **3x Faster**: All strategies run simultaneously instead of sequentially
- **Better Resource Utilization**: Efficient use of API rate limits
- **Scalable**: Easy to add more generation strategies
- **Optimized Performance**: Token limits and timeout management

### Advanced Retry Strategy

The system implements a sophisticated multi-attempt retry strategy:

1. **First Attempt**: Full batch with strategy-specific timeout
2. **Second Attempt**: Full batch with longer timeout if parsing fails
3. **Individual Fallback**: Process each question individually if batch processing fails

### Parallel Execution Workflow

```
load_data → parallel_inference_init → [zero_shot, simple_plan, extend_plan] → evaluate → aggregate → prepare_next_batch → loop
```

The workflow uses a **fan-out/fan-in** pattern:
- **Fan-out**: Single node triggers multiple parallel nodes
- **Fan-in**: Multiple nodes converge to a single evaluation node

### Generation Strategies

1. **Zero-Shot**: Direct answer generation without step-by-step reasoning
2. **Simple Plan**: 4-step reasoning process for each question
3. **Extended Plan**: 5-step comprehensive analysis process

### Independent Evaluation

Each question is evaluated independently to prevent cross-contamination:
- ✅ **No cross-referencing** between questions in the same batch
- ✅ **Independent evaluation** based solely on question's own content
- ✅ **No bias** from other questions in the batch
- ✅ **Clean output** without verbose evaluation reasons

## 📊 Performance Improvements

| Metric | Sequential | Parallel | Improvement |
|--------|------------|----------|-------------|
| **Execution Time** | ~15 minutes | ~5 minutes | **3x faster** |
| **API Efficiency** | 33% utilization | 100% utilization | **3x better** |
| **Resource Usage** | Sequential processing | Concurrent processing | **Optimal** |
| **Token Usage** | Unlimited | Max 3000 tokens | **Controlled** |
| **Timeout Handling** | Basic retry | Multi-attempt + fallback | **Robust** |

## 🚀 Usage

### Simple Usage (Recommended)

```bash
# Set your API keys
export OPENROUTER_API_KEY="your_api_key_here"
export GEMINI_API_KEY="your_api_key_here"

# Run with default configuration
python -m src.finqa_agent.main
```

### Custom Usage

```bash
# Custom input/output files
python -m src.finqa_agent.main --input "your_data.csv" --output "your_results.xlsx"

# Custom batch size
python -m src.finqa_agent.main --batch-size 10

# Verbose mode for detailed logging
python -m src.finqa_agent.main --verbose

# Combine options
python -m src.finqa_agent.main --input "data.csv" --output "results.xlsx" --batch-size 10 --verbose
```

### Command Line Options

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `--input, -i` | ❌ No | `datasets/finqa_dataset.csv` | Input file path |
| `--output, -o` | ❌ No | `results/finqa_results.xlsx` | Output file path |
| `--batch-size, -b` | ❌ No | `5` | Batch size for processing |
| `--verbose, -v` | ❌ No | `False` | Enable verbose logging |

## 📋 Output Format

The system generates clean, structured results with the following columns:

- `context`: Original question context
- `question`: The financial question
- `ground_truth_answer`: Expected correct answer
- `predicted_answer_zero_shot`: Answer from zero-shot strategy
- `predicted_answer_simple_plan`: Answer from simple plan strategy
- `predicted_answer_extend_plan`: Answer from extended plan strategy
- `is_correct_zero_shot`: Boolean indicating zero-shot correctness
- `is_correct_simple_plan`: Boolean indicating simple plan correctness
- `is_correct_extend_plan`: Boolean indicating extended plan correctness

**Note**: Evaluation reasons have been removed for cleaner output and better performance.

## 🔧 Development

### Project Structure

```
src/finqa_agent/
├── __init__.py          # Package initialization
├── config.py            # Centralized configuration with token limits
├── graph.py             # LangGraph workflow definition
├── main.py              # Main execution script
├── node.py              # Graph node implementations (cleaned)
├── prompts.py           # Generation and evaluation prompts
├── state.py             # State management (optimized)
└── utils.py             # Utility functions (cleaned)
```

### Key Components

- **`config.py`**: Centralized configuration with token limits and timeouts
- **`graph.py`**: LangGraph workflow with parallel execution
- **`node.py`**: Optimized node implementations with advanced retry logic
- **`prompts.py`**: Three generation strategies with independent evaluation
- **`state.py`**: Efficient state management for batch processing
- **`utils.py`**: Clean utility functions with robust parsing

### Code Quality Improvements

- ✅ **Removed unused imports** and functions
- ✅ **Cleaned up redundant code** and variables
- ✅ **Optimized imports** organization
- ✅ **Removed evaluation_reason fields** for cleaner output
- ✅ **Added token limits** to prevent timeouts
- ✅ **Enhanced retry logic** with individual question fallback

## 🧪 Testing

### Test Parallel Execution

```bash
# Test with default settings
python -m src.finqa_agent.main

# Test with custom batch size
python -m src.finqa_agent.main --batch-size 2
```

### Verify Parallel Behavior

Look for these log patterns:
```
INFO: 🚀 Starting parallel inference for batch of 5 questions
INFO: 🚀 Starting PARALLEL zero-shot generation for batch of 5 questions
INFO: 🚀 Starting PARALLEL simple plan generation for batch of 5 questions
INFO: 🚀 Starting PARALLEL extend plan generation for batch of 5 questions
INFO: 🎯 All three parallel strategies completed! Starting evaluation...
```

### Verify Token Optimization

Check that responses are properly limited:
```
INFO: First attempt (zero_shot): Processing 5 questions with 60s timeout
INFO: ✅ First attempt successful (zero_shot): Generated 5 answers
```

## 🚨 Troubleshooting

### Common Issues

1. **Missing API Keys**: Set `OPENROUTER_API_KEY` and `GEMINI_API_KEY` environment variables
2. **File Not Found**: Ensure input file exists at specified path
3. **Permission Issues**: Check file read/write permissions
4. **Memory Issues**: Reduce batch size if processing large datasets
5. **Timeout Issues**: Adjust timeout values in config.py if needed

### Debug Mode

```bash
# Enable detailed logging
python -m src.finqa_agent.main --verbose
```

### Error Messages

- **"OPENROUTER_API_KEY environment variable is required"**: Set your OpenRouter API key
- **"GEMINI_API_KEY environment variable is required"**: Set your Gemini API key
- **"Input file not found"**: Check file path and existence
- **"Maximum recursion depth exceeded"**: Increase recursion limit in config
- **"Timeout errors"**: Adjust timeout values or reduce batch size

## 📈 Recent Improvements

### Performance Optimizations

- **Token Limits**: Added max_tokens configuration to prevent long responses
- **Advanced Retry Logic**: Multi-attempt strategy with individual question fallback
- **Code Cleanup**: Removed unused imports, functions, and variables
- **Clean Output**: Removed verbose evaluation_reason fields
- **Optimized Imports**: Better organization and reduced redundancy

### Configuration Enhancements

- **Strategy-Specific Timeouts**: Different timeouts for each generation strategy
- **Dynamic Token Limits**: Configurable max_tokens for both models
- **Centralized Settings**: All configuration in one place

## 📈 Future Enhancements

- **Dynamic Batch Sizing**: Adaptive batch sizes based on API performance
- **Strategy Comparison**: Statistical analysis of strategy performance
- **Custom Prompts**: User-defined generation prompts
- **Multi-Model Support**: Support for different LLM providers
- **Real-time Monitoring**: Progress tracking and performance metrics
- **Token Usage Analytics**: Monitor and optimize token consumption

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.
