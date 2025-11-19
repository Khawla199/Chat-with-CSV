# 🤖 AI-Powered CSV Data Analysis Agent

An intelligent agent that uses AI (Llama, Mistral, GPT, Claude) to analyze employee attendance CSV data through natural language conversations.

## ✨ Features

- **Multiple AI Models Support:**
  - 🦙 **Ollama** (FREE, local) - Llama 3.2, Mistral, CodeLlama
  - 🤖 **OpenAI** - GPT-4, GPT-3.5
  - 🧠 **Anthropic** - Claude 3

- **Specialized for Employee Data Analysis:**
  - Attendance tracking
  - Vacation analysis
  - Bounding box statistics
  - Weekend activity detection
  - Employee comparisons
  - Anomaly detection

- **Natural Language Interface:**
  - Ask questions in plain English
  - Get data-driven answers
  - Powered by LangChain + Pandas

## 📋 Data Context

The agent understands:
- **Saturday** = Official off day
- **is_vacation = True** = Employee was absent
- **Bounding box** data (x, y, width, height)
- Date-based queries and comparisons

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install Python packages
pip install -r requirements.txt
```

### 2. Choose Your AI Model

#### Option A: Ollama (Recommended - FREE & Local)

```bash
# Install Ollama
# Visit: https://ollama.ai

# Pull a model
ollama pull llama3.2

# Verify installation
ollama list
```

#### Option B: OpenAI

```bash
# Set your API key
export OPENAI_API_KEY="your-key-here"
```

#### Option C: Anthropic Claude

```bash
# Set your API key
export ANTHROPIC_API_KEY="your-key-here"
```

### 3. Run the Agent

```bash
python csv_agent.py
```

Follow the prompts to select your AI model and start asking questions!

## 💬 Example Questions

### Attendance Queries
```
❓ How many employees were absent in October?
❓ Which employee has the most vacation days?
❓ Show me all employees present on 2024-10-07
❓ What's the attendance rate for each employee?
```

### Weekend Analysis
```
❓ Did Ahmad work on Saturday?
❓ List all employees who worked on weekends
❓ Who worked on 2024-10-19 (Saturday)?
```

### Comparisons
```
❓ Compare Ahmad and Sara's vacation days
❓ Which employee has the largest bounding box on average?
❓ Compare attendance rates between all employees
```

### Bounding Box Analysis
```
❓ What's the average bounding box area?
❓ Find employees with unusually small or large bounding boxes
❓ Show me bbox statistics
❓ Which employee has the most consistent bbox size?
```

### Advanced Queries
```
❓ How many unique employees are in the dataset?
❓ What's the date range of the data?
❓ Find all anomalies in the data
❓ Who was absent the most in October?
❓ Calculate the total vacation days for all employees
```

## 📊 Sample Data

The repository includes `employee_data.csv` with sample data:
- 8 employees (Ahmad, Sara, Mohammed, Fatima, Omar, Layla, Khaled, Noor)
- October 2024 data
- Attendance, vacation, and bounding box information

## 🏗️ Project Structure

```
Chat with CSV/
├── csv_agent.py           # Main agent application
├── employee_data.csv      # Sample employee data
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
└── README.md             # This file
```

## 🔧 Using Your Own Data

Replace `employee_data.csv` with your CSV file containing:

**Required columns:**
- `employee_name` - Employee identifier
- `date` - Date in YYYY-MM-DD format
- `is_vacation` - Boolean (True/False)

**Optional columns:**
- `x`, `y`, `width`, `height` - Bounding box coordinates

## 🎯 Model Recommendations

### For Local/Free Usage:
- **llama3.2** - Best balance of speed and quality
- **mistral** - Fast and efficient
- **llama3.1** - More powerful, slower

### For Best Results:
- **GPT-4** - Most capable, requires OpenAI API
- **Claude 3 Opus** - Excellent reasoning, requires Anthropic API

### For Cost-Effective:
- **GPT-3.5-turbo** - Good quality, cheaper than GPT-4
- **Claude 3 Haiku** - Fast and affordable

## 🛠️ Programmatic Usage

```python
from csv_agent import CSVAnalysisAgent

# Initialize with Ollama (free)
agent = CSVAnalysisAgent(
    csv_path="employee_data.csv",
    llm_provider="ollama",
    model_name="llama3.2"
)

# Ask questions
answer = agent.ask("How many employees were absent in October?")
print(answer)

# Get structured data
summary = agent.get_summary()
vacation_stats = agent.get_vacation_stats()
anomalies = agent.detect_bbox_anomalies()
```

## 🔍 How It Works

1. **Data Loading**: Loads CSV and enriches with calculated fields
2. **LLM Integration**: Connects to your chosen AI model
3. **Agent Creation**: LangChain creates a pandas dataframe agent
4. **Natural Language Processing**: AI understands your question
5. **Data Analysis**: Executes pandas operations on the data
6. **Response Generation**: Returns clear, data-driven answers

## 🚨 Troubleshooting

### Ollama Connection Error
```bash
# Make sure Ollama is running
ollama serve

# Check available models
ollama list

# Pull missing model
ollama pull llama3.2
```

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### API Key Issues
```bash
# Check environment variable
echo $OPENAI_API_KEY

# Set it if missing
export OPENAI_API_KEY="your-key"
```

## 📝 License

This project is open source and available for educational and commercial use.

## 🤝 Contributing

Feel free to:
- Add support for more LLM providers
- Enhance the analysis capabilities
- Improve the natural language understanding
- Add visualization features

## 📧 Support

For issues or questions, please check:
- Ollama documentation: https://ollama.ai
- LangChain docs: https://python.langchain.com
- OpenAI API docs: https://platform.openai.com/docs

---

**Made with ❤️ using LangChain, Pandas, and AI**
