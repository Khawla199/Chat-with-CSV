# 🚀 Quick Start - CSV Agent with Ollama

## ✅ You're Ready to Go!

Your AI-powered CSV analysis agent is set up and working with **Ollama (Llama 3.2)** - completely FREE and running locally!

## 🎯 Run the Agent

### Interactive Mode

```bash
python csv_agent_simple.py
```

Then ask questions like:
- "How many employees were absent in October?"
- "Which employee has the most vacation days?"
- "What is the average bounding box area?"
- "Did Ahmad work on Saturday?"
- "Show me all vacation days"

### Quick Demo

```bash
python demo.py
```

See automated examples of what the agent can do.

## 📊 What Just Happened?

✅ **Ollama installed**: Llama 3.2 model ready  
✅ **Python environment**: All dependencies installed  
✅ **Sample data**: `employee_data.csv` with 68 rows, 8 employees  
✅ **Agent working**: Can answer questions naturally!

## 💬 Example Session

```
❓ Your question: How many employees were absent in October?

🤔 Question: How many employees were absent in October?
🔍 Generating code...
💻 Generated code: df[(df['date'].dt.month == 10) & (df['is_vacation'] == True)].shape[0]
✓ Result: 15
💡 Answer: 15
```

## 🎨 Try These Questions

**Basic Stats:**
- How many total rows?
- How many unique employees?
- List all employee names

**Attendance:**
- How many vacation days in total?
- Which employee was absent the most?
- Show me all absences in October

**Weekend Work:**
- Did any employee work on Saturday?
- Show all Saturday activities
- Count weekend work per employee

**Bounding Box:**
- What's the average bounding box area?
- Find the largest bbox
- Compare bbox sizes by employee

## 🔧 Files Overview

- **`csv_agent_simple.py`** - Main agent (RECOMMENDED)
- **`demo.py`** - Quick demonstration
- **`employee_data.csv`** - Sample data
- **`csv_agent.py`** - Advanced version (with LangChain agent)

## 💡 Using Your Own Data

Replace `employee_data.csv` with your CSV file. Required columns:
- `employee_name`
- `date` (YYYY-MM-DD format)
- `is_vacation` (True/False)

Optional:
- `x`, `y`, `width`, `height` (bounding box)

## 🎓 How It Works

1. **You ask** a question in plain English
2. **AI (Llama 3.2)** generates pandas code to answer it
3. **Agent executes** the code on your CSV
4. **You get** a clear, data-driven answer

## 🆘 Troubleshooting

**If Ollama connection fails:**
```bash
ollama serve
ollama list  # Check models
ollama pull llama3.2  # If needed
```

**If packages missing:**
```bash
pip install pandas langchain langchain-ollama langchain-core
```

## 🌟 Next Steps

- Try with your own CSV data
- Ask complex questions
- Modify `csv_agent_simple.py` for custom logic
- Try other Ollama models: `mistral`, `llama3.1`

---

**Ready?** Run: `python csv_agent_simple.py` 🚀
