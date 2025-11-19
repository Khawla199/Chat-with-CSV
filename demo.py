"""
Comprehensive test of the CSV Agent with Ollama
"""

from csv_agent_simple import CSVAnalysisAgent

print("=" * 70)
print("🎯 CSV Analysis Agent - Ollama Demo")
print("=" * 70)

# Initialize agent
agent = CSVAnalysisAgent(csv_path="employee_data.csv", model_name="llama3.2")

# Comprehensive test questions
test_questions = [
    "How many total rows are in the dataset?",
    "How many unique employees are there?",
    "How many employees were absent in October 2024?",
    "Which employee has the most vacation days?",
    "What is the average bounding box area?",
    "Did Ahmad work on any Saturday?",
    "List all unique employee names",
]

print("\n" + "=" * 70)
print("🧪 Running Test Questions")
print("=" * 70)

for i, question in enumerate(test_questions, 1):
    print(f"\n[Question {i}/{len(test_questions)}]")
    print(f"❓ {question}")
    print("-" * 70)
    
    try:
        answer = agent.ask_with_code(question)
        print(f"💡 {answer}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print()

print("=" * 70)
print("✅ Demo Complete!")
print("=" * 70)
print("\nTo start interactive mode, run:")
print("  python csv_agent_simple.py")
