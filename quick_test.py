"""Quick test of the simplified agent"""

from csv_agent_simple import CSVAnalysisAgent

print("🧪 Testing Simplified Agent\n")

# Initialize
agent = CSVAnalysisAgent(
    csv_path="employee_data.csv",
    model_name="llama3.2"
)

# Test questions
questions = [
    "How many unique employees are there?",
    "How many employees were absent in October 2024?",
    "Which employee has the most vacation days?",
]

print("\n" + "=" * 70)
for i, q in enumerate(questions, 1):
    print(f"\n[Test {i}] {q}")
    try:
        answer = agent.ask_with_code(q)
        print(f"💡 {answer}")
    except Exception as e:
        print(f"❌ Error: {e}")
    print("-" * 70)
