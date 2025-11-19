"""
Quick test script for the CSV Analysis Agent with Ollama
"""

from csv_agent import CSVAnalysisAgent
import os

print("=" * 70)
print("🧪 Testing CSV Analysis Agent with Ollama")
print("=" * 70)

# Check if CSV exists
csv_file = "employee_data.csv"
if not os.path.exists(csv_file):
    print("❌ Error: employee_data.csv not found")
    exit(1)

print("\n✓ CSV file found")

# Initialize agent with Ollama + Llama 3.2
print("\n🚀 Initializing agent with Ollama (llama3.2)...")

try:
    agent = CSVAnalysisAgent(
        csv_path=csv_file,
        llm_provider="ollama",
        model_name="llama3.2",
        temperature=0
    )
    
    print("\n✓ Agent initialized successfully!")
    
    # Test questions
    test_questions = [
        "How many total rows are in the dataset?",
        "How many unique employees are there?",
        "How many employees were absent in October 2024?",
        "Which employee has the most vacation days?"
    ]
    
    print("\n" + "=" * 70)
    print("🤖 Running Test Questions")
    print("=" * 70)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[Test {i}/4]")
        print(f"❓ Question: {question}")
        print("-" * 70)
        
        try:
            answer = agent.ask(question)
            print(f"\n💡 Answer:\n{answer}")
            print("\n✓ Success!")
        except Exception as e:
            print(f"\n❌ Error: {e}")
        
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("✅ All tests completed!")
    print("=" * 70)
    print("\nYou can now run: python csv_agent.py")
    print("To start the interactive chat interface!")
    
except Exception as e:
    print(f"\n❌ Failed to initialize agent: {e}")
    import traceback
    traceback.print_exc()
