"""
Simplified CSV Data Analysis Agent with Ollama
Direct approach for better reliability
"""

import pandas as pd
from datetime import datetime
import os
from typing import Optional, Dict, Any
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


class CSVAnalysisAgent:
    """
    AI-Powered CSV Analysis Agent using Ollama models.
    """
    
    def __init__(self, csv_path: str, model_name: str = "llama3.2"):
        """
        Initialize the agent with a CSV file.
        
        Args:
            csv_path: Path to the CSV file
            model_name: Ollama model name (default: llama3.2)
        """
        self.csv_path = csv_path
        self.df = None
        self.model_name = model_name
        self.llm = None
        
        # Load CSV
        self.load_csv()
        
        # Initialize LLM
        self.initialize_llm()
        
    def load_csv(self):
        """Load and validate the CSV file."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        
        self.df = pd.read_csv(self.csv_path)
        
        # Convert date column to datetime
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
            self.df['day_of_week'] = self.df['date'].dt.day_name()
            self.df['is_saturday'] = self.df['day_of_week'] == 'Saturday'
        
        # Convert is_vacation to boolean
        if 'is_vacation' in self.df.columns:
            self.df['is_vacation'] = self.df['is_vacation'].astype(bool)
        
        # Calculate bounding box area
        bbox_cols = ['x', 'y', 'width', 'height']
        if all(col in self.df.columns for col in bbox_cols):
            self.df['bbox_area'] = self.df['width'] * self.df['height']
        
        print(f"✓ CSV loaded: {len(self.df)} rows, {self.df['employee_name'].nunique()} employees")
        
    def initialize_llm(self):
        """Initialize Ollama model."""
        print(f"🤖 Initializing Ollama model: {self.model_name}...")
        
        try:
            self.llm = ChatOllama(
                model=self.model_name,
                temperature=0
            )
            print(f"✓ Ollama {self.model_name} ready!")
        except Exception as e:
            print(f"❌ Error: {e}")
            print("\n💡 Make sure Ollama is running:")
            print(f"   ollama pull {self.model_name}")
            raise
    
    def get_data_summary(self) -> str:
        """Get a text summary of the dataset for the LLM."""
        summary_parts = []
        
        summary_parts.append(f"Dataset: {len(self.df)} rows")
        summary_parts.append(f"Columns: {', '.join(self.df.columns.tolist())}")
        summary_parts.append(f"Column types: {dict(self.df.dtypes)}")
        
        if 'employee_name' in self.df.columns:
            employees = self.df['employee_name'].unique().tolist()
            summary_parts.append(f"Employees ({len(employees)}): {', '.join(employees)}")
        
        if 'date' in self.df.columns:
            summary_parts.append(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")
            summary_parts.append(f"Note: date column is datetime type, NOT string")
        
        if 'is_vacation' in self.df.columns:
            total_vacations = self.df['is_vacation'].sum()
            summary_parts.append(f"Total vacation days: {total_vacations}")
            summary_parts.append(f"Note: is_vacation is boolean (True/False)")
        
        return "\n".join(summary_parts)
    
    def execute_pandas_code(self, code: str) -> Any:
        """Safely execute pandas code and return the result."""
        try:
            # Create a local namespace with df and pandas
            local_vars = {'df': self.df, 'pd': pd}
            
            # Try to evaluate as expression first
            try:
                result = eval(code, {"__builtins__": {}}, local_vars)
                return result
            except SyntaxError:
                # If it's not an expression, try exec (for multi-line or statements)
                exec(code, {"__builtins__": {}}, local_vars)
                # Try to find a result variable or return the modified df
                if 'result' in local_vars:
                    return local_vars['result']
                return "Code executed successfully"
                
        except Exception as e:
            return f"Error: {e}"
    
    def ask(self, question: str) -> str:
        """
        Ask a question about the CSV data using AI.
        
        Args:
            question: Natural language question
            
        Returns:
            AI-generated answer
        """
        print(f"\n🤔 Question: {question}")
        print("🔍 Analyzing...")
        
        # Create system context
        system_context = f"""You are a data analysis assistant. You have access to a pandas DataFrame with employee attendance data.

DATASET INFO:
{self.get_data_summary()}

CONTEXT RULES:
- Saturday is the official off day
- is_vacation = True means the employee was ABSENT
- is_vacation = False means the employee was PRESENT  
- bbox_area = width * height (bounding box size)

SAMPLE DATA (first 3 rows):
{self.df.head(3).to_string()}

Your task: Answer the user's question directly using the data. 
Provide specific numbers and facts. Be concise and accurate.

If you need to perform calculations, describe what you would calculate, but provide a direct answer based on the data shown."""

        user_prompt = f"""Question: {question}

Analyze the dataset and provide a clear, specific answer with numbers."""
        
        try:
            # Call LLM
            messages = [
                SystemMessage(content=system_context),
                HumanMessage(content=user_prompt)
            ]
            
            response = self.llm.invoke(messages)
            answer = response.content
            
            return answer
            
        except Exception as e:
            return f"Error: {e}"
    
    def ask_with_code(self, question: str) -> str:
        """
        Ask a question and let the AI generate pandas code to answer it.
        """
        print(f"\n🤔 Question: {question}")
        print("🔍 Generating code...")
        
        system_context = f"""You are a Python pandas expert. Generate pandas code to answer questions about a DataFrame called 'df'.

DATASET INFO:
{self.get_data_summary()}

SAMPLE DATA:
{self.df.head(3).to_string()}

Rules:
- Return ONLY executable Python code, no explanations
- Use 'df' as the DataFrame variable
- Code should return a result (number, string, or small dataframe)
- Keep it simple and direct
- date column is datetime type - use .dt accessor for date operations
- is_vacation is boolean - use == True or == False

Examples:
Question: "How many unique employees?"
Code: df['employee_name'].nunique()

Question: "Total vacation days?"  
Code: df['is_vacation'].sum()

Question: "Count absences in October 2024?"
Code: df[(df['date'].dt.year == 2024) & (df['date'].dt.month == 10) & (df['is_vacation'] == True)].shape[0]

Question: "Employee with most vacations?"
Code: df[df['is_vacation'] == True].groupby('employee_name').size().idxmax()

Question: "List employee names?"
Code: df['employee_name'].unique().tolist()

IMPORTANT: Return single-line expressions only. Do NOT use print() statements."""

        user_prompt = f"Question: {question}\nCode:"
        
        try:
            # Get code from LLM
            messages = [
                SystemMessage(content=system_context),
                HumanMessage(content=user_prompt)
            ]
            
            response = self.llm.invoke(messages)
            code = response.content.strip()
            
            # Clean up code (remove markdown formatting if present)
            if '```' in code:
                code = code.split('```')[1]
                if code.startswith('python'):
                    code = code[6:]
                code = code.strip()
            
            print(f"💻 Generated code: {code}")
            
            # Execute the code
            result = self.execute_pandas_code(code)
            
            print(f"✓ Result: {result}")
            
            # Format the answer
            if isinstance(result, (pd.DataFrame, pd.Series)) and len(str(result)) < 500:
                answer = f"Result:\n{result}"
            else:
                answer = f"Answer: {result}"
            
            return answer
            
        except Exception as e:
            return f"Error: {e}"


def main():
    """Test the agent"""
    print("=" * 70)
    print("🤖 CSV Analysis Agent with Ollama")
    print("=" * 70)
    
    # Initialize
    agent = CSVAnalysisAgent(
        csv_path="employee_data.csv",
        model_name="llama3.2"
    )
    
    print("\n" + "=" * 70)
    print("💬 Interactive Mode")
    print("=" * 70)
    print("Type 'quit' to exit\n")
    
    # Interactive loop
    while True:
        question = input("❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            # Try code generation approach first
            answer = agent.ask_with_code(question)
            print(f"\n💡 {answer}\n")
            print("-" * 70)
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
