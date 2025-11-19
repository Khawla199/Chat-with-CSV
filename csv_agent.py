"""
CSV Data Analysis Agent with AI-Powered Natural Language Interface
Specialized in analyzing employee attendance, vacation, and bounding box data.

Supports multiple LLM providers:
- OpenAI (GPT-4, GPT-3.5)
- Ollama (Llama 3, Mistral, etc.)
- Anthropic (Claude)
"""

import pandas as pd
from datetime import datetime
import os
from typing import Optional, Dict, Any, List
import json
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import ChatOllama
import warnings
warnings.filterwarnings('ignore')

# Optional imports for other providers
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

try:
    from langchain_anthropic import ChatAnthropic
except ImportError:
    ChatAnthropic = None


class CSVAnalysisAgent:
    """
    AI-Powered CSV Analysis Agent for analyzing employee data with:
    - employee_name
    - date
    - x, y, width, height (bounding box)
    - is_vacation
    
    Rules:
    - Saturday is the official off day
    - is_vacation = True means the employee was absent
    - Data on Saturday = off-day activity
    
    Supports multiple LLM providers:
    - OpenAI (default)
    - Ollama (Llama, Mistral, etc.) - local/free
    - Anthropic (Claude)
    """
    
    def __init__(self, csv_path: str, llm_provider: str = "ollama", model_name: str = "llama3.2", 
                 api_key: Optional[str] = None, temperature: float = 0):
        """
        Initialize the agent with a CSV file and LLM configuration.
        
        Args:
            csv_path: Path to the CSV file
            llm_provider: "ollama" (default, free), "openai", or "anthropic"
            model_name: Model name (e.g., "llama3.2", "mistral", "gpt-4", "claude-3-opus")
            api_key: API key for OpenAI/Anthropic (not needed for Ollama)
            temperature: Temperature for LLM responses (0 = deterministic)
        """
        self.csv_path = csv_path
        self.df = None
        self.llm_provider = llm_provider.lower()
        self.model_name = model_name
        self.api_key = api_key or os.getenv(f"{llm_provider.upper()}_API_KEY")
        self.temperature = temperature
        self.llm = None
        self.agent = None
        
        # Load CSV
        self.load_csv()
        
        # Initialize LLM
        self.initialize_llm()
        
        # Create the agent
        self.create_agent()
        
    def initialize_llm(self):
        """Initialize the language model based on provider."""
        print(f"\n🤖 Initializing {self.llm_provider.upper()} model: {self.model_name}...")
        
        try:
            if self.llm_provider == "ollama":
                # Ollama - FREE local models
                self.llm = ChatOllama(
                    model=self.model_name,
                    temperature=self.temperature
                )
                print(f"✓ Using Ollama with {self.model_name} (running locally)")
                
            elif self.llm_provider == "openai":
                # OpenAI - requires API key
                if not ChatOpenAI:
                    raise ValueError("langchain-openai not installed. Install with: pip install langchain-openai")
                if not self.api_key:
                    raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable.")
                self.llm = ChatOpenAI(
                    model=self.model_name,
                    temperature=self.temperature,
                    api_key=self.api_key
                )
                print(f"✓ Using OpenAI with {self.model_name}")
                
            elif self.llm_provider == "anthropic":
                # Anthropic Claude - requires API key
                if not ChatAnthropic:
                    raise ValueError("langchain-anthropic not installed. Install with: pip install langchain-anthropic")
                if not self.api_key:
                    raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY environment variable.")
                self.llm = ChatAnthropic(
                    model=self.model_name,
                    temperature=self.temperature,
                    api_key=self.api_key
                )
                print(f"✓ Using Anthropic with {self.model_name}")
                
            else:
                raise ValueError(f"Unknown provider: {self.llm_provider}. Use 'ollama', 'openai', or 'anthropic'")
                
        except Exception as e:
            print(f"❌ Error initializing LLM: {e}")
            if self.llm_provider == "ollama":
                print("\n💡 Make sure Ollama is installed and running:")
                print("   1. Install: https://ollama.ai")
                print(f"   2. Pull model: ollama pull {self.model_name}")
                print("   3. Verify: ollama list")
            raise
        
    def load_csv(self):
        """Load and validate the CSV file."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        
        self.df = pd.read_csv(self.csv_path)
        
        # Convert date column to datetime
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
            # Add day_of_week column
            self.df['day_of_week'] = self.df['date'].dt.day_name()
            # Add is_saturday column
            self.df['is_saturday'] = self.df['day_of_week'] == 'Saturday'
        
        # Convert is_vacation to boolean if it exists
        if 'is_vacation' in self.df.columns:
            self.df['is_vacation'] = self.df['is_vacation'].astype(bool)
        
        # Calculate bounding box area if bbox columns exist
        bbox_cols = ['x', 'y', 'width', 'height']
        if all(col in self.df.columns for col in bbox_cols):
            self.df['bbox_area'] = self.df['width'] * self.df['height']
        
        print(f"✓ CSV loaded successfully: {len(self.df)} rows")
        print(f"✓ Columns: {', '.join(self.df.columns.tolist())}")
    
    def create_agent(self):
        """Create the LangChain pandas dataframe agent with context."""
        
        # Create custom context/instructions for the agent
        context = """
You are working with a pandas dataframe in Python. The dataframe is named `df`.

IMPORTANT: You have access to a tool called `python_repl_ast`. 
To execute Python code, you MUST use this format:
Action: python_repl_ast
Action Input: <your python code here>

DATASET CONTEXT:
- Saturday is the OFFICIAL OFF DAY
- If is_vacation = True: the employee was ABSENT (on vacation)  
- If is_vacation = False: the employee was PRESENT
- Columns: employee_name, date, x, y, width, height, is_vacation, day_of_week, is_saturday, bbox_area

EXAMPLES:
Question: How many rows?
Action: python_repl_ast
Action Input: len(df)

Question: How many unique employees?
Action: python_repl_ast  
Action Input: df['employee_name'].nunique()

Question: Count vacation days per employee
Action: python_repl_ast
Action Input: df.groupby('employee_name')['is_vacation'].sum()

Always use python_repl_ast as your Action, not descriptive text.
        """
        
        try:
            self.agent = create_pandas_dataframe_agent(
                self.llm,
                self.df,
                verbose=True,
                allow_dangerous_code=True,  # Required for pandas agent
                prefix=context,
                max_iterations=15,
                agent_executor_kwargs={"handle_parsing_errors": True}
            )
            print("✓ AI Agent created successfully\n")
        except Exception as e:
            print(f"❌ Error creating agent: {e}")
            raise
        
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the dataset."""
        summary = {
            'total_rows': len(self.df),
            'columns': self.df.columns.tolist(),
            'date_range': None,
            'unique_employees': None,
            'total_vacations': None,
            'saturday_activities': None
        }
        
        if 'date' in self.df.columns:
            summary['date_range'] = {
                'start': self.df['date'].min().strftime('%Y-%m-%d'),
                'end': self.df['date'].max().strftime('%Y-%m-%d')
            }
        
        if 'employee_name' in self.df.columns:
            summary['unique_employees'] = self.df['employee_name'].nunique()
        
        if 'is_vacation' in self.df.columns:
            summary['total_vacations'] = int(self.df['is_vacation'].sum())
        
        if 'is_saturday' in self.df.columns:
            summary['saturday_activities'] = int(self.df['is_saturday'].sum())
        
        return summary
    
    def count_absences_by_month(self, year: int, month: int) -> int:
        """Count how many employees were absent in a specific month."""
        if 'is_vacation' not in self.df.columns or 'date' not in self.df.columns:
            return 0
        
        mask = (self.df['date'].dt.year == year) & \
               (self.df['date'].dt.month == month) & \
               (self.df['is_vacation'] == True)
        
        return int(mask.sum())
    
    def did_employee_work_on_saturday(self, employee_name: str) -> pd.DataFrame:
        """Check if an employee worked on Saturday."""
        if 'employee_name' not in self.df.columns or 'is_saturday' not in self.df.columns:
            return pd.DataFrame()
        
        mask = (self.df['employee_name'] == employee_name) & \
               (self.df['is_saturday'] == True)
        
        result = self.df[mask][['employee_name', 'date', 'is_vacation']].copy()
        return result
    
    def get_vacation_stats(self) -> pd.DataFrame:
        """Get vacation statistics per employee."""
        if 'employee_name' not in self.df.columns or 'is_vacation' not in self.df.columns:
            return pd.DataFrame()
        
        vacation_stats = self.df.groupby('employee_name').agg({
            'is_vacation': ['sum', 'count']
        }).reset_index()
        
        vacation_stats.columns = ['employee_name', 'vacation_days', 'total_days']
        vacation_stats['attendance_rate'] = (
            (vacation_stats['total_days'] - vacation_stats['vacation_days']) / 
            vacation_stats['total_days'] * 100
        ).round(2)
        
        return vacation_stats.sort_values('vacation_days', ascending=False)
    
    def get_employees_present_on_date(self, date_str: str) -> pd.DataFrame:
        """Get all employees present on a specific date."""
        if 'date' not in self.df.columns or 'is_vacation' not in self.df.columns:
            return pd.DataFrame()
        
        target_date = pd.to_datetime(date_str)
        mask = (self.df['date'] == target_date) & (self.df['is_vacation'] == False)
        
        return self.df[mask][['employee_name', 'date']].copy()
    
    def get_bbox_statistics(self) -> Dict[str, Any]:
        """Get statistics about bounding boxes."""
        bbox_cols = ['x', 'y', 'width', 'height']
        if not all(col in self.df.columns for col in bbox_cols):
            return {}
        
        stats = {
            'x': self.df['x'].describe().to_dict(),
            'y': self.df['y'].describe().to_dict(),
            'width': self.df['width'].describe().to_dict(),
            'height': self.df['height'].describe().to_dict(),
            'area': self.df['bbox_area'].describe().to_dict()
        }
        
        return stats
    
    def compare_employees(self, employee1: str, employee2: str) -> Dict[str, Any]:
        """Compare two employees across various metrics."""
        emp1_data = self.df[self.df['employee_name'] == employee1]
        emp2_data = self.df[self.df['employee_name'] == employee2]
        
        comparison = {
            'employee_1': employee1,
            'employee_2': employee2,
            'total_days': {
                employee1: len(emp1_data),
                employee2: len(emp2_data)
            }
        }
        
        if 'is_vacation' in self.df.columns:
            comparison['vacation_days'] = {
                employee1: int(emp1_data['is_vacation'].sum()),
                employee2: int(emp2_data['is_vacation'].sum())
            }
        
        if 'bbox_area' in self.df.columns:
            comparison['avg_bbox_area'] = {
                employee1: float(emp1_data['bbox_area'].mean()),
                employee2: float(emp2_data['bbox_area'].mean())
            }
        
        return comparison
    
    def detect_bbox_anomalies(self, threshold_percentile: float = 5) -> pd.DataFrame:
        """Detect anomalies in bounding box sizes (too small or too large)."""
        if 'bbox_area' not in self.df.columns:
            return pd.DataFrame()
        
        lower_threshold = self.df['bbox_area'].quantile(threshold_percentile / 100)
        upper_threshold = self.df['bbox_area'].quantile(1 - threshold_percentile / 100)
        
        anomalies = self.df[
            (self.df['bbox_area'] < lower_threshold) | 
            (self.df['bbox_area'] > upper_threshold)
        ].copy()
        
        anomalies['anomaly_type'] = anomalies['bbox_area'].apply(
            lambda x: 'too_small' if x < lower_threshold else 'too_large'
        )
        
        return anomalies[['employee_name', 'date', 'width', 'height', 'bbox_area', 'anomaly_type']]
    
    def ask(self, question: str) -> str:
        """
        Ask the AI agent a question about the CSV data.
        This uses the LLM to understand and answer naturally.
        
        Args:
            question: Natural language question about the data
            
        Returns:
            AI-generated answer based on the data
        """
        if not self.agent:
            return "Agent not initialized. Please check your LLM configuration."
        
        try:
            print(f"\n🤔 Question: {question}")
            print("🔍 Analyzing data...\n")
            
            # Use the agent to answer
            response = self.agent.invoke(question)
            
            # Extract the answer
            if isinstance(response, dict):
                answer = response.get('output', str(response))
            else:
                answer = str(response)
            
            return answer
            
        except Exception as e:
            return f"Error processing question: {str(e)}"
    
    def query(self, question: str) -> Any:
        """
        Natural language query interface.
        Parse the question and route to appropriate method.
        """
        question_lower = question.lower()
        
        # Count absences by month
        if 'how many' in question_lower and 'absent' in question_lower:
            # Try to extract month
            months = {
                'january': 1, 'february': 2, 'march': 3, 'april': 4,
                'may': 5, 'june': 6, 'july': 7, 'august': 8,
                'september': 9, 'october': 10, 'november': 11, 'december': 12
            }
            for month_name, month_num in months.items():
                if month_name in question_lower:
                    year = 2024  # Default year
                    count = self.count_absences_by_month(year, month_num)
                    return f"{count} employee(s) were absent in {month_name.capitalize()} {year}"
        
        # Check Saturday work
        if 'saturday' in question_lower and 'work' in question_lower:
            # Try to extract employee name
            for emp in self.df['employee_name'].unique():
                if emp.lower() in question_lower:
                    result = self.did_employee_work_on_saturday(emp)
                    if len(result) > 0:
                        return f"Yes, {emp} worked on Saturday:\n{result.to_string()}"
                    else:
                        return f"No, {emp} did not work on Saturday"
        
        # Vacation statistics
        if 'vacation' in question_lower and ('highest' in question_lower or 'most' in question_lower):
            stats = self.get_vacation_stats()
            if len(stats) > 0:
                top_employee = stats.iloc[0]
                return f"{top_employee['employee_name']} has the highest number of vacation days: {int(top_employee['vacation_days'])} days"
        
        # Bbox statistics
        if 'bbox' in question_lower or 'bounding box' in question_lower:
            if 'statistics' in question_lower or 'stats' in question_lower:
                return self.get_bbox_statistics()
            elif 'compare' in question_lower:
                employees = self.df['employee_name'].unique()[:2]
                if len(employees) >= 2:
                    return self.compare_employees(employees[0], employees[1])
        
        # Compare employees
        if 'compare' in question_lower:
            employees = self.df['employee_name'].unique()[:2]
            if len(employees) >= 2:
                return self.compare_employees(employees[0], employees[1])
        
        # Anomaly detection
        if 'anomal' in question_lower:
            return self.detect_bbox_anomalies()
        
        # Default: return summary
        return self.get_summary()


def main():
    """Main function to demonstrate the agent."""
    print("=" * 70)
    print("🤖 AI-Powered CSV Data Analysis Agent")
    print("=" * 70)
    
    # Configuration
    csv_file = "employee_data.csv"
    
    # LLM Provider Selection
    print("\n📋 Select LLM Provider:")
    print("1. Ollama (FREE, local - Llama, Mistral, etc.)")
    print("2. OpenAI (GPT-4, GPT-3.5)")
    print("3. Anthropic (Claude)")
    
    choice = input("\nEnter choice (1-3) [default: 1]: ").strip() or "1"
    
    if choice == "1":
        llm_provider = "ollama"
        print("\n🦙 Available Ollama models:")
        print("   - llama3.2 (recommended, lightweight)")
        print("   - llama3.1")
        print("   - mistral")
        print("   - codellama")
        model = input("Enter model name [default: llama3.2]: ").strip() or "llama3.2"
        api_key = None
    elif choice == "2":
        llm_provider = "openai"
        model = input("Enter model [default: gpt-4o-mini]: ").strip() or "gpt-4o-mini"
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            api_key = input("Enter OpenAI API key: ").strip()
    elif choice == "3":
        llm_provider = "anthropic"
        model = input("Enter model [default: claude-3-5-sonnet-20241022]: ").strip() or "claude-3-5-sonnet-20241022"
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            api_key = input("Enter Anthropic API key: ").strip()
    else:
        print("Invalid choice, using Ollama with llama3.2")
        llm_provider = "ollama"
        model = "llama3.2"
        api_key = None
    
    # Check if CSV exists
    if not os.path.exists(csv_file):
        print(f"\n⚠️  CSV file '{csv_file}' not found.")
        csv_file = input("Enter path to your CSV file: ").strip()
        if not os.path.exists(csv_file):
            print("❌ File not found. Exiting.")
            return
    
    try:
        # Initialize agent
        print("\n" + "=" * 70)
        agent = CSVAnalysisAgent(
            csv_path=csv_file,
            llm_provider=llm_provider,
            model_name=model,
            api_key=api_key,
            temperature=0
        )
        
        # Get summary
        print("\n📊 Dataset Summary:")
        summary = agent.get_summary()
        print(json.dumps(summary, indent=2))
        
        # Interactive AI Chat Mode
        print("\n" + "=" * 70)
        print("💬 AI Chat Mode - Ask anything about your data!")
        print("=" * 70)
        print("\nExample questions:")
        print("  • How many employees were absent in October?")
        print("  • Did Ahmad work on Saturday?")
        print("  • Compare bbox sizes between employees")
        print("  • Which employee has the most vacation days?")
        print("  • Show me employees present on 2024-07-15")
        print("  • What's the average bounding box area?")
        print("  • Find anomalies in the data")
        print("\nType 'exit' to quit\n")
        
        while True:
            question = input("❓ Your question: ").strip()
            if question.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not question:
                continue
            
            try:
                # Use AI agent to answer
                answer = agent.ask(question)
                print(f"\n💡 Answer:\n{answer}\n")
                print("-" * 70)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                
    except Exception as e:
        print(f"\n❌ Failed to initialize agent: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
