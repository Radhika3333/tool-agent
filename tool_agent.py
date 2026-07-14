import os                                                                                     
import json                                                                                   
from datetime import datetime                                                                 
from dotenv import load_dotenv                                                                
from groq import Groq                                                                      

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
                                                                                            
# ============================================================
# STEP 1: Define the tools (functions the AI can call)                                        
# ============================================================                                
# These are regular Python functions. The LLM doesn't run them —
# it DECIDES which one to call, then YOUR code runs it.                                       
                                                                                            
def get_weather(city):                                                                        
    """Simulate getting weather for a city"""                                                 
    # In production, this would call a real weather API                                       
    weather_data = {
        "hyderabad": {"temp": "34°C", "condition": "Sunny", "humidity": "45%"},               
        "mumbai": {"temp": "30°C", "condition": "Rainy", "humidity": "85%"},                  
        "delhi": {"temp": "38°C", "condition": "Hazy", "humidity": "40%"},
        "bangalore": {"temp": "26°C", "condition": "Cloudy", "humidity": "65%"},              
    }                                                                                      
    city_lower = city.lower()                                                                 
    if city_lower in weather_data:                                                            
        data = weather_data[city_lower]
        return f"Weather in {city}: {data['temp']}, {data['condition']}, Humidity: {data['humidity']}"                                                                           
    return f"Weather data not available for {city}"
                                                                                            
def get_current_time():                                                                    
    """Get current date and time"""
    now = datetime.now()                                                                      
    return now.strftime("Date: %Y-%m-%d, Time: %H:%M:%S, Day: %A")
                                                                                            
def search_knowledge(query):                                                               
    """Search internal knowledge base"""                                                      
    # Simulated knowledge base - in production, this would be your RAG system              
    knowledge = {                                                                             
        "leave": "Annual Leave: 24 days, Sick Leave: 12 days, Casual Leave: 6 days per year.",
        "onboarding": "Day 1: HR welcome + laptop. Week 1: Meet team lead + buddy. Month 1: Complete checklist.",                                                                         
        "tech": "Frontend: React + TypeScript. Backend: Node.js + FastAPI. DB: PostgreSQL + MongoDB. Infra: AWS + Kubernetes.",                                                           
        "salary": "Salary is credited on the last working day of each month via bank transfer.",                                                                                   
        "wfh": "Work from home allowed 3 days per week with manager approval.",            
    }                                                                                         
    for key, value in knowledge.items():                                                   
        if key in query.lower():                                                              
            return value
    return "No information found for this query."

# ============================================================
# STEP 2: Define tool schemas (tell the LLM what tools exist)
# ============================================================
# The LLM needs to know: tool name, description, and parameters.
# This is like giving someone a menu — they read it and decide
# what to order. The LLM reads this and decides which tool to call.

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city in India",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. Hyderabad, Mumbai"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date, time, and day of the week",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search company knowledge base for information about leave policy, onboarding, tech stack, salary, or work from home policy",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query, e.g. leave policy, onboarding process"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# ============================================================
# STEP 3: Map tool names to actual functions
# ============================================================
# When the LLM says "call get_weather", we need to know which
# Python function to actually run. This dictionary maps names to functions.

available_tools = {
    "get_weather": get_weather,
    "get_current_time": get_current_time,
    "search_knowledge": search_knowledge,
}

# ============================================================
# STEP 4: The Agent Loop (ReAct pattern)
# ============================================================
# This is the core of an AI agent:
# 1. Send user question + tools list to LLM
# 2. LLM decides: answer directly OR call a tool
# 3. If tool call → run the tool → send result back to LLM
# 4. LLM gives final answer using the tool result

def run_agent(user_question):                                                              
    """Run the agent with tool calling"""                                                     
    print(f"\nYou: {user_question}")
                                                                                            
    messages = [                                                                           
        {
            "role": "system",                                                                 
            "content": "You are a helpful assistant. Use the provided tools to answer questions. Always use a tool when available instead of guessing."                             
        },                                                                                 
        {
            "role": "user",
            "content": user_question
        }                                                                                     
    ]
                                                                                            
    try:                                                                                   
        # Step 1: Send question + tools to LLM
        response = client.chat.completions.create(                                            
            model="llama-3.3-70b-versatile",
            messages=messages,                                                                
            tools=tools,                                                                   
            tool_choice="auto"
        )                                                                                     

        message = response.choices[0].message                                                 
                                                                                            
        # Step 2: Check if LLM wants to call a tool
        if message.tool_calls:
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name                                           
                tool_args = json.loads(tool_call.function.arguments)
                                                                                            
                print(f"\n  --- Agent Action ---")                                         
                print(f"  Tool: {tool_name}")
                print(f"  Args: {tool_args}")                                                 

                # Step 3: Run the tool                                                        
                tool_function = available_tools[tool_name]                                 
                if tool_args:                                                                 
                    result = tool_function(**tool_args)
                else:                                                                         
                    result = tool_function()                                               

                print(f"  Result: {result}")                                                  
                print(f"  ---------------------")
                                                                                            
                # Step 4: Send tool result back to LLM                                     
                messages.append(message)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,                                             
                    "content": result
                })                                                                            
                                                                                            
            # Step 5: LLM gives final answer using tool result                                
            final_response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",                                              
                messages=messages                                                          
            )                                                                                 
            print(f"\nAI: {final_response.choices[0].message.content}")
        else:                                                                                 
            # LLM answered directly without tools                                          
            print(f"\nAI: {message.content}")                                                 

    except Exception as e:                                                                    
        # If tool calling fails, retry without tools                                       
        print(f"\n  [Tool call failed, answering directly...]")
        response = client.chat.completions.create(                                            
            model="llama-3.3-70b-versatile",                                                  
            messages=messages                                                                 
        )                                                                                     
        print(f"\nAI: {response.choices[0].message.content}") 

# ============================================================
# STEP 5: Interactive loop
# ============================================================

if __name__ == "__main__":
    print("\n=== Tool-Calling Agent ===")
    print("Ask me about weather, time, or company policies.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        run_agent(question)                                                                   
        print()