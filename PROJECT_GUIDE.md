# Project 4: Tool-Calling AI Agent — COMPLETED

## What We Built

An AI agent that can DECIDE which tool to use based on the user's question, RUN the tool, and use the result to answer. This is the ReAct (Reasoning + Acting) pattern.

**Actual output we got:**
```
You: What's the weather in Hyderabad?
  --- Agent Action ---
  Tool: get_weather
  Args: {'city': 'Hyderabad'}
  Result: Weather in Hyderabad: 34°C, Sunny, Humidity: 45%
  ---------------------
AI: The current weather in Hyderabad is 34°C, with sunny conditions and a humidity of 45%.

You: What time is it?
  --- Agent Action ---
  Tool: get_current_time
  Args: None
  Result: Date: 2026-07-14, Time: 07:50:07, Day: Tuesday
  ---------------------
AI: The current time is 07:50:07.

You: What is the leave policy?
  --- Agent Action ---
  Tool: search_knowledge
  Args: {'query': 'leave policy'}
  Result: Annual Leave: 24 days, Sick Leave: 12 days, Casual Leave: 6 days per year.
  ---------------------
AI: Your company's leave policy includes: Annual Leave: 24 days, Sick Leave: 12 days, Casual Leave: 6 days per year.
```

---

## How Tool Calling Works

```
User: "What's the weather in Hyderabad?"
         |
         v
LLM receives: question + list of available tools
         |
         v
LLM thinks: "I have get_weather, get_current_time, search_knowledge.
             This question is about weather. I should call get_weather."
         |
         v
LLM outputs: "Call get_weather with city=Hyderabad"
  (LLM does NOT run the function — it only DECIDES)
         |
         v
YOUR CODE runs: get_weather("Hyderabad") → "34°C, Sunny"
         |
         v
YOUR CODE sends result back to LLM
         |
         v
LLM reads result and gives final answer:
  "The weather in Hyderabad is 34°C and Sunny"
```

**Key insight:** The LLM NEVER runs any code. It only decides which tool to use. Your code does the actual execution.

---

## What We Learned (Detailed Explanations)

### 1. What is Tool Calling?

Tool calling = giving the LLM the ability to use external functions.

| Without Tools | With Tools |
|---|---|
| LLM can only answer from its training data | LLM can call functions to get real-time data |
| "What's the weather?" → "I don't have real-time data" | "What's the weather?" → calls API → "34°C, Sunny" |
| LLM is just a chatbot | LLM becomes an AGENT |

**Tool calling is what turns a chatbot into an agent.**

---

### 2. What is a "Tool"?

A tool is just a **regular Python function** that you write:

```python
def get_weather(city):
    return "34°C, Sunny"

def get_current_time():
    return "2026-07-14, 07:50 AM"

def search_knowledge(query):
    return "Annual Leave: 24 days..."
```

Nothing to download or install. Any Python function can be a tool.

**In production, tools could be:**
- `search_insurance_plans(query)` → RAG system searching documents
- `check_eligibility(patient_id)` → Database query
- `send_email(to, subject, body)` → SendGrid API call
- `create_jira_ticket(title, description)` → Jira API call
- `query_database(sql)` → Run SQL query

---

### 3. Tool Schema — Telling the LLM What Tools Exist

The LLM can't see your Python functions. You need to DESCRIBE them in JSON:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",                              # function name
            "description": "Get weather for a city in India",   # LLM reads this to decide
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",                       # parameter type
                        "description": "City name"              # helps LLM know what to pass
                    }
                },
                "required": ["city"]                            # must provide this
            }
        }
    }
]
```

**Think of it like a restaurant menu:**
- The menu (tool schema) tells the customer (LLM) what's available
- The customer reads the menu and decides what to order
- The kitchen (your code) actually makes the food

**The description is critical.** If you write a bad description, the LLM won't know when to use the tool.

---

### 4. The ReAct Pattern (Reasoning + Acting)

ReAct = the LLM Reasons about what to do, then Acts by calling a tool.

```
REASON: "The user is asking about weather. I have a get_weather tool. I should use it."
ACT:    "Call get_weather with city=Hyderabad"
OBSERVE: "Result: 34°C, Sunny"
ANSWER: "The weather in Hyderabad is 34°C and Sunny"
```

This is the core pattern of ALL AI agents:
1. **Reason** — think about what tool to use
2. **Act** — call the tool
3. **Observe** — read the result
4. **Answer** — respond to the user

---

### 5. How tool_choice Works

```python
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=messages,
    tools=tools,
    tool_choice="auto"  # ← LLM decides on its own
)
```

| tool_choice value | Behavior |
|---|---|
| `"auto"` | LLM decides whether to use a tool or answer directly |
| `"none"` | LLM never uses tools, always answers directly |
| `{"type": "function", "function": {"name": "get_weather"}}` | Force LLM to use a specific tool |

We used `"auto"` — the LLM decides on its own. This is the most common in production.

---

### 6. Mapping Tool Names to Functions

```python
available_tools = {
    "get_weather": get_weather,
    "get_current_time": get_current_time,
    "search_knowledge": search_knowledge,
}
```

When the LLM says "call get_weather", your code looks up this dictionary to find the actual Python function to run. This is the bridge between the LLM's decision and your code's execution.

---

### 7. Error Handling for Tool Calls

```python
try:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    # ... process tool calls ...
except Exception as e:
    # If tool calling fails, retry without tools
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages  # no tools parameter
    )
```

Sometimes the LLM generates a malformed tool call. The fallback retries without tools so the agent doesn't crash.

---

### 8. Fake Tools vs Real Tools

| Tool | Fake (This Project) | Real (Production) |
|---|---|---|
| get_weather | Hardcoded dictionary of 4 cities | Calls weather API (any city worldwide) |
| get_current_time | datetime.now() — already real! | Same |
| search_knowledge | Hardcoded dictionary of 5 topics | RAG system (ChromaDB/PGVector + embeddings) |

**The tool calling mechanism is exactly the same.** Only the function internals change. Swapping a fake function for a real API call requires zero changes to the tool calling logic.

---

## How This Connects to Your Work Projects

| This Project (Learning) | eMedicareMatch (Production) |
|---|---|
| get_weather() — simulated | check_enrollment() — real database query |
| search_knowledge() — hardcoded dict | search_plans() — RAG with PGVector + LangChain |
| get_current_time() — datetime | get_assessment_summary() — real data processing |
| 3 simple tools | Multiple tools for enrollment, search, eligibility |
| Terminal interaction | FastAPI REST API + Twilio voice |
| Groq LLM | Azure OpenAI GPT-4o |

Same pattern, different scale.

---

## Common Interview Questions & Answers

**Q: What is tool calling?**
A: "Tool calling lets the LLM use external functions. Instead of just answering from training data, the LLM can decide to call a function — like searching a database, calling an API, or querying a knowledge base — and use the result to answer."

**Q: What is the ReAct pattern?**
A: "Reason + Act. The LLM reasons about which tool to use, acts by calling it, observes the result, then answers. It's the core loop of every AI agent."

**Q: How does the LLM know which tool to use?**
A: "We provide a JSON schema describing each tool — its name, description, and parameters. The LLM reads these descriptions and decides which tool matches the user's question. Good descriptions are critical."

**Q: Does the LLM actually run the code?**
A: "No. The LLM only outputs a decision — 'call function X with parameters Y'. Our code parses this decision, runs the actual function, and sends the result back to the LLM."

**Q: What if the tool call fails?**
A: "We wrap tool calls in try/except. If a tool call fails, we retry without tools so the agent falls back to answering from its training data instead of crashing."

**Q: What is MCP (Model Context Protocol)?**
A: "MCP is a standard protocol for connecting LLM agents to external tools and data sources. Instead of each agent defining tools differently, MCP provides a universal way to expose tools — like USB for AI. Any MCP-compatible tool works with any MCP-compatible agent."

**Q: Difference between tool calling and RAG?**
A: "RAG is one specific technique — searching documents using embeddings and vector databases. Tool calling is the mechanism that lets the LLM decide WHICH function to call. In production, RAG can be one of the tools available to the agent. Tool calling decides when to use RAG."

---

## Concepts Mapped to Roadmap (balajichippada.com/roadmap)

| Roadmap Phase | Concept | Where We Used It |
|---|---|---|
| Phase 5 | Function calling and tool use | LLM calls get_weather, get_current_time, search_knowledge |
| Phase 5 | Tool schema design (JSON Schema) | tools list with name, description, parameters |
| Phase 5 | ReAct pattern | Reason → Act → Observe → Answer loop |
| Phase 5 | Tool security & error handling | try/except fallback when tool calls fail |
| Phase 3 | LLM API calls | Groq API with Llama 3.3 70B |
| Phase 3 | System prompts | "Use tools when available instead of guessing" |

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Llama 3.3 70B via Groq |
| Language | Python 3.12 |
| Packages | groq, python-dotenv |
| Pattern | ReAct (Reasoning + Acting) |

---

## Project Structure

```
tool-agent/
├── .env              # GROQ_API_KEY
├── .gitignore        # venv/, .env, __pycache__/
├── tool_agent.py     # Complete tool-calling agent
├── venv/             # Python virtual environment
└── PROJECT_GUIDE.md  # This file
```

---

## Key Takeaways

1. **Tools are just Python functions** — nothing to download or install
2. **Tool schema** tells the LLM what tools exist and how to use them
3. **LLM decides, your code executes** — LLM never runs code directly
4. **ReAct pattern** = Reason + Act + Observe + Answer — core of every AI agent
5. **Fake tools for learning, real APIs for production** — the mechanism is the same
6. **Tool calling + RAG = production AI agent** — tool calling decides WHEN to search, RAG does the actual searching

---

## Next: Phase 6 — Memory & Context Engineering
