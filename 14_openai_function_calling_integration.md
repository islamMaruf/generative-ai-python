# Chapter 14: OpenAI Function Calling: Connecting LLMs to External APIs

## 1. Concept Overview

Large language models are trained on static datasets with knowledge cutoffs. When you ask ChatGPT "What's the weather in Delhi right now?", it cannot access real-time data—it only knows patterns from training. Function calling solves this fundamental limitation by giving LLMs the ability to request external data dynamically.

**The Problem**: LLMs cannot:
- Access real-time information (weather, stock prices, news)
- Query databases for user-specific data (account balances, order history)
- Interact with third-party services (Slack notifications, calendar scheduling)
- Retrieve information beyond their training cutoff date

**The Solution**: Function calling acts as a bridge. Instead of hallucinating weather data, the LLM can say "I need to call `get_current_weather('Delhi')`". Your application executes that function, retrieves real data from an API, and feeds it back to the LLM for a natural language response.

This architecture transforms LLMs from static knowledge bases into dynamic agents that can interact with the real world through APIs, databases, and external services—all without fine-tuning the model.

---

## 2. Core Theory

### Function Calling Architecture

The function calling workflow follows a multi-step conversation pattern between your application, the LLM, and external APIs:

```
User Query → LLM Decision → Function Call Request → API Execution → Data Return → LLM Interpretation → Natural Response
```

**Visual Flow**:
```
┌─────────────┐         ┌──────────────────┐         ┌──────────────────┐
│   User      │ prompt  │   OpenAI LLM     │  JSON   │  Your Function   │
│   "Weather  │────────>│   (GPT-3.5/4)    │────────>│  get_weather()   │
│   in Delhi?"│         │                  │  schema │                  │
└─────────────┘         └──────────────────┘         └──────────────────┘
                                │                              │
                                │                              ↓
                                │                     ┌──────────────────┐
                                │      JSON data      │  Third-Party API │
                                │<────────────────────│  (RapidAPI)      │
                                │                     └──────────────────┘
                                │                              │
                                ↓                              ↓
                        ┌──────────────────┐         ┌──────────────────┐
                        │  Natural Language│         │  Weather Database│
                        │  Response: "It's │         │  {temp: 32°C...} │
                        │  32°C in Delhi"  │         └──────────────────┘
                        └──────────────────┘
```

### JSON Function Schema Format

To enable function calling, you must define each function in a specific JSON schema that tells the LLM:
- **name**: The function identifier (e.g., `get_current_weather`)
- **description**: What the function does (LLM uses this to decide when to call it)
- **parameters**: JSON Schema format defining expected inputs
- **required**: Which parameters are mandatory

Example schema structure:
```python
functions = [
    {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name (e.g., Delhi, Mumbai, Bangalore)"
                }
            },
            "required": ["location"]
        }
    }
]
```

### Message Flow Architecture

Function calling uses OpenAI's chat completion format with multi-turn conversations stored in a `messages` list:

**Step 1 - Initial User Prompt**:
```python
messages = [
    {"role": "user", "content": "What's the temperature in Delhi?"}
]

response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=messages,
    functions=functions  # Pass function definitions
)
```

**Step 2 - LLM Requests Function Call**:
The response contains a `function_call` object (not a text response):
```python
{
    "finish_reason": "function_call",
    "message": {
        "role": "assistant",
        "function_call": {
            "name": "get_current_weather",
            "arguments": '{"location": "Delhi"}'  # Extracted from prompt
        }
    }
}
```

**Step 3 - Execute Function & Append Result**:
```python
# Extract function details
function_name = response["choices"][0]["message"]["function_call"]["name"]
arguments = json.loads(response["choices"][0]["message"]["function_call"]["arguments"])

# Execute your Python function
weather_data = get_current_weather(arguments["location"])

# Append assistant's function call request to messages
messages.append(response["choices"][0]["message"])

# Append function execution result
messages.append({
    "role": "function",
    "name": function_name,
    "content": json.dumps(weather_data)
})
```

**Step 4 - Get Natural Language Response**:
```python
final_response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=messages  # Now contains user prompt + function call + function result
)

print(final_response["choices"][0]["message"]["content"])
# Output: "The current temperature in Delhi is 32°C"
```

### Difference from Fine-Tuning

| Approach | Cost | Flexibility | Use Case |
|----------|------|-------------|----------|
| **Function Calling** | $0.002 per request | Can change functions instantly | Real-time data, external APIs |
| **Fine-Tuning** | $0.008 per 1K tokens (training) + inference | Requires retraining to update | Domain-specific knowledge, style |

Function calling avoids expensive model retraining when you need to add new data sources or APIs. Instead of fine-tuning a model with weather patterns, you simply define a new function—no retraining required.

### How LLMs Communicate with External APIs

The LLM **never directly calls APIs**—it only generates structured JSON requests. Your application layer:
1. Parses the LLM's function call request
2. Executes the actual Python function that hits the API
3. Handles authentication, error handling, rate limiting
4. Returns the API response to the LLM for interpretation

This separation ensures security (the LLM never sees API keys) and flexibility (you control which APIs are accessible).

---

## 3. Practical Examples

### Complete Weather API Integration

This example demonstrates a full implementation using RapidAPI's Weather API with OpenAI function calling.

#### Step 1: RapidAPI Setup

1. Sign up at [RapidAPI.com](https://rapidapi.com)
2. Subscribe to a weather API (e.g., "Weather API" by weatherapi.com)
3. Copy your **API Key** and **API Host** from the dashboard
4. Test the endpoint in RapidAPI's testing interface

#### Step 2: Create the Python Function

```python
import requests
import json
import openai

def get_current_weather(location):
    """
    Fetches current weather data from RapidAPI Weather API
    
    Args:
        location (str): City name (e.g., "Delhi", "Mumbai", "Bangalore")
    
    Returns:
        dict: JSON response with weather data
    """
    url = "https://weatherapi-com.p.rapidapi.com/current.json"
    
    querystring = {"q": location}
    
    headers = {
        "X-RapidAPI-Key": "your_rapidapi_key_here",  # Replace with your key
        "X-RapidAPI-Host": "weatherapi-com.p.rapidapi.com"
    }
    
    response = requests.get(url, headers=headers, params=querystring)
    
    # Return JSON response
    return response.json()
```

**Test the function**:
```python
# Test with Delhi
weather_data = get_current_weather("Delhi")
print(weather_data)

# Output example:
# {
#     "location": {
#         "name": "Delhi",
#         "region": "Delhi",
#         "country": "India",
#         "lat": 28.67,
#         "lon": 77.22
#     },
#     "current": {
#         "temp_c": 32.0,
#         "condition": {"text": "Partly cloudy"},
#         "humidity": 45,
#         "feelslike_c": 35.2
#     }
# }
```

#### Step 3: Define Function Schema for OpenAI

```python
functions = [
    {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location. Use this when users ask about weather, temperature, or climate conditions.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city name (e.g., Delhi, Mumbai, Bangalore)"
                }
            },
            "required": ["location"]
        }
    }
]
```

**Critical points**:
- **description**: Should be detailed enough for the LLM to understand when to call the function
- **parameters.properties**: Matches your function's arguments
- **required**: Ensures the LLM always provides necessary inputs

#### Step 4: Implement Multi-Turn Conversation

```python
import openai

openai.api_key = "your_openai_api_key"

# Initialize messages list
messages = [
    {"role": "user", "content": "What is the temperature in Delhi?"}
]

# First API call with function definition
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=messages,
    functions=functions
)

# Check if LLM wants to call a function
response_message = response["choices"][0]["message"]

if response_message.get("function_call"):
    # Extract function call details
    function_name = response_message["function_call"]["name"]
    function_args = json.loads(response_message["function_call"]["arguments"])
    
    print(f"LLM wants to call: {function_name}")
    print(f"With arguments: {function_args}")
    
    # Output:
    # LLM wants to call: get_current_weather
    # With arguments: {'location': 'Delhi'}
    
    # Execute the actual function
    if function_name == "get_current_weather":
        weather_data = get_current_weather(function_args["location"])
    
    # Append the assistant's function call request to messages
    messages.append(response_message)
    
    # Append the function execution result
    messages.append({
        "role": "function",
        "name": function_name,
        "content": json.dumps(weather_data)
    })
    
    # Second API call with function result
    final_response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=messages
    )
    
    print(final_response["choices"][0]["message"]["content"])
    # Output: "The current temperature in Delhi is 32°C with partly cloudy conditions."
```

#### Step 5: Complete Working Example with Multiple Cities

```python
def chat_with_weather_bot(user_message):
    """
    Complete function calling workflow for weather queries
    """
    messages = [{"role": "user", "content": user_message}]
    
    # First call with functions parameter
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=messages,
        functions=functions
    )
    
    response_message = response["choices"][0]["message"]
    
    # Handle function call
    if response_message.get("function_call"):
        function_name = response_message["function_call"]["name"]
        function_args = json.loads(response_message["function_call"]["arguments"])
        
        # Execute function
        function_result = get_current_weather(function_args["location"])
        
        # Append messages
        messages.append(response_message)
        messages.append({
            "role": "function",
            "name": function_name,
            "content": json.dumps(function_result)
        })
        
        # Get final response
        final_response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=messages
        )
        
        return final_response["choices"][0]["message"]["content"]
    
    # If no function call needed, return direct response
    return response_message["content"]

# Test with multiple cities
print(chat_with_weather_bot("What's the weather in Mumbai?"))
print(chat_with_weather_bot("How hot is it in Bangalore right now?"))
print(chat_with_weather_bot("Compare temperatures between Delhi and Chennai"))
```

**Output**:
```
The current weather in Mumbai is 28°C with high humidity of 75%.
It's currently 24°C in Bangalore with pleasant conditions and partly cloudy skies.
Delhi is warmer at 32°C compared to Chennai at 30°C. Both cities are experiencing partly cloudy weather.
```

#### Step 6: Extracting Function Call Components

```python
# Access function call details
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": "Weather in Bangalore?"}],
    functions=functions
)

message = response["choices"][0]["message"]

# Extract function name
function_name = message["function_call"]["name"]
print(f"Function: {function_name}")  # get_current_weather

# Extract arguments
arguments = message["function_call"]["arguments"]  # JSON string
args_dict = json.loads(arguments)
print(f"Location: {args_dict['location']}")  # Bangalore
```

#### Step 7: Message Appending Pattern

The `messages` list grows with each turn:

```python
# Initial state
messages = [
    {"role": "user", "content": "What's the temperature in Delhi?"}
]

# After first API call (LLM decides to call function)
messages = [
    {"role": "user", "content": "What's the temperature in Delhi?"},
    {
        "role": "assistant",
        "function_call": {
            "name": "get_current_weather",
            "arguments": '{"location": "Delhi"}'
        }
    }
]

# After executing function
messages = [
    {"role": "user", "content": "What's the temperature in Delhi?"},
    {
        "role": "assistant",
        "function_call": {
            "name": "get_current_weather",
            "arguments": '{"location": "Delhi"}'
        }
    },
    {
        "role": "function",
        "name": "get_current_weather",
        "content": '{"current": {"temp_c": 32.0, "condition": {"text": "Partly cloudy"}}}'
    }
]

# After final API call, LLM generates natural language response
# messages list stays the same, but you get a new response message
```

### Third-Party Integration Examples

#### Slack Notification Function

```python
functions = [
    {
        "name": "send_slack_message",
        "description": "Send a message to a Slack channel",
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name (e.g., #general)"},
                "message": {"type": "string", "description": "Message to send"}
            },
            "required": ["channel", "message"]
        }
    }
]

def send_slack_message(channel, message):
    # Slack API integration
    import requests
    url = "https://slack.com/api/chat.postMessage"
    headers = {"Authorization": f"Bearer {SLACK_TOKEN}"}
    data = {"channel": channel, "text": message}
    return requests.post(url, headers=headers, json=data).json()
```

#### Database Query Function

```python
functions = [
    {
        "name": "get_order_status",
        "description": "Get the status of a customer order from database",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID number"}
            },
            "required": ["order_id"]
        }
    }
]

def get_order_status(order_id):
    import sqlite3
    conn = sqlite3.connect('orders.db')
    cursor = conn.cursor()
    cursor.execute("SELECT status, estimated_delivery FROM orders WHERE id = ?", (order_id,))
    result = cursor.fetchone()
    return {"status": result[0], "estimated_delivery": result[1]}
```

---

## 4. Trade-offs & Pitfalls

### When to Use Function Calling vs Embeddings

| Scenario | Best Approach | Reason |
|----------|---------------|--------|
| Real-time data (weather, stocks) | **Function Calling** | Data changes constantly, embeddings would be stale |
| Static knowledge base (company docs) | **Embeddings** | Content rarely changes, faster retrieval |
| User-specific data (account info) | **Function Calling** | Requires database queries with authentication |
| General Q&A from documentation | **Embeddings** | More cost-effective for repeated queries |
| External API integration | **Function Calling** | Only way to interact with third-party services |

**Key Decision Factor**: If data changes frequently or requires authentication, use function calling. If data is static and searchable, use embeddings.

### API Rate Limits

**Problem**: Most third-party APIs have rate limits (e.g., 1000 requests/day for free tier).

**Solutions**:
```python
import time
from functools import wraps

def rate_limit_handler(max_calls=100, period=60):
    """Decorator to limit function calls per period"""
    calls = []
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            now = time.time()
            # Remove calls older than period
            calls[:] = [c for c in calls if c > now - period]
            
            if len(calls) >= max_calls:
                raise Exception(f"Rate limit exceeded: {max_calls} calls per {period}s")
            
            calls.append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator

@rate_limit_handler(max_calls=10, period=60)
def get_current_weather(location):
    # Function implementation
    pass
```

**Best Practices**:
- Implement caching for repeated queries (same city weather within 10 minutes)
- Monitor API usage with logging
- Use exponential backoff for retries
- Consider upgrading to paid tiers for production apps

### Error Handling for Failed External Calls

**Critical pitfall**: If your API call fails, the LLM receives no data and may hallucinate a response.

**Robust error handling**:
```python
def get_current_weather(location):
    try:
        response = requests.get(url, headers=headers, params={"q": location}, timeout=5)
        response.raise_for_status()  # Raises HTTPError for bad responses
        return response.json()
    
    except requests.exceptions.Timeout:
        return {"error": "API request timed out after 5 seconds"}
    
    except requests.exceptions.HTTPError as e:
        return {"error": f"API returned error: {e.response.status_code}"}
    
    except requests.exceptions.RequestException as e:
        return {"error": f"Network error: {str(e)}"}
    
    except json.JSONDecodeError:
        return {"error": "Invalid JSON response from API"}

# In your message appending code:
weather_data = get_current_weather(location)

if "error" in weather_data:
    # Inform LLM about the error
    messages.append({
        "role": "function",
        "name": "get_current_weather",
        "content": json.dumps({
            "status": "error",
            "message": f"Unable to fetch weather data: {weather_data['error']}"
        })
    })
else:
    messages.append({
        "role": "function",
        "name": "get_current_weather",
        "content": json.dumps(weather_data)
    })
```

The LLM will then generate a graceful response like: *"I'm sorry, I couldn't retrieve the current weather for Delhi due to a network error. Please try again later."*

### Cost Implications

**Function calling adds token overhead**:

| Component | Approximate Tokens | Cost (GPT-3.5-turbo) |
|-----------|-------------------|----------------------|
| Function definition | 50-100 tokens | $0.0001 per call |
| Function call request | 20-30 tokens | $0.00003 per call |
| Function result (JSON) | 100-500 tokens | $0.0001-0.0005 |
| Second LLM call | Full context | $0.002 per call |

**Example cost calculation** for a weather query:
- User prompt: 20 tokens
- Function definitions: 80 tokens
- First completion: 30 tokens
- Function result: 200 tokens
- Second completion: 50 tokens
- **Total**: ~380 tokens ≈ $0.0008 per weather query

**Cost optimization strategies**:
1. **Minimize function definitions**: Only include functions relevant to the conversation
2. **Prune function results**: Return only necessary fields from API responses
3. **Cache function results**: Don't re-fetch identical data within a session
4. **Use parallel function calling** (GPT-4): Execute multiple functions in one call

```python
# Bad: Return entire API response (500 tokens)
return response.json()

# Good: Return only relevant fields (100 tokens)
data = response.json()
return {
    "temperature": data["current"]["temp_c"],
    "condition": data["current"]["condition"]["text"],
    "humidity": data["current"]["humidity"]
}
```

### Security Concerns with API Keys

**Critical risks**:
1. **Hardcoded keys in source code** → Exposed in version control
2. **Keys in LLM responses** → Logged or displayed to users
3. **Unrestricted function access** → Malicious prompts could abuse APIs

**Security best practices**:
```python
# Use environment variables
import os
from dotenv import load_dotenv

load_dotenv()

RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# Never pass keys to LLM
def get_current_weather(location):
    headers = {
        "X-RapidAPI-Key": RAPIDAPI_KEY,  # Not visible to LLM
        # ...
    }
    response = requests.get(url, headers=headers)
    
    # Sanitize response - remove sensitive data
    data = response.json()
    return {
        "temperature": data["current"]["temp_c"],
        # Don't include API metadata or keys
    }

# Validate function arguments
def validate_location(location):
    if len(location) > 100:
        raise ValueError("Location name too long")
    if not location.isalnum() and not " " in location:
        raise ValueError("Invalid location format")
    return location

# Whitelist allowed functions
ALLOWED_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "get_order_status": get_order_status
}

function_name = response_message["function_call"]["name"]
if function_name not in ALLOWED_FUNCTIONS:
    raise ValueError(f"Function {function_name} not allowed")
```

### Other Common Pitfalls

1. **Forgetting to append function results**: LLM has no context without the function's return data
   ```python
   # Wrong: Missing function result
   messages.append(response_message)
   # Right: Include function execution result
   messages.append({"role": "function", "name": function_name, "content": json.dumps(result)})
   ```

2. **Not handling "no function call" responses**: Sometimes LLM can answer directly
   ```python
   if response_message.get("function_call"):
       # Handle function call
   else:
       # LLM provided direct answer
       return response_message["content"]
   ```

3. **Incorrect JSON formatting in function results**: Must be valid JSON string
   ```python
   # Wrong: Python object
   messages.append({"role": "function", "content": weather_data})
   # Right: JSON string
   messages.append({"role": "function", "content": json.dumps(weather_data)})
   ```

4. **Overly vague function descriptions**: LLM won't know when to call the function
   ```python
   # Bad: "Gets weather"
   # Good: "Get the current weather in a given location. Use this when users ask about temperature, weather conditions, or climate."
   ```

---

## 5. Mental Models

### The Librarian Analogy

Think of an LLM as a **librarian with an excellent memory** of books they've read, but who doesn't have direct access to all books in the library.

- **Without function calling**: When you ask "What's the weather today?", the librarian says "Based on typical patterns I've read about, weather is usually..." (hallucination)
- **With function calling**: The librarian says "I need to check the current weather database. Let me send a request to the meteorology section." They fill out a request form (JSON function call), a library assistant (your function) fetches the actual weather data, and the librarian interprets it for you: "According to the latest data, it's 32°C."

**Key insight**: The librarian never leaves their desk—they just know how to request information from specialists.

### The Translator Bridge Analogy

Imagine an **LLM as a translator** who speaks English but needs information from a German-speaking database.

- **Your function** is the bilingual assistant who can communicate with the database
- **Function calling** is the protocol: LLM says "I need information from the German database about weather in Berlin" → You translate that request → Database responds in German → You translate back to English → LLM presents it to the user

**Key insight**: The LLM never directly speaks to the database—it only knows how to articulate what information it needs.

### The Restaurant Order System Analogy

**LLM** = Waiter who takes orders and serves food  
**Function Calling** = Kitchen order ticket system  
**Your Functions** = Kitchen staff who prepare food  
**External APIs** = Ingredient suppliers

1. Customer (user): "I want pasta with fresh tomatoes"
2. Waiter (LLM): Writes order ticket → `{"dish": "pasta", "ingredients": ["fresh_tomatoes"]}`
3. Kitchen staff (your function): Checks ingredient supplier (API) for tomato availability
4. Supplier responds: `{"tomatoes": "in_stock", "freshness": "picked_today"}`
5. Kitchen prepares dish
6. Waiter serves: "Here's your pasta with fresh tomatoes picked today!"

**Key insight**: The waiter never goes to the supplier directly—they communicate through a structured order system.

### The GPS Navigation Analogy

**LLM** = Navigation assistant who plans routes  
**Function Calling** = Real-time traffic data request  
**Your Functions** = GPS sensors and traffic APIs

- Without function calling: "Based on typical patterns, take Highway 1" (might be accurate, might not)
- With function calling: "Let me check current traffic... Highway 1 has a 30-minute delay, take Highway 2 instead"

**Key insight**: The assistant can plan routes using memorized maps, but needs real-time data to give accurate advice.

### The Detective Investigation Analogy

**LLM** = Detective with encyclopedic knowledge  
**Function Calling** = Calling forensics labs, databases, or experts  
**Your Functions** = Specialists who run tests or queries

When investigating: "I need fingerprint analysis on this evidence" → Forensics lab (function) runs analysis → Returns results → Detective interprets findings in the context of the case.

**Key insight**: The detective knows *what* to ask and *how to interpret* results, but doesn't personally run lab tests.

---

## 6. Key Takeaways

1. **Function calling bridges the static-dynamic gap**: LLMs gain real-time data access without retraining, enabling weather queries, database lookups, and API integrations.

2. **LLMs don't execute functions directly**: They generate JSON requests (`{"name": "get_weather", "arguments": {"location": "Delhi"}}`). Your application executes the function and returns results.

3. **The workflow is always multi-turn**: User prompt → LLM function call request → Execute function → Append result → LLM generates natural language response. Minimum two API calls required.

4. **Function schemas are critical**: Well-written descriptions (`"Get current weather..."`) and parameter definitions help the LLM decide when and how to call functions.

5. **Message appending is the core pattern**: Build a conversation history: `[user_message, assistant_function_call, function_result, ...]`. Each element provides context for the next LLM call.

6. **Function calling is NOT fine-tuning**: It's about data access, not knowledge injection. Use function calling for dynamic data; use fine-tuning for specialized knowledge or style.

7. **Error handling is non-negotiable**: Always wrap API calls in try-except blocks and return structured errors to the LLM. Otherwise, you risk hallucinated responses when APIs fail.

8. **Security requires vigilance**: Never hardcode API keys, sanitize function results before returning to LLM, validate arguments, and whitelist allowed functions.

9. **Cost scales with complexity**: Each function call adds ~300-500 tokens (function definition + result). Cache results, minimize JSON payloads, and only define relevant functions.

10. **Rate limits are a real constraint**: Implement caching, exponential backoff, and usage monitoring. Don't hit weather APIs 100 times for the same city in 10 minutes.

11. **RapidAPI simplifies third-party integration**: One key gives access to thousands of APIs (weather, finance, sports, etc.). Perfect for prototyping before building custom integrations.

12. **The JSON format is standardized**: `{"name": str, "description": str, "parameters": JSON_Schema, "required": [str]}`. Follow OpenAI's schema strictly—deviations cause errors.

13. **Extract function calls with specific paths**: `response["choices"][0]["message"]["function_call"]["name"]` and `["arguments"]`. Parse arguments with `json.loads()`.

14. **You can define multiple functions**: Pass a list of function definitions. The LLM chooses the most appropriate one based on the user's query. Example: `[get_weather, get_stock_price, send_email]`.

15. **Always test functions independently first**: Call `get_current_weather("Delhi")` directly before integrating with LLM. Verify JSON structure and error handling work correctly.

---

**Practical Checklist for Implementing Function Calling**:

- [ ] Sign up for third-party API (e.g., RapidAPI) and obtain credentials
- [ ] Write Python function that calls API and returns JSON
- [ ] Test function independently with sample inputs
- [ ] Define function schema with clear name, description, and parameters
- [ ] Initialize messages list with user prompt
- [ ] Call ChatCompletion with `functions=` parameter
- [ ] Check if `response["message"]` contains `function_call`
- [ ] Extract `name` and `arguments` from function_call
- [ ] Execute your Python function with extracted arguments
- [ ] Append assistant's function_call message to messages list
- [ ] Append function result with `role="function"` to messages list
- [ ] Call ChatCompletion again with updated messages
- [ ] Return final natural language response to user
- [ ] Implement error handling for API failures
- [ ] Store API keys in environment variables (not source code)
- [ ] Add rate limiting and caching for production use

**Next Steps**: In the following chapter, we'll build a complete Telegram bot that integrates OpenAI function calling with multiple APIs, demonstrating a production-ready application architecture.
