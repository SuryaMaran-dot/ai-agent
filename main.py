import json
from langchain_ollama import OllamaLLM
from flask import Flask, render_template, request, jsonify

llm = OllamaLLM(model="llama3")
result = llm.invoke("Hello")
print("Agent reply:", result)

from langchain_community.llms import Ollama

llm = Ollama(model="llama3")
for chunk in llm.stream("Hello"):
    print(chunk, end="", flush=True)
print("\n--- Generation complete ---")

def greet_tool(name: str) -> str:
    return f"Hello {name}, I'm your AI assistant!"

TOOLS = {"greet": greet_tool}
TOOL_SYNONYMS = {"greeter": "greet", "greet": "greet", "greet_tool": "greet"}

def ask_for_instruction(prompt: str) -> str:
    system = (
        "Return valid JSON only. One object with keys: 'tool' and 'args' OR 'tool' and 'answer'. "
        "'tool' is the tool name or null. If no tool is needed, set 'tool': null and include 'answer'."
    )
    return llm.invoke(f"{system}\nUser prompt: {prompt}").strip()

def ask_direct_answer(prompt: str) -> str:
    return llm.invoke(f"Answer concisely: {prompt}").strip()

def decide_and_run(prompt: str) -> str:
    raw = ask_for_instruction(prompt)
    try:
        obj = json.loads(raw)
    except Exception:
        return ask_direct_answer(prompt)
    tool = obj.get("tool")
    if tool is None:
        answer = obj.get("answer")
        return answer or ask_direct_answer(prompt)
    tool_key = TOOL_SYNONYMS.get(tool.strip().lower()) or tool.strip().lower()
    func = TOOLS.get(tool_key)
    if not func:
        return f"Unknown tool '{tool}'. Available: {', '.join(sorted(TOOLS.keys()))}."
    return func(obj.get("args", "").strip())

if __name__ == "__main__":
    print("Chatbot started. Type 'exit' to quit.")
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye.")
                break
            print("\nAgent:", decide_and_run(user_input))
        except KeyboardInterrupt:
            print("\nInterrupted. Exiting.")
            break


def decide_and_run(prompt: str) -> str:
    raw = ask_for_instruction(prompt)
    try:
        obj = json.loads(raw)
    except Exception:
        return ask_direct_answer(prompt) or "Sorry, I couldn't process that."

    tool = obj.get("tool")
    if tool is None:
        answer = obj.get("answer")
        return answer or ask_direct_answer(prompt) or "No answer available."
    
    tool_key = TOOL_SYNONYMS.get(tool.strip().lower()) or tool.strip().lower()
    func = TOOLS.get(tool_key)
    if not func:
        return f"Unknown tool '{tool}'. Available: {', '.join(sorted(TOOLS.keys()))}."
    
    result = func(obj.get("args", "").strip())
    return result or "Tool returned no output."
