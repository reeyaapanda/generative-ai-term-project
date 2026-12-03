# Project 3: Local Research Agent (Evaluator–Optimizer / Reflection pattern)

**What it does:** you ask a question. A small local LLM writes an answer, a second local LLM grades it, and if the grade is low the agent **searches the web**, rewrites the answer from the search results, and grades it again (up to 3 rounds). It then presents the **highest-scoring** answer with its sources.

## Agentic pattern
**Evaluator–Optimizer**, also called **Reflection**: one model *generates*, another *evaluates and gives feedback*, and the loop *optimizes* until the evaluator is satisfied. The judge is also the agent's **planner**: it decides *whether* a tool (web search) is needed and *what* to search for. Built with **[LangGraph](https://github.com/langchain-ai/langgraph)** as a state graph:

```
generate ─► evaluate ──score ≥ 8 or 3 rounds──► present best answer
               ▲   │ score < 8
               │   ▼
            refine ◄── web search (DuckDuckGo)
```

## Models (all open-source, run locally with [Ollama](https://ollama.com))
| Role | Model | Source |
|---|---|---|
| Writer (generate + refine) | **llama3.2:3b** (Meta) | `ollama pull llama3.2:3b` ([library](https://ollama.com/library/llama3.2)) |
| Judge / planner (score 1–10, decide on search, write query) | **qwen2.5:7b** (Alibaba Qwen) | `ollama pull qwen2.5:7b` ([library](https://ollama.com/library/qwen2.5)) |
| Tool | DuckDuckGo search via [`ddgs`](https://pypi.org/project/ddgs/) (falls back to its multi-engine mode if DuckDuckGo returns nothing) | – |

The models run 100% on the laptop. Only the search queries go to the internet.

## How to run
```bash
conda activate genai
pip install langgraph ollama ddgs
python agent.py "Who won the 2026 FIFA World Cup, and what was the score in the final?"
```
Ollama must be running (open the Ollama app).

**Example (real run, ~30 s on an M4 MacBook):** the first answer from memory says "I don't know, my knowledge stops in 2023" → judge 4/10 → search → rewritten answer "Spain won 1-0 vs Argentina, Ferran Torres in the 106th minute of extra time" → judge 10/10 → stop. A question like "boiling point of water" scores 8/10 right away and stops **without** searching.

## Known limitation
The judge is itself a small LLM, so its scores are not always reliable: in testing, a weaker judge (llama3.2:3b) gave 9/10 to an answer that contradicted itself, which is why the bigger model is the judge. The agent also only reads short search **snippets**, not full web pages, so answers that need details buried deep in an article can still be incomplete.
