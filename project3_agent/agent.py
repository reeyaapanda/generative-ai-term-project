"""Project 3: a local research agent using the Evaluator-Optimizer (Reflection) pattern.

    generate -> evaluate -> (good enough?) -> done
                   |  no
                   v
                search web -> refine -> evaluate -> ...   (max N rounds)
    finally: present the highest-scoring answer

Everything runs locally with open-source models served by Ollama:
  - WRITER (llama3.2:3b): writes and rewrites the answer
  - JUDGE  (qwen2.5:7b): grades each answer 1-10, decides if a web search is needed and what to search
The workflow is built with LangGraph (a framework for agent flowcharts).

Usage:
    python agent.py "Who won the 2026 FIFA World Cup?"
    python agent.py            # asks for a question
"""
import argparse
import json
from datetime import date
from typing import TypedDict

import ollama
from ddgs import DDGS
from langgraph.graph import END, StateGraph

WRITER = "llama3.2:3b"   # small, fast writer
JUDGE = "qwen2.5:7b"     # bigger, stricter judge
GOOD_ENOUGH = 8      # stop when the judge gives at least this score
MAX_ROUNDS = 3       # max number of search + refine rounds
TODAY = date.today().isoformat()


# ---------- the agent's memory (what flows between the steps) ----------
class State(TypedDict):
    question: str
    answer: str              # current answer
    sources: list            # web results used for the current answer
    score: int               # judge's score for the current answer
    feedback: str            # judge's explanation
    search_query: str        # what the judge wants us to search for
    needs_search: bool
    round: int
    history: list            # every (answer, score, sources) we produced


def chat(model, system, user, json_mode=False):
    resp = ollama.chat(model=model, format="json" if json_mode else "",
                       options={"temperature": 0.2},
                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.message.content.strip()


def log(title, text=""):
    print(f"\n\033[1;36m== {title} ==\033[0m")
    if text:
        print(text)


# ---------- step 1: first draft from the model's own knowledge ----------
def generate(state: State):
    log(f"GENERATE ({WRITER})", "Writing a first answer from memory, no internet...")
    answer = chat(WRITER, "You are a helpful assistant. Answer concisely (under 150 words). "
                          "If you are not sure or the question is about recent events, say so honestly.",
                  state["question"])
    print(answer)
    return {"answer": answer, "sources": [], "round": 0, "history": []}


# ---------- step 2: the judge grades the answer ----------
def evaluate(state: State):
    log(f"EVALUATE ({JUDGE})", "Grading the answer...")
    sources = "\n".join(f"[{i+1}] {s['title']}: {s['body']}" for i, s in enumerate(state["sources"])) or "(none)"
    raw = chat(JUDGE,
               f"You are a strict grader. Today's date is {TODAY}. Your knowledge may be outdated. "
               "Grade the ANSWER to the QUESTION from 1 (bad) to 10 (excellent) for correctness, completeness and "
               "whether it is supported by the SOURCES. An answer about recent events with no sources, or one that "
               "says it does not know, must score at most 4. An answer that contradicts itself or the SOURCES, "
               "or does not directly answer every part of the question, must score at most 5. "
               'Reply with JSON only: {"score": <1-10>, "feedback": "<one sentence>", '
               '"needs_search": <true/false>, "search_query": "<short web search query>"}',
               f"QUESTION: {state['question']}\n\nANSWER: {state['answer']}\n\nSOURCES:\n{sources}",
               json_mode=True)
    try:
        v = json.loads(raw)
        score = max(1, min(10, int(v.get("score", 1))))
        feedback = str(v.get("feedback", ""))
        needs_search = bool(v.get("needs_search", score < GOOD_ENOUGH))
        query = str(v.get("search_query") or state["question"])
    except (ValueError, TypeError):  # small models sometimes break the JSON format
        score, feedback, needs_search, query = 1, "Judge output was not valid JSON.", True, state["question"]
    print(f"score = {score}/10 | {feedback}")
    history = state["history"] + [{"answer": state["answer"], "score": score, "sources": state["sources"]}]
    return {"score": score, "feedback": feedback, "needs_search": needs_search,
            "search_query": query, "history": history}


# ---------- decision: stop or improve? ----------
def should_continue(state: State):
    if state["score"] >= GOOD_ENOUGH:
        log("DECISION", f"Score {state['score']} >= {GOOD_ENOUGH}: good enough, stopping.")
        return "present"
    if state["round"] >= MAX_ROUNDS:
        log("DECISION", f"Reached {MAX_ROUNDS} rounds, stopping.")
        return "present"
    log("DECISION", f"Score {state['score']} < {GOOD_ENOUGH}: searching the web to improve.")
    return "search"


# ---------- step 3: web search (tool use) ----------
def web_search(query, n=5):
    # DuckDuckGo first; fall back to ddgs' multi-engine mode (search engines sometimes return nothing)
    for backend in ("duckduckgo", "auto", "duckduckgo", "auto"):
        try:
            results = DDGS(timeout=15).text(query, max_results=n, backend=backend)
            if results:
                return [{"title": r["title"], "body": r["body"], "url": r["href"]} for r in results]
        except Exception:
            pass
    return []


def search(state: State):
    query = state["search_query"]
    log("SEARCH (DuckDuckGo)", f'query: "{query}"')
    results = web_search(query)
    for r in results:
        print(f"  - {r['title']} - {r['url']}")
    if not results:
        print("  (no results)")
    # keep sources from earlier rounds too (no duplicates), newest first, at most 8
    seen, merged = set(), []
    for r in results + state["sources"]:
        if r["url"] not in seen:
            seen.add(r["url"]); merged.append(r)
    return {"sources": merged[:8], "round": state["round"] + 1}


# ---------- step 4: rewrite the answer using the sources + the judge's feedback ----------
def refine(state: State):
    log(f"REFINE ({WRITER}) round {state['round']}", "Rewriting the answer with the web results...")
    sources = "\n".join(f"[{i+1}] {s['title']}: {s['body']}" for i, s in enumerate(state["sources"]))
    answer = chat(WRITER,
                  f"Today's date is {TODAY}. Your own memory is OUTDATED: when the sources below are relevant, "
                  "trust them over what you remember. Answer every part of the question directly, using only facts "
                  "from the sources, and cite them like [1], [2]. Be concise (under 150 words). "
                  "If the sources do not contain the answer, say exactly what is missing.",
                  f"QUESTION: {state['question']}\n\n"
                  f"GRADER FEEDBACK ON THE LAST ATTEMPT: {state['feedback']}\n\nSOURCES:\n{sources}")
    print(answer)
    return {"answer": answer}


# ---------- step 5: present the best answer we ever produced ----------
def present(state: State):
    best = max(state["history"], key=lambda h: h["score"])  # ties -> earliest
    log("FINAL ANSWER", f"(best of {len(state['history'])} candidates, scores: "
                        f"{[h['score'] for h in state['history']]}, picked {best['score']}/10)\n")
    print(best["answer"])
    if best["sources"]:
        print("\nSources:")
        for i, s in enumerate(best["sources"], 1):
            print(f"  [{i}] {s['url']}")
    return {}


def build_agent():
    g = StateGraph(State)
    g.add_node("generate", generate)
    g.add_node("evaluate", evaluate)
    g.add_node("search", search)
    g.add_node("refine", refine)
    g.add_node("present", present)
    g.set_entry_point("generate")
    g.add_edge("generate", "evaluate")
    g.add_conditional_edges("evaluate", should_continue, {"search": "search", "present": "present"})
    g.add_edge("search", "refine")
    g.add_edge("refine", "evaluate")
    g.add_edge("present", END)
    return g.compile()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="your question")
    args = ap.parse_args()
    question = args.question or input("Ask me anything: ")
    log("QUESTION", question)
    build_agent().invoke({"question": question}, {"recursion_limit": 50})
