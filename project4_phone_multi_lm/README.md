# Project 4: Small LMs cooperating on a smartphone (iPhone)

**What it does:** a web app that runs **two small language models directly on the iPhone's GPU** (WebGPU in Safari, via WebLLM). First a single tiny model gets a word problem wrong. Then the app makes the two models **talk to each other**, and together they reach the right answer.

## Models (pretrained, 4-bit, from Hugging Face via [WebLLM](https://github.com/mlc-ai/web-llm))
| Role | Model | Download | GPU memory |
|---|---|---|---|
| **Solver** | Qwen2.5-0.5B-Instruct (`Qwen2.5-0.5B-Instruct-q4f16_1-MLC`) | ~280 MB | ~0.9 GB |
| **Checker / judge** | Qwen2.5-1.5B-Instruct (`Qwen2.5-1.5B-Instruct-q4f16_1-MLC`) | ~0.9 GB | ~1.6 GB |

Weights come from the [mlc-ai Hugging Face org](https://huggingface.co/mlc-ai) (compiled versions of [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)). The phone downloads them once into Safari's storage; after that **all inference happens on the phone**, with no server. Only one model is kept in memory at a time (they're swapped) so it fits in an iPhone's memory.

## The question a single small model can't answer
> "A pizza is cut into 8 slices. Sam eats 3 slices and Mia eats half of what is left. How many slices are left?" (correct: **2.5**)

The solver alone answers **3** (it rounds halfway through and contradicts itself). The other built-in examples, Widgets (5 min) and Sisters (2), fail alone the same way.

## How the models communicate (solver + independent checker + judge)
```
1. Solver (0.5B) solves the problem              -> answer A
2. Checker (1.5B) solves it INDEPENDENTLY        -> answer B   (it does not see A, so it can't be "anchored")
3. A == B ?  -> done, both agree
4. else: the solver gets the checker's full worked solution and re-checks both -> new A
5. A == B ?  -> done ("after discussing, both agree")
6. else: the checker acts as judge, compares both solutions step by step, and picks the final answer
```

**Design notes (what failed first, tested on the laptop with `prototype_laptop.py` + Ollama):**
- *"Checker, is this correct?"* → the 1B checker said CORRECT to wrong answers, so we switched to independent solving + comparing numbers.
- Showing the checker the solver's work first → it copied the mistake (anchoring), so the checker now solves blind.
- Llama-3.2-1B as checker → fooled by the same trick questions, so we moved up to Qwen2.5-1.5B.

Laptop prototype result: team correct on 5/5 test questions; solver alone wrong on 3/5.

## How to run
**On the iPhone (iOS 26+, Safari):** open **https://reeyaapanda.github.io/lm-team/** (hosted with GitHub Pages from the public repo [reeyaapanda/lm-team](https://github.com/reeyaapanda/lm-team)) → *Load models* (first time ~1.2 GB, needs Wi-Fi) → tap a preset → *Ask solver alone*, then *Ask the team*. Optional: Share → *Add to Home Screen* to open it like an app.

**On a laptop (Chrome/Safari with WebGPU):**
```bash
cd project4_phone_multi_lm && python -m http.server 8765
# open http://localhost:8765
```

## Known limitation
The checker is the stronger model, so when the two disagree the team usually ends up with the checker's answer, and if **both** models fall for the same trick (e.g. "17 sheep, all but 9 run away"), they confidently agree on the wrong answer. The first load is also a ~1.2 GB download, and swapping models costs a few seconds per turn on the phone.
