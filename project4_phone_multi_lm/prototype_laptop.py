"""Prototype v2 of the phone app's team loop (same prompts as the web app)."""
import ollama, re, sys
SOLVER, CHECKER = "qwen2.5:0.5b", "qwen2.5:1.5b"
SOLVE_SYS = "You are a careful math tutor. Solve the problem in short numbered steps. Finish with a last line: ANSWER: <number>"
RETRY = ("Problem: {q}\n\nYou answered {a}. Another model solved it independently and got {b}. Its work:\n{work}\n\n"
         "Re-check both solutions carefully step by step and decide which is right. Finish with a last line: ANSWER: <number>")
JUDGE_SYS = ("You are the final judge. Two solutions to the same problem disagree. Check each step of both, "
             "explain in 1-2 sentences which one is right and why. Finish with a last line: ANSWER: <number>")
NUM = r"-?\d+(?:[.:]\d+)?"

def chat(m, sys_, user):
    return ollama.chat(model=m, options={"temperature": 0, "seed": 1, "num_predict": 500},
                       messages=[{"role": "system", "content": sys_}, {"role": "user", "content": user}]).message.content.strip()

def final(t):
    t = t.replace(",", "")
    m = re.findall(r"\\boxed\{[^0-9-]*(" + NUM + ")", t)
    if m: return m[-1]
    low = t.lower(); i = low.rfind("answer")
    if i >= 0:
        m = re.search(NUM, low[i:i + 120])
        if m: return m.group(0)
    m = re.findall(NUM, t)
    return m[-1] if m else "?"

def same(a, b):
    try: return abs(float(a) - float(b)) < 1e-6
    except ValueError: return False

def team(q, log=print):
    sol = chat(SOLVER, SOLVE_SYS, q); a = final(sol); log(f"[Solver {SOLVER}] {a}")
    chk = chat(CHECKER, SOLVE_SYS, q); b = final(chk); log(f"[Checker {CHECKER}, solved independently] {b}")
    if same(a, b): log("-> agree"); return a
    sol = chat(SOLVER, SOLVE_SYS, RETRY.format(q=q, a=a, b=b, work=chk)); a = final(sol); log(f"[Solver re-check] {a}")
    if same(a, b): log("-> agree"); return a
    j = chat(CHECKER, JUDGE_SYS, f"Problem: {q}\n\nSolution A:\n{sol}\n\nSolution B:\n{chk}"); c = final(j)
    log(f"[Judge {CHECKER}] {c}: {j.splitlines()[0][:150] if j else ''}")
    return c

QS = [("A pizza is cut into 8 slices. Sam eats 3 slices and Mia eats half of what is left. How many slices are left?", 2.5),
      ("If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need to make 100 widgets?", 5),
      ("I have 3 brothers. Each of my brothers has 2 sisters. I am a boy. How many sisters do I have?", 2),
      ("A shop sells pens at 3 for $2. Maria buys 12 pens and pays with a $20 bill. How much change does she get?", 12),
      ("Tom has 5 boxes with 8 apples each. He gives away 13 apples and then buys 2 more boxes of 8. How many apples does he have now?", 43)]
for q, g in QS:
    print("####", q[:70], "| gold", g)
    print("TEAM FINAL:", team(q, log=lambda s: print("   ", s)))
