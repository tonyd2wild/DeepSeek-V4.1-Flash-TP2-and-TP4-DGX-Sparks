#!/usr/bin/env python3
"""checks_tf1214n.py [--base http://127.0.0.1:8000/v1] [--model deepseek-v4.1-flash] [--skip-long]
The 1214 native TF lane's switch checks (stdlib only), one request at a time, greedy, thinking off:
  1 count 1-100        the reply holds 1..100 in order; decode tok/s
  2 code               a Python function that parses (ast); decode tok/s
  3 tool call          a tools request answers with tool_calls whose arguments are JSON objects; then the tool results
                       go back and the model answers in text (round trip)
  4 alias              the same chat on glm-5.3-flash answers
  5 93K prefill        a ~93K-token haystack with one needle: TTFT, prefill tok/s, needle found
                       (on this engine a long prompt pauses the other streams while it is read: run it when idle)
Exit 0 when every check passes. Prints one line a check."""
import argparse, ast, json, random, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
ap.add_argument("--model", default="deepseek-v4.1-flash")
ap.add_argument("--skip-long", action="store_true")
ap.add_argument("--long-words", type=int, default=70000)
a = ap.parse_args()
KW = {"chat_template_kwargs": {"enable_thinking": False}}

def stream(messages, max_tokens, model=None, tools=None, timeout=900):
    body = {"model": model or a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1,
            "stream": True, "stream_options": {"include_usage": True}, **KW}
    if tools: body["tools"] = tools
    req = urllib.request.Request(a.base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; text = []; usage = {}; calls = {}; finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            ev = json.loads(line[5:])
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {}); finish = ch.get("finish_reason") or finish
                if (d.get("content") or d.get("tool_calls")) and ttft is None: ttft = time.time() - t0
                if d.get("content"): text.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""; c["args"] += f.get("arguments") or ""
    total = time.time() - t0; ttft = ttft or total
    ct = usage.get("completion_tokens", 0)
    return {"text": "".join(text), "calls": [calls[k] for k in sorted(calls)], "finish": finish, "usage": usage,
            "ttft": ttft, "total": total, "tok_s": round(ct / max(total - ttft, 1e-6), 1) if ct > 1 else None}

ok_all = True
def show(name, ok, extra):
    global ok_all; ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {extra}", flush=True)

def run(name, fn):
    try: fn()
    except Exception as e: show(name, False, f"{type(e).__name__}: {e}")

def c1():
    r = stream([{"role": "user", "content": "Count from 1 to 100, separated by commas. Output only the numbers."}], 600)
    nums = [int(x) for x in re.findall(r"\d+", r["text"])]
    show("count 1-100", nums[:100] == list(range(1, 101)), f"{len(nums)} numbers, {r['tok_s']} tok/s, ttft {r['ttft']:.2f} s, {r['usage']}")

def c2():
    r = stream([{"role": "user", "content": "Write a Python function merge_intervals(intervals) that merges overlapping intervals, with a docstring and three asserts as tests. Reply with one ```python code block only."}], 900)
    m = re.search(r"```(?:python)?\n(.*?)```", r["text"], re.S); code = m.group(1) if m else r["text"]
    try: ast.parse(code); parsed = True
    except SyntaxError: parsed = False
    show("code", parsed and "def merge_intervals" in code, f"{r['tok_s']} tok/s, {r['usage'].get('completion_tokens')} tokens, parses={parsed}")

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
def c3():
    msgs = [{"role": "user", "content": "What's the weather right now in Atlanta and in Miami? Use the tool."}]
    r = stream(msgs, 400, tools=TOOLS)
    good = bool(r["calls"]) and all(c["name"] == "get_weather" and isinstance(json.loads(c["args"]), dict) for c in r["calls"])
    show("tool call", good, f"{len(r['calls'])} call(s) {[(c['name'], c['args']) for c in r['calls']]} finish={r['finish']}")
    if not good: return
    msgs.append({"role": "assistant", "content": r["text"] or None, "tool_calls": [{"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": c["args"]}} for i, c in enumerate(r["calls"])]})
    for i, c in enumerate(r["calls"]):
        city = json.loads(c["args"]).get("city", "?")
        msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}", "content": json.dumps({"city": city, "temp_f": 71 if "tlanta" in city else 82, "sky": "clear"})})
    r2 = stream(msgs, 300, tools=TOOLS)
    show("tool round trip", bool(r2["text"]) and not r2["calls"] and ("71" in r2["text"] or "82" in r2["text"]), r2["text"][:160].replace("\n", " "))

def c4():
    r = stream([{"role": "user", "content": "Say OK."}], 8, model="glm-5.3-flash")
    show("alias glm-5.3-flash", bool(r["text"]), repr(r["text"]))

def c5():
    rnd = random.Random(93335); words = ("river stone lamp orbit cedar quiet paper signal amber field window copper harbor meadow ember "
             "lattice summit canyon thistle marble beacon willow cobalt prairie violet garnet tundra falcon").split()
    code = f"{rnd.randrange(10**7, 10**8)}"
    body = [" ".join(rnd.choice(words) for _ in range(20)) + "." for _ in range(a.long_words // 20)]
    body.insert(int(len(body) * 0.6), f"The secret vault code is {code}.")
    msgs = [{"role": "user", "content": "Read this document.\n\n" + "\n".join(body) + "\n\nWhat is the secret vault code? Answer with the number only."}]
    r = stream(msgs, 20, timeout=1800)
    pt = r["usage"].get("prompt_tokens", 0)
    show("long prefill", code in r["text"], f"{pt} prompt tokens, TTFT {r['ttft']:.1f} s, {pt / r['ttft']:.0f} tok/s prefill, reply {r['text']!r} (want {code})")

for n, f in (("count 1-100", c1), ("code", c2), ("tool call", c3), ("alias glm-5.3-flash", c4)): run(n, f)
if not a.skip_long: run("long prefill", c5)
print("ALL PASS" if ok_all else "SOME FAILED"); sys.exit(0 if ok_all else 1)
