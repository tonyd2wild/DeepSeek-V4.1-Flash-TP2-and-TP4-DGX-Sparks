#!/usr/bin/env python3
"""checks_tf1214p.py [--base http://127.0.0.1:8000/v1] [--model deepseek-v4.1-flash] [--skip-long] [--only NAMES]
The tf1214p lane's switch checks (stdlib only), greedy, thinking off. checks_tf1214n.py's five, then the new patches':
  1 count 1-100        the reply holds 1..100 in order; decode tok/s
  2 code               a Python function that parses (ast); decode tok/s
  3 tool call          tools offered: tool_calls with JSON-object arguments; then the results go back and the model
                       answers in text (round trip)
  4 names              /v1/models lists deepseek-v4.1-flash, glm-5.3-flash and DeepSeek-V4.1-Flash-1214; a chat on each
                       alias answers and its reply's "model" echoes that alias (an unlisted name would still be answered,
                       but under the served name, so the echo is what proves the alias is registered)
  5 long prefill       a ~93K-token haystack with one needle: TTFT, prefill tok/s, needle found
  6 json_schema        response_format json_schema (0036): streamed reply parses and fits the schema
  7 json_schema+tools  the same with tools offered (0042): the JSON stays content, no tool_calls
  8 tool_choice        "required" (0036, whole reply): a call to an offered tool with schema-valid arguments, even for
                       a greeting; then a named function (streamed, 0052): only that function is called
  9 FREEZE             (0023/0031/0032, TF_DS_PREFILL_YIELD=1) stream C decodes; a cold ~90K-token prompt A starts; 3 s
                       later a short chat B is sent. Reports B's TTFT, C's longest gap between tokens while A prefills,
                       A's TTFT and needle. Pass: B TTFT < 5 s, C's longest gap < 5 s (tf1214n: ~35-40 s freeze), needle.
--skip-long leaves 5 and 9 out (both put ~90K tokens through prefill; run them when the lane is otherwise idle).
--only 1,6,9 runs just those. Exit 0 when every check run passes. Prints one line a check."""
import argparse, ast, json, random, re, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
ap.add_argument("--model", default="deepseek-v4.1-flash")
ap.add_argument("--skip-long", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--long-words", type=int, default=70000)
ap.add_argument("--freeze-words", type=int, default=68000)
a = ap.parse_args()
KW = {"chat_template_kwargs": {"enable_thinking": False}}

def body_of(messages, max_tokens, model=None, tools=None, stream=True, **extra):
    b = {"model": model or a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, **KW, **extra}
    if stream: b.update(stream=True, stream_options={"include_usage": True})
    if tools: b["tools"] = tools
    return b

def req(b):
    return urllib.request.Request(a.base + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})

def stream(messages, max_tokens, model=None, tools=None, timeout=900, **extra):
    t0 = time.time(); ttft = None; text = []; usage = {}; calls = {}; finish = None; model_seen = None
    with urllib.request.urlopen(req(body_of(messages, max_tokens, model, tools, True, **extra)), timeout=timeout) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            ev = json.loads(line[5:])
            if ev.get("usage"): usage = ev["usage"]
            model_seen = ev.get("model") or model_seen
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
    return {"text": "".join(text), "calls": [calls[k] for k in sorted(calls)], "finish": finish, "usage": usage, "model": model_seen,
            "ttft": ttft, "total": total, "tok_s": round(ct / max(total - ttft, 1e-6), 1) if ct > 1 else None}

def whole(messages, max_tokens, tools=None, timeout=900, **extra):
    with urllib.request.urlopen(req(body_of(messages, max_tokens, None, tools, False, **extra)), timeout=timeout) as r:
        return json.loads(r.read())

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
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Current local time in an IANA timezone",
          "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}}]
REQ = {"get_weather": ("city",), "get_time": ("timezone",)}
def c3():
    msgs = [{"role": "user", "content": "What's the weather right now in Atlanta and in Miami? Use the tool."}]
    r = stream(msgs, 400, tools=TOOLS[:1])
    good = bool(r["calls"]) and all(c["name"] == "get_weather" and isinstance(json.loads(c["args"]), dict) for c in r["calls"])
    show("tool call", good, f"{len(r['calls'])} call(s) {[(c['name'], c['args']) for c in r['calls']]} finish={r['finish']}")
    if not good: return
    msgs.append({"role": "assistant", "content": r["text"] or None, "tool_calls": [{"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": c["args"]}} for i, c in enumerate(r["calls"])]})
    for i, c in enumerate(r["calls"]):
        city = json.loads(c["args"]).get("city", "?")
        msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}", "content": json.dumps({"city": city, "temp_f": 71 if "tlanta" in city else 82, "sky": "clear"})})
    r2 = stream(msgs, 300, tools=TOOLS[:1])
    show("tool round trip", bool(r2["text"]) and not r2["calls"] and ("71" in r2["text"] or "82" in r2["text"]), r2["text"][:160].replace("\n", " "))

NAMES = ["deepseek-v4.1-flash", "glm-5.3-flash", "DeepSeek-V4.1-Flash-1214"]
def c4():
    with urllib.request.urlopen(a.base + "/models", timeout=30) as r: ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
    show("/v1/models names", all(n in ids for n in NAMES), f"listed {ids}, want all of {NAMES}")
    for n in NAMES[1:]:
        r = stream([{"role": "user", "content": "Say OK."}], 8, model=n)
        show(f"alias {n}", bool(r["text"]) and r["model"] == n, f"reply model={r['model']!r}, text={r['text']!r}")

def haystack(seed, words_n):
    rnd = random.Random(seed); words = ("river stone lamp orbit cedar quiet paper signal amber field window copper harbor meadow ember "
             "lattice summit canyon thistle marble beacon willow cobalt prairie violet garnet tundra falcon").split()
    code = f"{rnd.randrange(10**7, 10**8)}"
    body = [" ".join(rnd.choice(words) for _ in range(20)) + "." for _ in range(words_n // 20)]
    body.insert(int(len(body) * 0.6), f"The secret vault code is {code}.")
    return [{"role": "user", "content": "Read this document.\n\n" + "\n".join(body) + "\n\nWhat is the secret vault code? Answer with the number only."}], code

def c5():
    msgs, code = haystack(93335, a.long_words)
    r = stream(msgs, 20, timeout=1800)
    pt = r["usage"].get("prompt_tokens", 0)
    show("long prefill", code in r["text"], f"{pt} prompt tokens, TTFT {r['ttft']:.1f} s, {pt / r['ttft']:.0f} tok/s prefill, reply {r['text']!r} (want {code})")

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"},
          "population_millions": {"type": "number"}, "landmarks": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4}},
          "required": ["city", "country", "population_millions", "landmarks"], "additionalProperties": False}
RF = {"type": "json_schema", "json_schema": {"name": "city_facts", "strict": True, "schema": SCHEMA}}
def fits(o):
    return (isinstance(o, dict) and set(o) == set(SCHEMA["required"]) and isinstance(o["city"], str) and isinstance(o["country"], str)
            and isinstance(o["population_millions"], (int, float)) and not isinstance(o["population_millions"], bool)
            and isinstance(o["landmarks"], list) and 2 <= len(o["landmarks"]) <= 4 and all(isinstance(x, str) for x in o["landmarks"]))

def c6():
    r = stream([{"role": "user", "content": "Give me facts about Atlanta, Georgia."}], 300, response_format=RF)
    try: o = json.loads(r["text"]); good = fits(o)
    except ValueError: o = None; good = False
    show("json_schema", good, f"{r['tok_s']} tok/s, finish={r['finish']}, {r['text'][:160]!r}")

def c7():
    j = whole([{"role": "user", "content": "Give me facts about Miami, Florida."}], 300, tools=TOOLS, response_format=RF)
    m = j["choices"][0]["message"]; txt = m.get("content") or ""
    try: good = fits(json.loads(txt)) and not m.get("tool_calls")
    except ValueError: good = False
    show("json_schema + tools offered", good, f"tool_calls={bool(m.get('tool_calls'))}, finish={j['choices'][0].get('finish_reason')}, {txt[:140]!r}")

def valid_call(name, args):
    try: o = json.loads(args) if isinstance(args, str) else args
    except ValueError: return False
    return name in REQ and isinstance(o, dict) and all(isinstance(o.get(k), str) and o.get(k) for k in REQ[name])

def c8():
    j = whole([{"role": "user", "content": "Hi there! How is your day going?"}], 200, tools=TOOLS, tool_choice="required")
    ch = j["choices"][0]; tc = ch["message"].get("tool_calls") or []
    good = bool(tc) and all(valid_call(c["function"]["name"], c["function"]["arguments"]) for c in tc)
    show("tool_choice required", good, f"finish={ch.get('finish_reason')}, calls={[(c['function']['name'], c['function']['arguments']) for c in tc]}, content={ch['message'].get('content')!r}"[:300])
    r = stream([{"role": "user", "content": "What's the weather in Atlanta?"}], 200, tools=TOOLS,
               tool_choice={"type": "function", "function": {"name": "get_time"}})
    good = bool(r["calls"]) and all(c["name"] == "get_time" and valid_call("get_time", c["args"]) for c in r["calls"])
    show("tool_choice named (streamed)", good, f"finish={r['finish']}, calls={[(c['name'], c['args']) for c in r['calls']]}, text={r['text'][:80]!r}")

def c9():
    stop = threading.Event(); c_times = []; c_info = {}
    def reader_c():
        b = body_of([{"role": "user", "content": "Count from 1 to 5000, separated by commas. Output only the numbers."}], 16000)
        try:
            with urllib.request.urlopen(req(b), timeout=1800) as r:
                for line in r:
                    if stop.is_set(): c_info["closed_by_us"] = True; break
                    line = line.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]": continue
                    for ch in json.loads(line[5:]).get("choices", []):
                        if ch.get("delta", {}).get("content"): c_times.append(time.time())
                        if ch.get("finish_reason"): c_info["finish"] = ch["finish_reason"]
        except Exception as e: c_info["error"] = f"{type(e).__name__}: {e}"
        c_info["ended"] = time.time()
    a_res = {}
    msgs_a, code = haystack(90210, a.freeze_words)   # another seed than check 5: a cold prompt, no kept state to resume
    def reader_a():
        try: a_res.update(stream(msgs_a, 20, timeout=1800))
        except Exception as e: a_res["error"] = f"{type(e).__name__}: {e}"
        a_res["done_at"] = time.time()
    tc = threading.Thread(target=reader_c, daemon=True); tc.start()
    t_wait = time.time()
    while len(c_times) < 20 and time.time() - t_wait < 60 and "ended" not in c_info: time.sleep(0.05)
    if len(c_times) < 20: show("FREEZE", False, f"stream C never got going: {len(c_times)} tokens, {c_info}"); stop.set(); return
    t_a = time.time(); ta = threading.Thread(target=reader_a, daemon=True); ta.start()
    time.sleep(3.0)
    t_b = time.time(); b = stream([{"role": "user", "content": "Reply with the single word: ready"}], 8, timeout=600)
    b_ttft = b["ttft"]; b_sent_after = t_b - t_a
    ta.join(1800)
    a_first = t_a + a_res["ttft"] if "ttft" in a_res else time.time()
    time.sleep(2.0); t_stop = time.time(); stop.set(); tc.join(30)
    # C's gaps from A's start until C is closed (A's first token + 2 s), so a stall that outlasts A's prefill counts whole
    win = [t for t in c_times if t_a <= t <= a_first]
    pts = [t_a] + [t for t in c_times if t_a <= t <= t_stop] + [min(t_stop, c_info.get("ended", t_stop))]
    gap = max(y - x for x, y in zip(pts, pts[1:]))
    c_alive = c_info.get("closed_by_us") or c_info.get("ended", 0) >= a_first
    pt = a_res.get("usage", {}).get("prompt_tokens", 0)
    needle = code in a_res.get("text", "")
    good = b_ttft < 5 and gap < 5 and needle and c_alive and "error" not in a_res and "error" not in c_info
    show("FREEZE", good, f"B sent {b_sent_after:.1f} s into A: B TTFT {b_ttft:.2f} s; C longest gap while A prefilled {gap:.2f} s "
         f"({len(win)} C chunks in {a_first - t_a:.1f} s, C still streaming at A's first token: {bool(c_alive)}); "
         f"A {pt} prompt tokens, TTFT {a_res.get('ttft', float('nan')):.1f} s, {pt / max(a_res.get('ttft', 1e9), 1e-9):.0f} tok/s, "
         f"needle {'found' if needle else 'MISSING'} ({a_res.get('text', a_res.get('error'))!r}, want {code}); C {c_info.get('error', 'ok')}")

ALL = [("1", "count 1-100", c1), ("2", "code", c2), ("3", "tool call", c3), ("4", "names", c4), ("5", "long prefill", c5),
       ("6", "json_schema", c6), ("7", "json_schema + tools offered", c7), ("8", "tool_choice", c8), ("9", "FREEZE", c9)]
only = set(x.strip() for x in a.only.split(",") if x.strip())
for k, n, f in ALL:
    if only and k not in only: continue
    if a.skip_long and k in ("5", "9") and not only: continue
    run(n, f)
print("ALL PASS" if ok_all else "SOME FAILED"); sys.exit(0 if ok_all else 1)
