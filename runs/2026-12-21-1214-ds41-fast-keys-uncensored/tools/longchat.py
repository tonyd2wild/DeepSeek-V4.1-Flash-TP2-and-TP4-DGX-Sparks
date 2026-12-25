#!/usr/bin/env python3
# longchat.py BASE MODEL LEVELS WORDS : N separate long chats at once. Phase 1 = cold first read, phase 2 = a follow-up turn on each.
import json,random,sys,threading,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
B,M=sys.argv[1],sys.argv[2]; LV=[int(x) for x in sys.argv[3].split(",")]; NW=int(sys.argv[4])
W="amber basin cedar delta ember fjord garnet harbor iris juniper kestrel lumen meadow nimbus orchid pylon quartz raven sierra tundra umber vessel willow xenon yarrow zephyr".split()
def go(msgs,mt):
    b={"model":M,"messages":msgs,"max_tokens":mt,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    t0=time.time();f=None;u={};txt=""
    with urllib.request.urlopen(r,timeout=900) as s:
        for raw in s:
            l=raw.decode("utf-8","ignore").strip()
            if not l.startswith("data:") or l[5:].strip()=="[DONE]": continue
            e=json.loads(l[5:]); u=e.get("usage") or u
            for c in e.get("choices") or []:
                p=(c.get("delta")or{}).get("content") or ""
                if p and f is None: f=time.time()-t0
                txt+=p
    tt=time.time()-t0
    return dict(ttft=f or tt,total=tt,ct=u.get("completion_tokens",0),pt=u.get("prompt_tokens",0),txt=txt)
def par(fs):
    with ThreadPoolExecutor(len(fs)) as x:
        t=time.time(); r=list(x.map(lambda g:g(),fs)); return r,time.time()-t
for n in LV:
    ms=[]
    for i in range(n):
        rnd=random.Random(time.time_ns()+i)
        ms.append([{"role":"user","content":f"[chat {time.time_ns()} {i}] "+" ".join(f"{rnd.choice(W)}{rnd.randint(0,999)}" for _ in range(NW))+"\n\nReply with the single word OK."}])
    r,w=par([lambda m=m:go(m,4) for m in ms])
    print(f"N{n} first read: prompt {r[0]['pt']} tok, wait mean {sum(x['ttft'] for x in r)/n:.2f}s max {max(x['ttft'] for x in r):.2f}s, total read {sum(x['pt'] for x in r)/w:.0f} tok/s",flush=True)
    for m,x in zip(ms,r): m+= [{"role":"assistant","content":x["txt"] or "OK"},{"role":"user","content":"Thanks. Now write a Python function that merges overlapping intervals, with a docstring, two example calls and a short explanation of how it works."}]
    r,w=par([lambda m=m:go(m,250) for m in ms])
    ds=[(x['ct']-1)/(x['total']-x['ttft']) for x in r if x['ct']>1]
    print(f"N{n} follow-up : wait mean {sum(x['ttft'] for x in r)/n:.2f}s max {max(x['ttft'] for x in r):.2f}s, combined {sum(x['ct'] for x in r)/w:.0f} tok/s, per chat {sum(ds)/len(ds):.0f} tok/s",flush=True)
