"""Query an LLM with the PROTEINS prompts and cache answers.
Works with any OpenAI-compatible chat endpoint:
  Ollama (local, free):   --base-url http://localhost:11434/v1 --model llama3:8b
  OpenAI:                 --base-url https://api.openai.com/v1 --model gpt-4o-mini   (set OPENAI_API_KEY)
  vLLM / LM Studio:       their /v1 URL
  Groq (free tier):       --base-url https://api.groq.com/openai/v1 --model llama-3.1-8b-instant --sleep 2.5   (key in OPENAI_API_KEY)
  Gemini (free tier):     --base-url https://generativelanguage.googleapis.com/v1beta/openai --model <gemini flash model> --sleep 5 --max-tokens 512
  OpenRouter (free):      --base-url https://openrouter.ai/api/v1 --model <model id ending in :free> --sleep 3.5
Decoding is greedy (temperature 0); answers are parsed for [A] or [B]. Re-running resumes from the cache."""
import argparse, json, os, re, time, urllib.request, urllib.error
ap = argparse.ArgumentParser()
ap.add_argument('--base-url', required=True); ap.add_argument('--model', required=True)
ap.add_argument('--shots', type=int, nargs='+', default=[0, 2, 4]); ap.add_argument('--prompts', default='prompts.jsonl')
ap.add_argument('--out', default=None); ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--api-key', default=os.environ.get('OPENAI_API_KEY', 'none'))
ap.add_argument('--sleep', type=float, default=0.0, help='seconds to wait between requests (free tiers: 2-5)')
ap.add_argument('--max-tokens', type=int, default=8, help='raise (e.g. 512) for models that think before answering')
a = ap.parse_args()
out = a.out or f"answers_{re.sub(r'[^A-Za-z0-9.-]+', '_', a.model)}.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out): done.add(json.loads(l)['id'])
SYSTEM = "You are a careful classifier. Reply with exactly one token: [A] or [B]."
def ask(prompt):
    body = json.dumps(dict(model=a.model, temperature=0, max_tokens=a.max_tokens,
                           messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}])).encode()
    req = urllib.request.Request(a.base_url.rstrip('/') + '/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {a.api_key}'})
    for t in range(8):
        try:
            with urllib.request.urlopen(req, timeout=300) as r: return json.load(r)['choices'][0]['message']['content'] or ''
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):  # wrong key, no access or wrong model name: retrying will not help
                raise SystemExit(f'HTTP {e.code}: {e.read().decode(errors="ignore")[:300]}')
            wait = float(e.headers.get('Retry-After') or 0) or min(5 * 2 ** t, 120)
            print(f'  HTTP {e.code}; waiting {wait:.0f}s', flush=True); time.sleep(wait)
        except Exception as e:
            print(f'  {type(e).__name__}; waiting {min(5 * 2 ** t, 120)}s', flush=True); time.sleep(min(5 * 2 ** t, 120))
    raise SystemExit('Stopped after repeated errors (daily limit?). Answers so far are saved; run the same command later to resume.')
rows = [json.loads(l) for l in open(a.prompts)]
rows = [r for r in rows if r['shots'] in a.shots and r['id'] not in done][:a.limit]
with open(out, 'a') as fh:
    for i, r in enumerate(rows, 1):
        txt = ask(r['prompt']); m = re.search(r'\[([AB])\]', txt) or re.search(r'\b([AB])\b', txt.strip()[-20:])
        fh.write(json.dumps(dict(id=r['id'], fold=r['fold'], graph=r['graph'], shots=r['shots'], label=r['label'],
                                 raw=txt, pred=f'[{m.group(1)}]' if m else None, model=a.model)) + '\n'); fh.flush()
        if i % 50 == 0: print(f'{i}/{len(rows)}', flush=True)
        if a.sleep: time.sleep(a.sleep)
print('done ->', out)
