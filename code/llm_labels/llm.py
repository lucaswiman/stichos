"""OpenAI Responses API wrapper: gpt-6-luna, no prompt caching, spend tracking, retries."""
import json, os, threading, time
from pathlib import Path
from openai import OpenAI, RateLimitError, APIError, APIConnectionError, APITimeoutError

MODEL = 'gpt-6-luna'
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6
CAP_USD = 10.0
LEDGER = Path('/home/lucaswiman/personal/scrollprize/outputs/llm_labels/llm_usage.jsonl')
_lock = threading.Lock()


def _key():
    return Path(os.path.expanduser('~/.secrets/OPENAI_API_KEY')).read_text().strip()


_client = None


def client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=_key(), max_retries=0, timeout=180)
    return _client


def spent():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)['usd'] for l in LEDGER.read_text().splitlines() if l.strip())


def call(content, schema, name='decisions', tag='', max_output_tokens=4000, reasoning=None):
    """content: list of input parts for one user message. Returns (parsed_json, usage_dict)."""
    if spent() > CAP_USD * 0.9:
        raise RuntimeError(f'Spend cap approached: ${spent():.3f}')
    kw = dict(model=MODEL, input=[{'role': 'user', 'content': content}],
              text={'format': {'type': 'json_schema', 'name': name, 'strict': True, 'schema': schema}},
              prompt_cache_options={'mode': 'explicit'}, max_output_tokens=max_output_tokens, store=False)
    if reasoning:
        kw['reasoning'] = {'effort': reasoning}
    for attempt in range(8):
        try:
            r = client().responses.create(**kw)
            break
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            time.sleep(min(60, 2 ** attempt + 1))
        except APIError as e:
            if getattr(e, 'status_code', None) and e.status_code >= 500:
                time.sleep(min(60, 2 ** attempt + 1)); continue
            raise
    else:
        raise RuntimeError('too many retries')
    u = r.usage
    det = getattr(u, 'input_tokens_details', None)
    cached = getattr(det, 'cached_tokens', None) if det else None
    cwrite = getattr(det, 'cache_write_tokens', None) if det else None
    usage = dict(tag=tag, input=u.input_tokens, output=u.output_tokens, cached=cached, cache_write=cwrite,
                 reasoning=getattr(getattr(u, 'output_tokens_details', None), 'reasoning_tokens', None),
                 usd=u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT, t=time.time(), status=r.status)
    with _lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open('a') as f:
            f.write(json.dumps(usage) + '\n')
    if cached:
        raise RuntimeError(f'Cached tokens reported ({cached}); caching not disabled')
    return json.loads(r.output_text), usage
