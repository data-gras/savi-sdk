# savi-sdk reference

[Back to the README](https://github.com/data-gras/savi-sdk#readme)

## Install

```bash
# Core (no provider extras, bring your own client)
pip install savi-sdk

# With your provider
pip install "savi-sdk[openai]"      # OpenAI / Azure OpenAI
pip install "savi-sdk[anthropic]"   # Anthropic Claude
pip install "savi-sdk[google]"      # Google Vertex AI (vertexai library)
pip install "savi-sdk[genai]"       # Google Gemini (google-genai library)
pip install "savi-sdk[bedrock]"     # AWS Bedrock (boto3)
pip install "savi-sdk[cohere]"      # Cohere
pip install "savi-sdk[mistral]"     # Mistral AI

# PII masking (requires spaCy model, see below)
pip install "savi-sdk[pii]"

# OTLP trace export to your own Datadog/Honeycomb/Grafana/Jaeger, see below
pip install "savi-sdk[otel]"

# Everything
pip install "savi-sdk[all]"
```

---

## Quick start

Replace `OpenAI(...)` with `SaviOpenAI(...)`. No SAVI account needed to try
it: pass `local_mode=True` and everything the wrapper computes client-side
(tokens, latency, PII flags, LSH fingerprint) prints straight to your
terminal instead of being sent anywhere.

```python
from savi import SaviOpenAI

client = SaviOpenAI(api_key="sk-...", local_mode=True)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarise this contract."}],
)
# prints: [savi:local] {"event_id": "...", "provider": "openai", "model": "gpt-4o",
#          "tokens_in": 42, "tokens_out": 118, "latency_ms": 810, ...}
```

See [Local Mode](#local-mode) below for the full picture (what's included,
optional cost estimates). Every provider wrapper supports `local_mode=True`
the same way.

Once your company has a SAVI account ([ask us](https://www.datagras.com/savi/contact?utm_source=github&utm_medium=readme&utm_campaign=sdk-readme)),
swap in your real `savi_key`/`tenant_id` instead and telemetry goes to SAVI
itself rather than your terminal — same call, same code shape either way:

```python
from savi import SaviOpenAI

client = SaviOpenAI(
    api_key="sk-...",          # your OpenAI key
    savi_key="sk_savi_...",    # from your SAVI account
    tenant_id="ten_acme",
    team_id="engineering",
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarise this contract."}],
)
```

SAVI captures: tokens in/out, cost (USD + AUD), latency, model, carbon, LSH fingerprint.
Nothing changes in the API call; your app code is identical either way.

**Streaming (`stream=True`)** is reported for the OpenAI, Anthropic, Azure OpenAI, Mistral and Cohere wrappers (sync and async), Google Vertex (`generate_content(..., stream=True)`, sync) and Bedrock (`converse_stream`, sync): your code
gets a thin wrapper around the real stream (same chunks, same errors; use `.close()` or a `with` block to end
early), and SAVI receives one event when the stream ends, fails, or is closed early. That event has model, token
counts, finish reason and latency, and never the text of a streamed reply (content capture does not apply to
streams in this version). OpenAI only reports token usage in a stream if you pass
`stream_options={"include_usage": True}`; without it `tokens_in` is 0 and `tokens_out` is a count of chunks that
carried text, so cost is understated. A stream dropped without being finished or closed sends nothing. Bedrock's `converse_stream` returns the provider's dict with its `stream` entry wrapped. Only
the Python SDK does this: the other SDKs and the browser extension do not report streamed calls. The
opt-in response cache skips streamed calls.

LangChain, LlamaIndex, CrewAI, and gateway/router setups (LiteLLM, an
internal proxy) are not officially tested or supported. For LangChain
specifically, there's a real, documented reason it may work anyway:
`enable_auto_instrumentation()` patches the underlying `openai`/`anthropic`
packages directly, the same libraries `langchain_openai`'s `ChatOpenAI` calls
under its own layers - so the patch sits beneath the framework rather than
requiring framework-specific integration. That's a plausible mechanism, not
a guarantee (`tests/test_langchain_compat.py`, run with `langchain-openai`
installed, is a real automated check of it, not just a claim). CrewAI and
LiteLLM don't necessarily share that same call path, so the same reasoning
doesn't automatically extend to them. Check with your SAVI contact for the
current provider/framework support matrix before integrating into a
codebase that streams or uses an agent framework.

---

## Supported providers

| Provider | Class | Method |
|---|---|---|
| OpenAI | `SaviOpenAI` | `client.chat.completions.create()`, `client.embeddings.create()`, `client.responses.create()` |
| Anthropic | `SaviAnthropic` | `client.messages.create()`, `client.messages.stream()` |
| Azure OpenAI | `SaviAzureOpenAI` | `client.chat.completions.create()`, `client.responses.create()` |
| Google Vertex AI | `SaviVertexAI` | `model.generate_content()` |
| Google Gemini (google-genai) | `SaviGenAI` | `client.models.generate_content()`, `client.models.generate_content_stream()`, and both under `client.aio` |
| AWS Bedrock | `SaviBedrockRuntime` | `client.converse()` |
| Cohere | `SaviCohere` | `client.chat()` |
| Mistral | `SaviMistral` | `client.chat.complete()` |

On the OpenAI, Azure OpenAI and Anthropic wrappers, every other call (`client.beta`, `client.models`, `client.files`,
`client.responses.retrieve()`, `client.chat.completions.parse()`, `client.messages.count_tokens()`,
`client.messages.batches` and so on) goes straight to the provider's own client. Those calls work as before, but
SAVI does not count them. `client.with_options(...)` and
`client.copy(...)` return a SAVI client, so calls made through them are counted.

`client.responses.create()` is counted like a chat call, streamed or not, with the same personal-data check,
policy check and `send_masked` option. The response cache does not apply to it.

`client.messages.stream()` is counted once, when the stream ends, fails or is closed, however you read it
(`for event in stream`, `stream.text_stream`, `stream.get_final_message()`). The policy check runs when the
stream is opened, before any request is sent.

### Anthropic
```python
from savi import SaviAnthropic

client = SaviAnthropic(api_key="...", savi_key="sk_savi_...", tenant_id="ten_acme")
response = client.messages.create(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)
```

If your company sends Claude calls through its own AI gateway, give its address:
`SaviAnthropic(api_key="...", base_url="https://ai-gateway.example.com/anthropic", ...)`,
the same on `SaviAsyncAnthropic`. Left out, Anthropic's client reads
`ANTHROPIC_BASE_URL`. Calls are counted as usual. The gateway must accept
Anthropic's own request format and return Anthropic's usage numbers; one that
turns calls into another provider's format needs that provider's wrapper. Tested
against a local stand-in, not against a named gateway product.

### Google Gemini (google-genai)

For code written with Google's newer library (`from google import genai`):

```python
from savi import SaviGenAI

client = SaviGenAI(api_key="...", savi_key="sk_savi_...", tenant_id="ten_acme")
# or SaviGenAI(vertexai=True, project="my-project", location="us-central1", ...)
response = client.models.generate_content(model="gemini-2.5-flash", contents="Hello")
```

`SaviGenAI` takes the same arguments as `genai.Client`, or an existing one as `client=`. A stream is counted once,
when it ends, fails or is closed. Gemini bills thinking tokens as output but reports them apart, so SAVI adds them
to `tokens_out`. Every other call (`client.chats`, `client.files`, `client.models.embed_content` and so on) goes to
google-genai unchanged and is not counted; a chat's messages are therefore not counted. The response cache, the
policy check and `send_masked` are not offered on this wrapper. Code that uses the older `vertexai` library keeps
using `SaviVertexAI`.

### Azure OpenAI

With a key: `SaviAzureOpenAI(azure_endpoint="https://my-resource.openai.azure.com/", api_key="...", api_version="2024-10-21", ...)`.

Signed in with Microsoft Entra instead of a key:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from savi import SaviAzureOpenAI

token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
client = SaviAzureOpenAI(
    azure_endpoint="https://my-resource.openai.azure.com/",
    api_version="2024-10-21",
    azure_ad_token_provider=token_provider,
    savi_key="sk_savi_...", tenant_id="ten_acme",
)
```

`azure_ad_token_provider` is asked for a token on each call, so an expired one is replaced. `azure_ad_token`
takes one fixed token instead. `SaviAsyncAzureOpenAI` takes the same, and its provider may be async. Both go
straight to OpenAI's Azure client; SAVI never sees the token. `azure-identity` is Microsoft's library and is not
installed with savi-sdk.

### AWS Bedrock
```python
from savi import SaviBedrockRuntime

client = SaviBedrockRuntime(savi_key="sk_savi_...", tenant_id="ten_acme",
                             region_name="ap-southeast-2")
response = client.converse(
    model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
    messages=[{"role": "user", "content": [{"text": "Hello"}]}],
)
```

### Cohere
```python
from savi import SaviCohere

client = SaviCohere(api_key="...", savi_key="sk_savi_...", tenant_id="ten_acme")
response = client.chat(model="command-r-plus-08-2024",
                        messages=[{"role": "user", "content": "Hello"}])
```

### Mistral
```python
from savi import SaviMistral

client = SaviMistral(api_key="...", savi_key="sk_savi_...", tenant_id="ten_acme")
response = client.chat.complete(model="mistral-large-latest",
                                 messages=[{"role": "user", "content": "Hello"}])
```

---

## PII masking

All wrappers enable PII masking **by default**. This needs Presidio
(`pip install "savi-sdk[pii]"` plus the spaCy model below) — if it isn't
installed and you never touched `mask_pii` yourself, the SDK logs a warning
and continues unmasked rather than crashing, since the call itself shouldn't
fail over an optional dependency you didn't explicitly ask for. Pass
`mask_pii=True` explicitly if you want a missing dependency to be a hard
error instead (e.g. in an environment where masking is a compliance
requirement, not a nice-to-have). Content is scanned for personal data
before the LSH fingerprint is computed.
**The fingerprint and PII entity counts (not the raw prompt) are the only
things sent to SAVI.** To be precise about what this does and doesn't cover:
this masking protects what *SAVI's telemetry* receives, not what your LLM
provider receives. **Your actual prompt is still sent to Anthropic/OpenAI/etc.
completely unmodified**, exactly as it would be without this SDK — masking a
customer's own prompt before the model sees it would break the call. Nothing
here is a redaction/DLP layer for outbound provider traffic; it exists purely
to keep PII out of SAVI's own systems.

```bash
# First-time setup: download the spaCy model
python -m spacy download en_core_web_lg
```

```python
# Disable masking (e.g. for non-sensitive internal tools)
client = SaviOpenAI(..., mask_pii=False)

# Custom entity list: an exact replacement for the default list above
client = SaviOpenAI(..., pii_entities=["PERSON", "EMAIL_ADDRESS", "AU_TFN"])

# Exclude specific entities from the default list instead of replacing it
# outright, for a workload where a generic recognizer is a known
# false-positive source rather than a real signal (e.g. LOCATION/DATE_TIME
# routinely fire on ordinary query content in a text-to-SQL or analytics
# integration, not personal data). Stays in sync automatically if the
# default entity list ever changes, unlike pii_entities above.
client = SaviOpenAI(..., pii_exclude_entities=["LOCATION", "DATE_TIME"])
```

Country identifiers on by default: Australian `AU_ABN`, `AU_ACN`, `AU_TFN`,
`AU_MEDICARE` and Indian `IN_AADHAAR`, `IN_PAN`, `IN_UPI_ID`. savi-sdk detects
these itself, with check digits and rules that keep ordinary numbers from being
flagged: see [Australian and Indian ID numbers](personal-data-ids.md).

**Other countries.** The other defaults (`PERSON`, `EMAIL_ADDRESS`,
`PHONE_NUMBER`, `CREDIT_CARD`, `IBAN_CODE`, `IP_ADDRESS`, `LOCATION`,
`DATE_TIME`) are not tied to a country. The underlying library, [Microsoft
Presidio](https://microsoft.github.io/presidio/supported_entities/), has
recognizers for some other countries' IDs, but in Presidio 2.2.366 most are
switched off, so naming one in `pii_entities` is not enough. The US entities
(`US_SSN`, `US_PASSPORT`, `US_DRIVER_LICENSE` and others) and `UK_NHS` do load.
If you name an entity that no loaded recognizer produces, savi-sdk logs a
warning that names it.

```python
# e.g. adding US-specific identifiers to the default list
client = SaviOpenAI(..., pii_entities=[
    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
    "IBAN_CODE", "IP_ADDRESS", "LOCATION", "DATE_TIME",
    "US_SSN", "US_PASSPORT", "US_DRIVER_LICENSE",
])
```

---

## Response caching

**This is entirely local. No SAVI account, backend, or network access is
required** — it works identically in [Local Mode](#local-mode) or with a real
`savi_key`. Opt in with `enable_cache=True`; if the same call (same messages,
model, and other options) comes in again within `cache_ttl_seconds`, the
provider is never called again and the prior response is returned instantly.

```python
# An answer that does not depend on who asks: share it across the client.
client = SaviOpenAI(api_key="sk-...", local_mode=True, enable_cache=True, cache_scope="tenant")

r1 = client.chat.completions.create(
    model="gpt-4o", messages=[{"role": "user", "content": "What are your business hours?"}],
)
# cache miss: real call to OpenAI, billed as normal

r2 = client.chat.completions.create(
    model="gpt-4o", messages=[{"role": "user", "content": "What are your business hours?"}],
)
# cache hit: exactly the same request within the 300s default TTL -> OpenAI is
# never called; r2 is r1, returned instantly at no additional cost
```

The key is an exact SHA-256 of the whole request: model, every message
(including the system prompt and any retrieved text), tools and settings. One
changed character is a different key. A value the SDK cannot encode exactly
(anything other than JSON values, bytes, pydantic models and dataclasses)
makes that call skip the cache.

`cache_scope` decides who can receive a cached answer:

- `"user"` (the default): only the same user, taken from the active
  `savi.start_run(..., user_id=...)` context. A call with no user in context is
  not cached, and the SDK logs one warning saying so.
- `"tenant"`: anyone using this client. Use it only for answers that do not
  depend on who asks or what they may see.

The expiry limits how stale an answer can be; it does not make reusing an
answer correct. If what a user may see changes (a role is removed), a cached
answer can still be returned until it expires.

Useful for FAQ-style workloads or an agent loop that keeps re-asking the same
question. Two things worth knowing before you rely on it:

- **Per-process, in-memory only.** The cache lives inside one running Python
  process (`savi/cache.py`'s `ResponseCache`, a plain dict with TTL + LRU
  eviction). It doesn't survive a restart, and if your app runs as multiple
  replicas/pods, each one has its own separate cache — there's no shared or
  distributed cache across instances.
- **Never caches anything flagged as PII**, on both the read and the write
  side, when `mask_pii=True`.
- **Cached answers are held in your app's memory** and can contain sensitive
  text. Give the process the same access and retention care as your own data.

The cache does not use the LSH fingerprint (previous section). That fingerprint
groups similar prompts, so near-duplicates share it; it is sent to SAVI on
every call for prompt-dedup analytics and loop detection. Until the SDK change
of 13 November 2026 it was also the cache key, which let two prompts differing
only in an account number share a cached answer.

Config: `cache_scope` (default `"user"`), `cache_ttl_seconds` (default `300`), `cache_max_size` (default `1000`,
oldest entries evicted first once full). Not available on the
[auto-instrumentation](#auto-instrumentation-for-multi-agent-hand-offs) path;
use `SaviOpenAI`/`SaviAnthropic`/etc. directly to use it. Also skipped for any
call with `stream=True` (see the streaming note in Quick Start above).

---

## Auto-instrumentation for multi-agent hand-offs

`SaviOpenAI`/`SaviAnthropic` only mask and report calls made through their
own client instance. If your agent hands work off to another agent that
constructs its own plain `openai.OpenAI()` or `anthropic.Anthropic()`
(its own framework's default, a sub-agent library, or just a client you
forgot to wrap), that call is invisible to SAVI by default: no PII
masking, no telemetry.

`enable_auto_instrumentation()` closes that gap by patching the
`openai`/`anthropic` client classes for the whole process, so **any**
client constructed afterward is covered, not just ones you build with
`SaviOpenAI`. Call it once, before any client (yours or a framework's)
gets constructed:

```python
from savi import enable_auto_instrumentation

enable_auto_instrumentation(
    savi_key="sk_...",
    tenant_id="your-tenant-id",
    team_id="engineering",   # optional, default "default"
    mask_pii=True,           # optional; default is "on if Presidio's installed" (see PII masking above) - explicit True here makes a missing Presidio a hard error instead
)

# Any client from here on is covered, even ones SAVI's own code never sees:
import openai
client = openai.OpenAI()  # not SaviOpenAI, still masked + reported
response = client.chat.completions.create(model="gpt-4o", messages=[...])
```

Safe to use alongside `SaviOpenAI`/`SaviAnthropic` in the same process;
a wrapped client's own masking/reporting isn't duplicated by the
process-wide patch.

Scope: chat/message completion calls, sync and async, for OpenAI and
Anthropic, OpenAI's `responses.create()` and Claude's `messages.stream()`. No embeddings and no response caching on this path (both still
require `SaviOpenAI`/`SaviAnthropic` directly). Only the providers whose
package is actually installed are patched.

Same `savi_key`/`tenant_id`-or-`local_mode` choice as every direct wrapper
above ([Local Mode](#local-mode) applies here too):

```python
enable_auto_instrumentation(local_mode=True)
# same zero-account, zero-network-call behavior as SaviOpenAI(..., local_mode=True),
# applied process-wide instead of to one client
```

---

## Sending prompt and response text (opt-in, off by default)

By default the SDK sends only metadata: tokens, cost, latency, a fingerprint, and PII counts. It never sends what was said. If your workspace has turned on content capture in SAVI (with its consent and settings), you can also have the SDK send the latest user message, the response, the tool calls and results, the system prompt, the earlier messages and any retrieved documents, so they can be reviewed and replayed under SAVI's access controls.

```python
import savi
from savi import SaviOpenAI

client = SaviOpenAI(api_key="...", savi_key="sk_...", tenant_id="ten_acme",
                    capture_content=True)

with savi.conversation("support-4711"):          # groups the calls and numbers them 0, 1, 2
    client.chat.completions.create(model="gpt-4o", messages=[...])
    client.chat.completions.create(model="gpt-4o", messages=[...])
```

- **Off unless you ask.** `capture_content=True` sends every part. To send only some, pass `ContentCapture(prompt=True, response=True, tools=False, system=False, history=False, retrieval=False)`.
- **Six parts, each its own switch on the server.** `prompt_text` is the latest user message, `system_prompt` the system prompt, `history_text` the earlier messages, `response_text` the reply, `tool_arguments` and `tool_results` the tool calls, and `retrieved_context` the documents you declare (below). A part is stored only when the workspace has switched that part on for the agent and environment. SDK versions before this split sent the whole conversation in `prompt_text`.
- **Retrieved documents are declared, not detected.** SAVI cannot see inside your search or vector store, so wrap the call:

  ```python
  with savi.retrieval([{"source": c.source, "text": c.text} for c in chunks]):
      client.chat.completions.create(model="gpt-4o", messages=[...])
  ```

  Each item can be a string or a dict. Outside the block nothing is sent. Documents can hold whole customer files, so the workspace switch is off until someone turns it on.
- **SAVI still decides what is kept.** The server stores the text only if your workspace has opted in for that agent and environment, and it masks the text again on arrival with its own redactor. If the workspace has not opted in, the text is discarded on arrival and never stored.
- **Masked here first when it can be.** With `mask_pii` on and the `pii` extra installed, the text is masked before it leaves your process.
- **Never in logs.** Local mode and the OTLP export never carry content.
- **Bounded.** Each field is cut to the server's 10,000-character limit (the newest part is kept), so long text can never make SAVI reject the event.
- **Not for streamed calls.** Streamed responses are not recorded at all, content or metadata, in this version.
- **Works with** OpenAI, Azure OpenAI, Anthropic, Mistral, Cohere, Bedrock (`converse`), Vertex (text prompts only) and `enable_auto_instrumentation(capture_content=True)`.

## Local Mode

No SAVI account, no `SAVI_KEY`, no network call. Everything the wrapper
already computes client-side (tokens, latency, PII flags, LSH fingerprint)
is logged to your own terminal instead of sent anywhere.

```python
from savi import SaviOpenAI

client = SaviOpenAI(api_key="sk-...", local_mode=True)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarise this contract."}],
)
# prints: [savi:local] {"event_id": "...", "provider": "openai", "model": "gpt-4o",
#          "tokens_in": 42, "tokens_out": 118, "latency_ms": 810, ...}
```

**What's included:** tokens in/out, latency, PII flags, LSH fingerprint:
everything the real product captures client-side today.

**What's not included by default:** a dollar `cost_usd` figure. The real
product computes cost server-side against a pricing table SAVI actively
keeps in sync and alerts on staleness for; shipping an equivalent bundled
table here would mean it goes stale silently, with nothing to catch it. If
you want a local `$` estimate anyway, supply your own rates:

```python
client = SaviOpenAI(
    api_key="sk-...", local_mode=True,
    local_pricing={"gpt-4o": (2.50, 10.00)},  # (USD per 1M input, per 1M output tokens)
)
# now includes "cost_usd" in the logged event, computed from the rate you gave it
```

To price the provider's prompt cache too, use named prices: `{"input": 3, "output": 15, "cached_input": 0.3,
"cache_write": 3.75, "cache_write_1h": 6}`. Only `input` and `output` are required. Cache tokens with no price of their
own are charged at `input`, and the event carries `cost_cache_unpriced: true`.

Every provider wrapper supports `local_mode=True` the same way. Local mode
and a real `savi_key`/`tenant_id` are mutually exclusive per client instance:
pass one or the other, never both, and never neither (the constructor
raises a clear error if you pass neither).

---

## Agent tracing with SpanContext

Wrap multi-step agent workflows to capture call chains and correlate calls
into one logical run:

```python
from savi import SaviOpenAI, SpanContext

client = SaviOpenAI(...)

with SpanContext(workflow_id="kyc-review", agent_id="doc-extractor") as span:
    response = client.chat.completions.create(...)
    # event is linked to this span - this part works the same in local_mode
```

`SpanContext` itself is pure client-side correlation (no network call), so it
works identically with or without a real account. One thing worth being
precise about: **loop-detection *enforcement* (the "fires if agent_id exceeds
the velocity threshold" behavior) is a SAVI backend feature — the circuit
breaker — and requires a real account.** `SpanContext` only tags events with
the `agent_id`/`parent_span_id` the backend needs to evaluate that; it
doesn't detect loops itself, and nothing fires in `local_mode=True` since
there's no backend watching. If you want loop detection with zero account
(fully local, in-process), that's exactly what
[`savi-loop-guard`](https://pypi.org/project/savi-loop-guard/) is for — a
separate, standalone package (`pip install savi-loop-guard`), unrelated to
this SDK's account/local-mode split.

`SpanContext` also accepts `user_id`, the end user on whose behalf the call was
made. This is unrelated to `team_id`/`tenant_id` on the client (which are fixed
for the lifetime of the client instance) and is meant for services that make
calls on behalf of many different people, e.g. a backend handling requests for
your whole user base through one shared client:

```python
with SpanContext(workflow_id="support-chat", user_id=current_request.user.email):
    response = client.chat.completions.create(...)
    # per-user attribution now available on this event, e.g. for governance
    # policies scoped to a specific person rather than just team/tenant
```

### Correlating a hand-off across processes

`SpanContext` is per-process. If Agent A hands work to Agent B over HTTP, or by
spawning it as a subprocess, Agent B's calls are invisible to Agent A's run by
default. `to_headers()`/`from_headers()` (HTTP) and `to_env()`/`from_env()`
(subprocess) carry the run across that hop, so both sides' calls attribute to one
logical agent run instead of two disconnected ones.

```python
# Agent A (the caller)
with SpanContext(workflow_id="kyc-review", agent_id="intake") as span:
    response = requests.post(
        "http://agent-b.internal/handle",
        json={...},
        headers=span.to_headers(),   # attach alongside your own headers
    )
```

```python
# Agent B (the process that receives the hand-off)
resumed = SpanContext.from_headers(request.headers) or SpanContext(workflow_id="unknown")
with resumed:
    response = client.chat.completions.create(...)
    # this call's agent_run_id matches Agent A's: one run, not two
```

For a subprocess instead of an HTTP call, use `to_env()`/`from_env()` the same way:

```python
# Parent process
with SpanContext(workflow_id="batch-job", agent_id="worker") as span:
    subprocess.run(["python", "worker.py"], env={**os.environ, **span.to_env()})
```

```python
# worker.py (the child process)
with SpanContext.from_env() or SpanContext(workflow_id="unknown"):
    ...
```

`from_headers()`/`from_env()` return `None` if there's nothing to resume (no
header/env var, or it's malformed); they never raise. If your hand-off goes
through MCP (`mcp.ClientSession.call_tool`) instead, call
`savi.enable_mcp_instrumentation()` once at startup and this correlation
happens automatically, stamped onto the tool call's own `_meta` field. You
only need `to_headers()`/`to_env()` yourself for a hand-off SAVI can't see
into on its own (a plain HTTP call or subprocess spawn between two of your
own services).

---

## Reporting real outcomes (cost-per-outcome attribution)

**Requires a real SAVI account** (a `SAVI_KEY`, not `local_mode=True`) — this
posts to SAVI's backend, which is what computes acceptance-rate and
cost-per-outcome numbers from it. There's no local-mode equivalent, since
there's nothing running locally to compute those numbers against.

SAVI's acceptance-rate and cost-per-outcome numbers are only as good as what feeds
them. `POST /v1/outcomes` is built to be called by **whatever system already knows
whether an agent's work was actually accepted** (a ticket-reopen, a case override, a
document resubmission), not a rating widget shown to anyone. There's no SDK helper
for this yet; it's a plain HTTP call, usually made from the *other* system (your
support desk, your case-management tool), not from wherever the agent itself ran.

```bash
curl -X POST https://api.datagras.com/v1/outcomes \
  -H "Authorization: Bearer $SAVI_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "agent_run_id": "run_8f2c1a",
    "outcome_status": "accepted_first_pass",
    "outcome_source": "downstream_system",
    "outcome_timestamp": "2026-09-07T03:14:00Z",
    "workflow_id": "kyc-review"
  }'
```

`agent_run_id` is whatever value the SDK attached to the original call (from
`SpanContext`, or the `agent_run_id` field on a Direct-ingest event): the thing you're
reporting an outcome *for*. `outcome_status` is one of:
`accepted_first_pass`, `accepted_after_correction`, `correctly_escalated`, `rejected`,
`abandoned`, `ineligible`, `reopened`, `incident`. `outcome_source` is
`"human"`, `"automated_test"`, or `"downstream_system"`; use `"downstream_system"`
for all three examples below, since none of them ask a person to rate anything.

A status change always resets the acceptance window (a run reported `accepted_first_pass`
today and `reopened` next week correctly loses its earlier "accepted" credit), so call
this again with the new status rather than trying to patch or delete the old report.

**Three real integration patterns**, each firing from an event that was already going
to happen in your own system:

**1. A support ticket gets reopened (Zendesk, or any helpdesk with reopen webhooks)**

```python
# In your own Zendesk webhook handler, not the SAVI SDK
import requests, os

def on_zendesk_ticket_reopened(ticket):
    requests.post(
        "https://api.datagras.com/v1/outcomes",
        headers={"Authorization": f"Bearer {os.environ['SAVI_KEY']}"},
        json={
            "agent_run_id": ticket.custom_fields["savi_agent_run_id"],
            "outcome_status": "reopened",
            "outcome_source": "downstream_system",
            "outcome_timestamp": ticket.reopened_at.isoformat(),
            "workflow_id": "support-chat",
        },
    )
```

The one piece of setup this needs on your side: store the originating `agent_run_id`
somewhere on the ticket when it's first created (a custom field, as above), so the
reopen handler has something to report an outcome against.

**2. A case-management system flags a case for review (ServiceNow, or similar)**

```python
def on_servicenow_case_needs_review(case):
    requests.post(
        "https://api.datagras.com/v1/outcomes",
        headers={"Authorization": f"Bearer {os.environ['SAVI_KEY']}"},
        json={
            "agent_run_id": case.savi_agent_run_id,
            "outcome_status": "correctly_escalated" if case.escalation_was_warranted
                               else "rejected",
            "outcome_source": "downstream_system",
            "outcome_timestamp": case.flagged_at.isoformat(),
        },
    )
```

**3. A KYC decision gets overridden in your case-management system**

```python
def on_kyc_decision_overridden(decision):
    requests.post(
        "https://api.datagras.com/v1/outcomes",
        headers={"Authorization": f"Bearer {os.environ['SAVI_KEY']}"},
        json={
            "agent_run_id": decision.savi_agent_run_id,
            "outcome_status": "accepted_after_correction",
            "outcome_source": "downstream_system",
            "outcome_timestamp": decision.overridden_at.isoformat(),
            "workflow_id": "kyc-review",
            "rework_minutes": decision.reviewer_minutes_spent,
        },
    )
```

`rework_minutes` and `value_score` (0-5) are both optional; include `rework_minutes`
wherever your system already tracks how long a human spent fixing the agent's output;
it's what turns "accepted after correction" from a label into a real cost-of-rework
number on the Finance dashboard.

If you don't currently have any system reporting outcomes and aren't sure where to
start, the honest default is: whichever human review step already exists downstream of
the agent (a QA queue, an approval step, a support escalation) is almost always the
right place to add one `POST /v1/outcomes` call. You're not building new review
infrastructure, just reporting a decision that review step was already making.

---

## Outcome Explainer (opt-in judge: explains *why* an outcome happened)

Reported outcomes (above) say *what* happened: accepted, rejected, reopened.
`OutcomeExplainer` optionally adds *why*, by running a judge model of your choice
over the actual prompt/response text for that run. **This reads content, so it's
off by default in two places**: nothing runs unless you call it, and even if you
do, SAVI's backend silently drops the result unless the `outcome_explainer`
feature flag is turned on for your tenant in Settings.

**This text is never sent to SAVI. Only the resulting explanation and a 0-5
score are, and that's all SAVI stores or displays.** What happens to the text
itself depends on which backend you choose:

- **`backend="local"`**: the text never leaves your machine at all. Points at
  any Ollama-compatible server you run (default `http://localhost:11434`); no
  extra install needed, `OutcomeExplainer` talks to it over plain HTTP.
- **`backend="byo_cloud"`**: the text goes only to the provider you name
  (`provider="openai"`/`"anthropic"`, using *your own* API key), the same
  provider already serving your app, never SAVI. Check that provider's own
  current data-retention terms if that distinction matters for your compliance
  posture; SAVI doesn't control or guarantee it. Uses this package's existing
  `savi-sdk[openai]`/`savi-sdk[anthropic]` extras, nothing new to install.

```python
from savi import OutcomeExplainer

judge = OutcomeExplainer()

explanation, score = judge.explain(
    prompt="Summarise this contract.",
    response="The contract renews automatically every 90 days.",
    outcome_status="rejected",
    backend="local",
    model="qwen2.5-coder:14b",   # any model you've pulled, SAVI ships no default
)
# explanation, score = "The renewal term is wrong: the contract says 12 months, not 90 days.", 1

requests.post(
    "https://api.datagras.com/v1/outcomes",
    headers={"Authorization": f"Bearer {os.environ['SAVI_KEY']}"},
    json={
        "agent_run_id": "run_8f2c1a",
        "outcome_status": "rejected",
        "outcome_source": "downstream_system",
        "outcome_timestamp": datetime.now(timezone.utc).isoformat(),
        "judge_score": score,
        "judge_explanation": explanation,
    },
)
```

**Choosing a judge model.** SAVI doesn't maintain or recommend a specific model;
this is guidance, not a shipped default. Frontier models generally track human
judgment better than small local ones, but nothing here is SAVI-verified. Using
the *same* model family to judge that judges itself tends to inflate its own
scores, so a reasonable default is picking a different family for judging than
for the agent's own calls. Smaller local models trade some of that accuracy for
the `local` backend's stronger privacy guarantee. That tradeoff is yours to make,
per call, via `model=`.

**Before trusting these scores in a decision.** A `judge_score` is only as good
as the model and prompt behind it. Before wiring scores into an automated
decision (e.g. "auto-flag anything under 3 for review"), hand-grade a small
sample of your own runs, compare against the judge's scores, and only automate
once that comparison looks reasonable. This calibration step is your
responsibility, same as it would be for any eval tool. `explanation` carries the
actual reasoning; `score` (0 = completely wrong/unhelpful, 5 = completely
correct/helpful) is a coarse summary of it, not a substitute for reading it.

`explain()` never raises. On any internal failure (backend unreachable, bad
response, anything) it returns `(None, None)`, matching PII masking's fail-safe
behavior. Omit `judge_score`/`judge_explanation` from your `POST /v1/outcomes`
body entirely if you get `(None, None)` back, same as any other optional field.

### Rubric evaluators (opt-in, sampled)

`RubricEvaluator` scores one response against a named rubric: `groundedness`
(needs `context=`), `relevance` or `pass_fail`. It uses the same `local` or
`byo_cloud` judge as above and returns only a `RubricResult(rubric, score, label)`.
The judge's free text is never returned, because it can quote your prompt or
response.

```python
from savi import RubricEvaluator, SampledEvaluator

judge = SampledEvaluator(RubricEvaluator(), sample_rate=0.05)  # default is 0: off
result = judge.evaluate(
    "groundedness", prompt, response, context=retrieved_text,
    backend="local", model="your-judge-model",
)
if result:  # None when skipped by sampling, or on any failure
    requests.post(..., json={
        "agent_run_id": run_id, "outcome_status": "...", "outcome_source": "automated_test",
        "outcome_timestamp": now, "judge_score": result.score,
        "judge_rubric": result.rubric, "judge_label": result.label,
    })
```

Sampling is off until you set a rate; each judged call costs tokens on your judge
model, and 5% is a reasonable place to start. As with `explain()`, SAVI does not
grade answers itself and does not verify a judge's accuracy. `tests/golden/`
holds a labelled groundedness set; set `SAVI_JUDGE_GOLDEN_MODEL` to measure how
often your chosen judge agrees with those human labels before trusting its scores.
The backend stores `judge_rubric` and `judge_label` only when the tenant's
`outcome_explainer` flag is on, like `judge_score`.

---

## Stopping a call before it is made (opt-in policy and budget check)

The provider wrappers report each call *after* it returns, so a SAVI `block`
policy or a spend cap is recorded at intake and cannot stop that call. To have a
policy or a cap stop the call itself, turn on the check in the wrapper:

```python
from savi import SaviOpenAI, SaviPolicyBlocked

client = SaviOpenAI(api_key="...", savi_key="sk_...", tenant_id="...", team_id="engineering", precheck=True)
try:
    client.chat.completions.create(model="gpt-4o", messages=[...])
except SaviPolicyBlocked as blocked:
    print(blocked.result.reason)      # plain-language why; the provider was never called
```

`precheck=True` checks before every chat, embedding or message call, in
`SaviOpenAI`, `SaviAsyncOpenAI`, `SaviAnthropic` and `SaviAsyncAnthropic`. Answers
from the response cache are checked too. It sends the active run's agent, so agent
rules and a paused agent apply. Pass a `PolicyPrecheck` instead of `True` to set
its timeout or `on_unavailable`. The other wrappers do not have the option yet.

Or ask SAVI yourself, before any call:

```python
from savi import PolicyPrecheck, SaviPolicyBlocked

precheck = PolicyPrecheck(savi_key="sk_...", team_id="engineering")
try:
    precheck.enforce("openai", "gpt-4o", agent_id="support-bot")
except SaviPolicyBlocked as blocked:
    print(blocked.result.reason)      # plain-language why
else:
    client.chat.completions.create(...)
```

Nothing runs unless you call it, so the wrappers keep their latency. The check
is a read-only dry run on the server (no event is recorded; the real call is
recorded when the wrapper reports it) and it evaluates the same policies, scope,
canary rollout and precedence as intake. Pass `event_id=` (the id the event will
carry) so a canary rollout treats the check and the event the same, and
`estimated_cost_usd=` if a policy uses a cost condition or you want a spend cap
to count the call you are about to make; SAVI does not estimate the cost for you.

### Spend caps

A budget pool or a team cap can be set, in SAVI, to one of three modes:

- `alert` (the default): SAVI alerts when the cap is reached. The check never
  refuses a call because of it.
- `shadow`: the check still allows the call and sets `result.shadow_would_block`,
  so you can see what a block would have refused before turning it on. A cap has
  to run in shadow before it can be set to block.
- `block`: once spend has reached the cap the check answers `block`, and
  `enforce` raises `SaviPolicyBlocked`. `result.reason_code` is `"budget_cap"` and
  `result.deciding_cap` names the cap and its spend.

If someone with edit access has paused budget enforcement in SAVI, every cap acts
as `alert`. A cap that would have refused or shadow-flagged the call then answers
`allow` with `result.enforcement_paused` set to `True`, so you can tell that
apart from a call that was simply under its cap. Neither `shadow_would_block` nor a
block is reported while paused.

A team cap needs only the `team_id` you gave the client. A pool cap is by agent
run, so pass `agent_run_id=` or call inside an active `SpanContext`, and its run id
is used automatically.

```python
with SpanContext(workflow_id="support"):           # run id is picked up
    precheck.enforce("openai", "gpt-4o", estimated_cost_usd="0.02")
```

A cap is **not an exact ceiling**. SAVI adds a call's cost when the call is
reported, after it has finished, so calls already in flight when the cap is
reached can push spend past it, and a team's total can lag by a few seconds more.
The check only helps for calls your code checks first.

### Personal data in the prompt

With `precheck=True`, the wrappers also send the check the types of personal
data the SDK found in the prompt (the types only, never the text), so a SAVI
rule about a data type can refuse the call before it is made.

Pass `send_masked=True` to send the provider the masked prompt instead of the
original. The check and the report then say the data was masked, which a rule
that allows masked data accepts. It needs masking to work: install
`savi-sdk[pii]` and leave `mask_pii` on, or the client raises `ValueError` when
it is created. Available in the same four wrappers as `precheck=`.

### Agents paused by loop protection

If an agent makes more calls than its limit allows in a short window (by default more than 5 in 30 seconds), SAVI's loop protection pauses it for two minutes. The check refuses calls from a paused agent: `result.decision` is `"block"` and `result.reason_code` is `"agent_paused"`, and `enforce` raises `SaviPolicyBlocked`. Pass `agent_id=` so the check knows which agent is asking.

This only works for calls you check first. A call that never asks is not stopped, and SAVI does not switch an agent off at the provider. The pause clears by itself after the two minutes. A refusal for this reason is never cached, so the next call asks again.

### When SAVI cannot answer

By default the check fails open: a timeout (default 250 ms), an unreachable SAVI,
any error, or an answer SAVI marks `degraded` returns `allow` with `degraded=True`
rather than raising, because an outage must not stop your application. If you
would rather refuse a call than risk overspend, pass `on_unavailable="block"`:
an unavailable answer then becomes a `block` with `reason_code == "unavailable"`.
The choice is yours; the default is allow.

### Caching

Answers are cached per provider, model, team, agent and run. Policy answers use
`cache_ttl_seconds` (default 30). An answer that involved a cap in shadow or block
mode can go stale within seconds, so it uses `budget_cache_ttl_seconds` (default 2)
instead. Degraded answers are never cached. The cache holds at most
`max_cache_entries` answers (default 1,024); when it is full, expired answers go
first, then the oldest. The check adds a network round trip
on a cache miss, so it is not covered by the wrappers' under-2ms overhead figure.
There is an async form (`acheck`, `aenforce`). It is not wired into the wrappers
automatically.

---

## Alerting to your own systems (generic webhook)

**Requires a real SAVI account.** Budget breaches/spend spikes are computed
by SAVI's backend watching your accumulated spend over time, something a
`local_mode=True` client has no concept of (it has no memory of past calls at
all, let alone a budget to compare against) — so there's no local equivalent
to this feature, and the request below will fail without a valid `SAVI_KEY`.

SAVI ships three fixed alert channels (Slack, email, PagerDuty). If your
team runs its own incident tooling (an internal ops bot, ServiceNow, a
custom automation), configure a webhook instead, so your own systems get a
machine-readable event rather than requiring someone to read a Slack message
and re-key it.

```bash
curl -X PUT https://api.datagras.com/v1/settings/alert-destinations \
  -H "Authorization: Bearer $SAVI_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "webhook_url": "https://your-systems.example.com/savi-alerts",
    "webhook_secret": "a-secret-you-generate-yourself-16-chars-min"
  }'
```

`webhook_url` must be `https://` and resolve to a public address. SAVI
rejects a URL pointing at a private/internal network at both save time and
every dispatch. `webhook_secret` is optional; when set, every request is
HMAC-SHA256-signed.

Once configured, budget breaches, warnings, forecasts, and spend spikes
(more alert types are on the roadmap) POST this shape to your endpoint:

```json
{
  "event_type": "budget_breach",
  "severity": "needs_action",
  "tenant_id": "ten_yourcompany",
  "summary": "Budget breach: engineering — Spent $512.00 of $500.00 (102%) — monthly",
  "occurred_at": "2026-09-07T03:14:00+00:00",
  "incident_url": null,
  "metadata": {"pct_used": 1.024, "cap_usd": 500.0, "current_spend": 512.0,
               "period": "monthly", "team_id": "engineering"}
}
```

`severity` is machine-readable on purpose: `"needs_action"` means a human
should look at it, `"auto_resolved"` (used by future alert types where SAVI
itself resolves the situation, e.g. a stopped loop) means it's informational.
Route on this field rather than parsing `summary`.

Verifying the signature (Python example, adapt to your own stack):

```python
import hashlib, hmac

def verify_savi_webhook(raw_body: bytes, signature_header: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)
```

---

## Exporting to your existing Datadog / Grafana / Prometheus

**Requires a real SAVI account.** This endpoint reads aggregated metrics back
*out of* SAVI's backend — in `local_mode=True` there's no backend holding
your data to export, so there's nothing for this to expose.

`GET /v1/metrics/prometheus` exposes cost, token, latency, anomaly/quality-
flag, budget-pool, and governance-policy signals in standard Prometheus
text format, so they show up in whatever you already use to watch metrics
instead of requiring a separate SAVI dashboard tab. Check with your SAVI
contact for the full metric list and example scrape configs for Prometheus,
Grafana Agent, and Datadog's OpenMetrics check.

---

## OTLP trace export (OpenTelemetry)

Every wrapper can *also* emit each call as a standard OpenTelemetry span
(GenAI semantic conventions: `gen_ai.request.model`, `gen_ai.usage.input_tokens`,
etc.) to an OTLP endpoint of your choice — your own Datadog, Honeycomb,
Grafana Tempo, Jaeger, or any other OTel-compatible backend. This is
additive: it doesn't replace or change anything sent to SAVI itself, and
works the same in `local_mode=True` or with a real SAVI account.

Off by default. Enable it by setting an endpoint:

```bash
pip install "savi-sdk[otel]"
export SAVI_OTLP_EXPORT_ENDPOINT="http://localhost:4318/v1/traces"
# Optional:
export SAVI_OTLP_SERVICE_NAME="my-agent-service"       # default: savi-instrumented-app
export SAVI_OTLP_EXPORT_HEADERS="Authorization=Bearer <token>"  # comma-separated key=value pairs
```

No code changes needed — every `Savi*` wrapper picks this up automatically
through the same `resolve_emitter()` path they already use. If the `otel`
extra isn't installed, or the collector is unreachable, this fails silently
(a single warning is logged) and never affects SAVI's own telemetry.

The exported span contains only what already leaves your process for SAVI's
own pipeline — tokens, latency, model, finish reason, and correlation IDs
(`savi.workflow_id`, `savi.agent_run_id`, etc., namespaced so they never
collide with standard `gen_ai.*` attributes). It never includes raw prompt
or completion text, matching every wrapper's existing PII-masking behavior.

---

## What happens if SAVI is unreachable

Telemetry delivery **never raises in your application code**, regardless of
whether the SAVI backend is up. By default it never blocks either: `emit()`
only appends to an in-memory ring buffer (10,000 events, oldest dropped once
full); a background thread batches and POSTs it every `flush_interval_secs`
(default 5s). With `SAVI_SEND_NOW` on (below), each call waits for its send,
up to 5 seconds when SAVI does not answer.

- A permanent rejection (401/403/422, e.g. a dead key) is logged
  (`savi-sdk: ingest rejected ...`) and the batch is dropped, since retrying
  an invalid key won't fix itself.
- A transient failure (connection error, timeout, or 408/429/500/502/503/504)
  is logged and the batch is requeued to try again on the next flush tick.
- An event that cannot be sent as JSON (for example one holding a `datetime`
  or `NaN`) is skipped and logged (`savi-sdk: event <id> not sent, it is not
  valid JSON`); the rest of its batch is still sent. Any other unexpected
  error is logged and the background thread keeps running.
- SAVI's live ingest takes calls up to 24 hours old. Calls older than that,
  held through a longer outage, are sent to `/v1/events/bulk-import` instead,
  up to 500 at a time, once they are more than 24 hours and 5 minutes old.
  Calls within 5 minutes either side of 24 hours wait until then, so a small
  difference between this machine's clock and SAVI's cannot send one to the
  wrong place; a call either route refuses for its age is kept and tried on the
  other. Bulk import does not apply live policies, spend caps or alerts to
  these calls, since they describe the past; they are priced and stored.
- A prolonged outage can still lose events once the 10,000-event ring buffer
  fills, since it's bounded, not unbounded queueing. This is a real limit,
  not just a theoretical one, on a very long outage under sustained volume.
- On process exit, whatever's still buffered is flushed once, best-effort
  (`atexit`), so a normal shutdown doesn't lose the last few seconds of data.
  A `multiprocessing` worker, which ends without running `atexit`, is flushed
  the same way when it ends normally (`pool.close()` then `pool.join()`). A
  worker that is killed, as `with Pool() as pool:` does on leaving the block,
  loses what it had not sent: use `SAVI_SEND_NOW=1` there.

### Worker processes

A client created before the workers start (Gunicorn with `--preload`, Celery,
`multiprocessing` with fork) keeps working in each worker: the worker starts
its own sender and its own empty buffer, so no call is sent twice and a lock
held by the parent at the moment of the fork cannot stall it.

### AWS Lambda and other short-lived functions

A paused function never runs the background sender, so calls can be lost when
the function is stopped. Set `SAVI_SEND_NOW=1` and each call is sent before it
returns to your code. It is on by default inside AWS Lambda (when
`AWS_LAMBDA_FUNCTION_NAME` is set); `SAVI_SEND_NOW=0` turns it off. A call that
cannot be sent is kept and tried again with the next one.

None of this applies in [Local Mode](#local-mode): there's no network call to
fail in the first place. And none of it applies to the [response
cache](#response-caching) either — that's a separate, always-local mechanism
that doesn't touch the network regardless of `savi_key`/`local_mode`.

---

## Configuration

| Parameter | Env var | Default |
|---|---|---|
| `savi_key` | `SAVI_KEY` | required, unless `local_mode=True` |
| `endpoint` | `SAVI_ENDPOINT` | `https://api.datagras.com` (ignored when `local_mode=True` - never contacted) |
| `tenant_id` | — | required, unless `local_mode=True` |
| `team_id` | — | `"default"` |
| `mask_pii` | — | on if Presidio's installed, else unmasked with a warning (see [PII masking](#pii-masking)); pass `True` explicitly to make a missing Presidio a hard error, `False` to disable outright |
| `local_mode` | — | `False` (see [Local Mode](#local-mode)) |
| `local_pricing` | — | `None` (only used when `local_mode=True`) |
| `batch_size` | — | `100` (events per telemetry POST; ignored when `local_mode=True`; see [above](#what-happens-if-savi-is-unreachable)) |
| `flush_interval_secs` | — | `5.0` (how often the background thread flushes; ignored when `local_mode=True`) |
| — | `SAVI_SEND_NOW` | off, but on inside AWS Lambda. `1` sends each call before it returns, `0` never does (see [AWS Lambda](#aws-lambda-and-other-short-lived-functions)) |
| `enable_cache` | — | `False` (see [Response caching](#response-caching), 100% local) |
| `cache_ttl_seconds` | — | `300.0` (only used when `enable_cache=True`) |
| `cache_max_size` | — | `1000` (oldest entries evicted first; only used when `enable_cache=True`) |
| — | `SAVI_OTLP_EXPORT_ENDPOINT` | unset (OTLP export off); see [OTLP trace export](#otlp-trace-export-opentelemetry) |
| — | `SAVI_OTLP_SERVICE_NAME` | `"savi-instrumented-app"` (only used when `SAVI_OTLP_EXPORT_ENDPOINT` is set) |
| — | `SAVI_OTLP_EXPORT_HEADERS` | unset (only used when `SAVI_OTLP_EXPORT_ENDPOINT` is set) |
