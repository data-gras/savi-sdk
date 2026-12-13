# savi-sdk

[![Tests](https://github.com/data-gras/savi-sdk/actions/workflows/test.yml/badge.svg)](https://github.com/data-gras/savi-sdk/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/data-gras/savi-sdk/branch/main/graph/badge.svg)](https://codecov.io/gh/data-gras/savi-sdk)
[![PyPI version](https://img.shields.io/pypi/v/savi-sdk.svg)](https://pypi.org/project/savi-sdk/)
[![Python versions](https://img.shields.io/pypi/pyversions/savi-sdk.svg)](https://pypi.org/project/savi-sdk/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**See what your AI calls cost and which ones carry personal data, in one report made on your own computer.**

savi-sdk wraps the client you already use for OpenAI, Azure OpenAI, Anthropic, Google Vertex AI or Gemini (google-genai), AWS Bedrock, Cohere or Mistral. Your call still goes straight to the provider. In local mode nothing is sent to SAVI, and you need no account.

![The top of a SAVI sample report made from made-up calls: 8 AI calls, about $0.01 for the priced calls, 1 with personal data, 1 answered from the cache, 1 failed. Below are totals, cost by model, and what SAVI noticed.](https://raw.githubusercontent.com/data-gras/savi-sdk/main/docs/sample-report.png)

[Open the full sample report](https://htmlpreview.github.io/?https://github.com/data-gras/savi-sdk/blob/main/docs/sample-report.html)

## What the report shows

- **Cost by model,** from prices you enter. A model with no price is named and left out of the total.
- **Prompts with personal data,** by type, such as an email address or a person's name. This includes [Australian and Indian ID numbers](https://github.com/data-gras/savi-sdk/blob/main/docs/personal-data-ids.md): TFN, Medicare, ABN, ACN, Aadhaar, PAN and UPI. It needs the [personal-data add-on](#flag-personal-data).
- **Failed calls,** and how long the rest took.
- **Repeated prompts,** so you can see what a cache would catch.

The report never holds what was asked or answered. Workflow, agent and user names do appear, unless you pass `hide_names=True`.

## Try it now: no account, no API key

```
pip install savi-sdk
python -m savi.local_report --demo
```

Needs Python 3.11 or later.

This writes `savi-sample-report.html` from made-up calls, and the report says it is a sample. Nothing is sent anywhere.

## Use it on your own calls

```
pip install "savi-sdk[openai]"
```

```python
import os
from savi import SaviOpenAI, local_report

local_report.start()   # prints each call, writes savi-report.html at the end

client = SaviOpenAI(api_key=os.environ["OPENAI_API_KEY"], local_mode=True)
client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is a token?"}],
)
```

First time with Python? [Getting started](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md) takes you from nothing installed to your first report.

### Add your prices

The report shows no cost until you add prices. Save them as `my-prices.json`, in US dollars per 1 million tokens, input then output. These numbers are examples, so use the ones on your provider's pricing page:

```json
{"gpt-4o-mini": [0.15, 0.60]}
```

Then change one line:

```python
local_report.start(pricing="my-prices.json")
```

### Flag personal data

```
pip install "savi-sdk[pii]"
python -m spacy download en_core_web_lg
```

This is a large download, and it may not install on some computers, such as Windows on ARM.

## Already have logs?

If your calls go through LiteLLM or OpenTelemetry, or you saved the API responses, you can skip the code change. Point the report at the folder:

```
python -m savi.local_report --import ./logs
```

Add `--pricing my-prices.json` once you have made that file. [Read logs you already have](https://github.com/data-gras/savi-sdk/blob/main/docs/log-import.md) says which records it reads and where each figure comes from. Most logs don't record personal data, so those calls show as "not checked".

## Where this fits

![How savi-sdk fits: your AI apps call the provider directly, the SDK wraps the client and records usage, cost, personal-data flags and run context. Local mode needs no account and sends nothing; it prints each call, writes an HTML report, and can read LiteLLM and OpenTelemetry logs you already have. Connected mode sends the records to the SAVI platform for analytics, policy signals, budgets and alerts. Optional: a local response cache, a pre-call policy check, outcome signals and OpenTelemetry export. Masking personal data protects SAVI's records, not the prompts sent to providers.](https://raw.githubusercontent.com/data-gras/savi-sdk/main/docs/images/savi-sdk-overview.png)

| Approach | Good for | What it misses |
|---|---|---|
| Your provider's billing page | What you are charged | Which prompts held personal data or were sent twice |
| Gateway or proxy | One place for limits and records across teams | Calls that don't go through it |
| Observability platform | History, traces and quality tests across teams | Anything you don't send to it. Most need an account or a server |
| **savi-sdk, local mode** | Cost and personal data for one run, on your own computer | History across runs, other teams, spend limits and alerts |

## When not to use this

- **You need the exact bill.** Costs use the prices you enter. Cached prompts are charged at the full input price unless you [add cache prices](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md#prices-for-cached-prompts), and a streamed OpenAI call is under-counted unless you set `stream_options={"include_usage": True}`.
- **You need to keep personal data from your provider.** savi-sdk flags it. The prompt you send is not changed.
- **You want to test answer quality.** Local mode doesn't score answers.
- **You want history or a team dashboard.** Local mode has neither.

SAVI's connected mode adds both, with spend limits and alerts. It is hosted and closed-source; this SDK is the open-source client. [Book a demo](https://www.datagras.com/savi/contact?utm_source=github&utm_medium=readme&utm_campaign=sdk-readme).

## More

| Page | What is in it |
|---|---|
| [Getting started](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md) | Step by step from a new computer: install, first calls, your prices, sharing the report, fixing common problems |
| [Australian and Indian ID numbers](https://github.com/data-gras/savi-sdk/blob/main/docs/personal-data-ids.md) | Which IDs are flagged, the check digits, and how false alarms were measured |
| [Read logs you already have](https://github.com/data-gras/savi-sdk/blob/main/docs/log-import.md) | LiteLLM, OpenTelemetry, SAVI events and saved API responses |
| [How the SDK works](https://htmlpreview.github.io/?https://github.com/data-gras/savi-sdk/blob/main/docs/how-it-works.html) | A short page that opens in your browser |
| [Reference](https://github.com/data-gras/savi-sdk/blob/main/docs/reference.md) | Install options, each provider, personal-data masking, response caching, agent tracing, outcomes, the pre-call check, alerts, OpenTelemetry export, configuration |
| [Examples](https://github.com/data-gras/savi-sdk/tree/main/examples) | Runnable scripts, from "needs nothing" to "needs a provider key" |
| [Changelog](https://github.com/data-gras/savi-sdk/blob/main/CHANGELOG.md) | What changed in each version |

## License

MIT. See [LICENSE](https://github.com/data-gras/savi-sdk/blob/main/LICENSE).
