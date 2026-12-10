# savi-sdk

[![Tests](https://github.com/data-gras/savi-sdk/actions/workflows/test.yml/badge.svg)](https://github.com/data-gras/savi-sdk/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/data-gras/savi-sdk/branch/main/graph/badge.svg)](https://codecov.io/gh/data-gras/savi-sdk)
[![PyPI version](https://img.shields.io/pypi/v/savi-sdk.svg)](https://pypi.org/project/savi-sdk/)
[![Python versions](https://img.shields.io/pypi/pyversions/savi-sdk.svg)](https://pypi.org/project/savi-sdk/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**See what your AI calls cost, how long they take, and which ones carry personal data, without changing your model code.**

savi-sdk wraps the client you already use for OpenAI, Azure OpenAI, Anthropic, Google Vertex AI, AWS Bedrock, Cohere or Mistral. Your call still goes straight to the provider; SAVI records tokens, time and cost alongside it.

![How savi-sdk fits: your AI apps call the provider directly, the SDK wraps the client and records usage, cost, personal-data flags and run context. Local mode needs no account and sends nothing; it prints each call, writes an HTML report, and can read LiteLLM and OpenTelemetry logs you already have. Connected mode sends the records to the SAVI platform for analytics, policy signals, budgets and alerts. Optional: a local response cache, a pre-call policy check, outcome signals and OpenTelemetry export. Masking personal data protects SAVI's records, not the prompts sent to providers.](https://raw.githubusercontent.com/data-gras/savi-sdk/main/docs/images/savi-sdk-overview.png)

## What the report shows

One run, on your own computer:

- What it cost by model, from prices you enter. A model with no price is left out of the total and named, never guessed.
- Which calls failed, and how long the rest took.
- The same prompt sent more than once, so you can see what a cache would catch.
- Which calls held personal data, by type (an email address, a person's name), with the personal-data add-on installed. The report never holds what was asked or answered.

[See a sample report](https://htmlpreview.github.io/?https://github.com/data-gras/savi-sdk/blob/main/docs/sample-report.html) or read [how the SDK works](https://htmlpreview.github.io/?https://github.com/data-gras/savi-sdk/blob/main/docs/how-it-works.html), two short pages that open in your browser.

## Try it now: no account, no API key

```
pip install savi-sdk
python -m savi.local_report --demo
```

This writes `savi-sample-report.html` from made-up calls, and the report says it is a sample. Nothing is sent anywhere.

## Use it on your own calls

```python
from savi import SaviOpenAI, local_report

local_report.start(pricing="my-prices.json")   # prints each call, writes savi-report.html at the end
client = SaviOpenAI(api_key="sk-...", local_mode=True)   # then call client as you do today
```

First time with Python? [Getting started](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md) takes you from nothing installed to your first report.

## Already have logs?

If your calls go through LiteLLM or OpenTelemetry, or you saved the API responses, you can skip the code change:

```
python -m savi.local_report --import ./logs --pricing my-prices.json
```

[Read logs you already have](https://github.com/data-gras/savi-sdk/blob/main/docs/log-import.md) says which records it reads and where each figure comes from.

## What local mode does not do

It shows one run on one computer. It has no history across runs, no view of other teams, and no spend limits, rules or alerts. Those come when SAVI is connected to your company. The SAVI service is hosted and closed-source; this SDK is the open-source client. [Book a demo](https://www.datagras.com/savi/contact?utm_source=github&utm_medium=readme&utm_campaign=sdk-readme) and tell us which providers and tools your teams use.

## More

| Page | What is in it |
|---|---|
| [Getting started](https://github.com/data-gras/savi-sdk/blob/main/docs/getting-started.md) | Step by step from a new computer: install, first calls, your prices, sharing the report, fixing common problems |
| [Australian and Indian ID numbers](https://github.com/data-gras/savi-sdk/blob/main/docs/personal-data-ids.md) | Which IDs are flagged, the check digits, and how false alarms were measured |
| [Read logs you already have](https://github.com/data-gras/savi-sdk/blob/main/docs/log-import.md) | LiteLLM, OpenTelemetry, SAVI events and saved API responses |
| [Reference](https://github.com/data-gras/savi-sdk/blob/main/docs/reference.md) | Install options, each provider, personal-data masking, response caching, agent tracing, outcomes, the pre-call check, alerts, OpenTelemetry export, configuration |
| [Examples](https://github.com/data-gras/savi-sdk/tree/main/examples) | Runnable scripts, from "needs nothing" to "needs a provider key" |
| [Changelog](https://github.com/data-gras/savi-sdk/blob/main/CHANGELOG.md) | What changed in each version |

## License

MIT. See [LICENSE](https://github.com/data-gras/savi-sdk/blob/main/LICENSE).
