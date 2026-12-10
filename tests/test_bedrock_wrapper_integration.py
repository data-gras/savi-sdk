"""SaviBedrockRuntime against a real boto3 bedrock-runtime client pointed at
Floci (a free local AWS emulator, github.com/floci-io/floci), not a
MagicMock. test_bedrock_wrapper.py's own docstring says "boto3 is mocked
throughout, no real AWS calls or credentials required" - true and
deliberate for a fast unit-test file, but it structurally cannot catch a
wiring bug (wrong endpoint/region, a kwarg boto3 itself would reject, a
response-shape assumption that only holds for the mock). This file closes
that gap without touching the unit tests or the wrapper itself: bedrock.py's
existing `_client=` parameter (already used to inject the MagicMock) accepts
a real client just as well.

Skips cleanly when SAVI_TEST_AWS_EMULATOR_URL isn't set, so this is a no-op
for anyone not running the `aws-emulator` service (docker-compose.test.yml)
or its CI equivalent - it never touches real AWS or costs anything.
"""
import os

import boto3
import pytest

from savi.bedrock import SaviBedrockRuntime
from unittest.mock import MagicMock

pytestmark = pytest.mark.skipif(
    not os.environ.get("SAVI_TEST_AWS_EMULATOR_URL"),
    reason="SAVI_TEST_AWS_EMULATOR_URL not set — needs the aws-emulator service (docker-compose.test.yml) running",
)

_MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"
_MESSAGES = [{"role": "user", "content": [{"text": "Summarise this contract."}]}]


@pytest.fixture
def real_bedrock_client():
    return boto3.client(
        "bedrock-runtime",
        endpoint_url=os.environ["SAVI_TEST_AWS_EMULATOR_URL"],
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


@pytest.fixture
def savi(real_bedrock_client):
    return SaviBedrockRuntime(
        savi_key="sk_test", tenant_id="ten_test", team_id="engineering",
        mask_pii=False, _collector=MagicMock(), _client=real_bedrock_client,
    )


def test_converse_against_a_real_client_emits_a_correctly_shaped_event(savi):
    response = savi.converse(model_id=_MODEL_ID, messages=_MESSAGES)

    # Floci stubs the model's actual reply, this confirms the real HTTP
    # round trip and response parsing work, not the reply content.
    assert response["stopReason"] == "end_turn"
    assert "usage" in response

    event = savi._collector.emit.call_args[0][0]
    assert event["provider"] == "bedrock"
    assert event["model"] == _MODEL_ID
    assert event["tokens_in"] > 0
    assert event["tokens_out"] > 0
    assert event["finish_reason"] == "end_turn"


@pytest.mark.asyncio
async def test_converse_async_against_a_real_client(savi):
    response = await savi.converse_async(model_id=_MODEL_ID, messages=_MESSAGES)
    assert response["stopReason"] == "end_turn"
    event = savi._collector.emit.call_args[0][0]
    assert event["tokens_in"] > 0
