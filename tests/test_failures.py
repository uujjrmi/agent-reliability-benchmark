import pytest

from arb.failures import FailureConfig, FailureInjector, FailureMode
from arb.types import ToolResponse


@pytest.mark.asyncio
async def test_incorrect_failure_mutates_response() -> None:
    injector = FailureInjector(FailureConfig({FailureMode.INCORRECT: 1.0}), seed=1)
    response = await injector.inject(ToolResponse("calculator", 5, 0.0))
    assert response.failure_type == FailureMode.INCORRECT.value
    assert response.content != 5


@pytest.mark.asyncio
async def test_unavailable_failure_marks_response_not_ok() -> None:
    injector = FailureInjector(FailureConfig({FailureMode.UNAVAILABLE: 1.0}), seed=1)
    response = await injector.inject(ToolResponse("search", "ok", 0.0))
    assert not response.ok
    assert response.failure_type == FailureMode.UNAVAILABLE.value

