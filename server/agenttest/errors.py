"""Why a call gave no turn."""

from __future__ import annotations


class ProviderError(Exception):
    """A model call that did not give a turn."""


class FatalError(ProviderError):
    """Stops the whole run: the key, the model, the account or the request is wrong, so every trap would
    fail the same way."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class CallFailed(ProviderError):
    """One call failed after its retries (rate limits, server errors, the network): that trap run did not
    finish."""


class Stopped(ProviderError):
    """The run was cancelled, or its time budget ran out, while a call waited to be retried."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why
