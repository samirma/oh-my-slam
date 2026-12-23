"""The exception hierarchy of the package; the service maps it to API error codes
(``service.backend.api_error``)."""

from __future__ import annotations

from oh_my_slam.core.constants import RESTART_INFERENCE_SERVER, START_INFERENCE_SERVER

SERVER_HINT = f"start it with {START_INFERENCE_SERVER}"


class OhMySlamError(Exception):
    """Base class."""


class InputError(OhMySlamError):
    """An input file is missing, unreadable or of an unsupported type."""


class ServerUnavailableError(OhMySlamError):
    def __init__(self, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"inference server is not running{suffix} — {SERVER_HINT}")


class ServerModelsFailedError(ServerUnavailableError):
    """The server runs but its models failed to load (health status ``error``)."""

    def __init__(self, failed: str, log_path: str) -> None:
        OhMySlamError.__init__(
            self,
            f"inference server models failed to load ({failed}) — see {log_path}, fix the cause, "
            f"then restart with {RESTART_INFERENCE_SERVER}",
        )


class ServerLoadingError(ServerUnavailableError):
    """The server runs but is still loading its models after the command's bounded wait (health
    status ``loading``)."""

    def __init__(self, waited_s: float, log_path: str) -> None:
        OhMySlamError.__init__(
            self,
            f"inference server is still loading its models after {waited_s:.0f} s — run "
            f"{START_INFERENCE_SERVER}, which waits until they are loaded (progress in "
            f"{log_path}), then retry",
        )


class ServerStoppingError(ServerUnavailableError):
    """The server is shutting down (health status ``stopping``)."""

    def __init__(self) -> None:
        OhMySlamError.__init__(
            self,
            f"inference server is stopping — start it again with {START_INFERENCE_SERVER} "
            "(it waits until the old one has exited), then retry",
        )


class ServerProtocolError(ServerUnavailableError):
    """The running server speaks another protocol version than this code (health ``protocol``):
    it was started before an upgrade."""

    def __init__(self, server: int, client: int) -> None:
        OhMySlamError.__init__(
            self,
            f"the running inference server speaks protocol {server}, this version needs "
            f"{client} (it was started before an upgrade) — restart it with "
            f"{RESTART_INFERENCE_SERVER}",
        )


class ServerBusyError(OhMySlamError):
    """The server queue is full (HTTP 503) and retries were exhausted."""


class InferenceError(OhMySlamError):
    """The server returned an error for a request."""


class DeviceMemoryError(InferenceError):
    """The server's device ran out of memory for a request; a smaller one may fit."""


class MultiviewEngineError(InferenceError):
    """The external multi-view engine is missing or gave no answer; MapAnything may."""
