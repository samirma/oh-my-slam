# Inference server

Part of the [high-level specification](../high_level_spec.md) (§8). `server.sh` starts and stops the
inference server (api.md §1).

* **Health.** `GET /api/health` [`Health`] reports:
  * the service state, and the inference server state (`ready`, `starting`, `degraded`, `down`);
  * device memory in use against its cap;
  * the waiting work, in `lanes`: per lane `idle` / `busy`, queue length, and the age of the oldest
    item. Once `O3` is claimed they are `interactive` (locate, frame analysis, dry runs and the
    registration of jobs) and `bulk` (fusion); before, one lane, `worker`, stands for the jobs.
* **No start-up wait.** Once the inference server is `ready`, a locate, a frame analysis or a dry run
  does not wait for a model to load.
* **No endless work.** Work that hangs is ended after a time limit (`README.md`), so no job stays
  running for ever.
* **Without it.** When the inference server is down, an operation that needs it answers
  `inference_unavailable`. Reads of a map never need it.
* **Recovery.** A device out-of-memory error answers `out_of_memory` for that request. The server
  recovers without a manual restart, and reports `degraded` until it has.
* **Crash.** An inference server that crashed does not start again by itself: it is `down`, and
  `inference.error` in `Health` says that it crashed, until `server.sh` is stopped and started.
  * The log of a crash, of the inference server or of the service, lets a developer find its cause: it
    holds the time, the work in hand, how the process ended and, where there is one, the error with
    its stack. `README.md` says where the logs are.
