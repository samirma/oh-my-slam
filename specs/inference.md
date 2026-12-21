# Inference server and lanes

Part of the [high-level specification](../high_level_spec.md) (§8, §10).

* **What it serves.** The inference server keeps every model resident except as noted below:
  * monocular depth;
  * gravity and intrinsics;
  * segmentation;
  * multi-view registration fallbacks;
  * whatever else mapping needs.

  Requests pay no start-up cost for resident models. `server.sh` starts and stops the server
  and talks to it over a local socket. No other process loads a model, with one exception:
  the older mapper's COLMAP subprocess may load its built-in CPU `SIFT_LIGHTGLUE`
  matcher to re-match weak or loosely verified SIFT pairs during updates.
* **Lanes.** These two lanes and the bulk step bound are required once `O3` itself is
  claimed. `O3-jobs` alone permits the single worker below (high_level_spec.md §12).
  * The **interactive** lane serves locate, frame analysis, dry runs and the registration phase
    of jobs.
  * The **bulk** lane serves fusion.
  * Bulk work is split into steps short enough that an interactive request waits at most one
    step. Each step runs one frame's inference, so a step is bounded by that frame's model time.
  * On a device that cannot run two models at once, such as the single MPS queue of Apple
    silicon, the lanes are priority queues: the interactive lane always runs first.
  * On a CUDA host they may run concurrently.
  * **Single worker.** Before claiming `O3`, a service may use one worker without
    lanes. Its inference requests then form a priority queue: locate, dry-run and frame-analysis
    requests are served before fusion requests, so that none of them waits behind fusion; the
    C12 latency target (evaluation.md) is the test.
* **Health.** `GET /api/health` [`Health`] reports:
  * the service state, and the inference server state (`ready`, `starting`, `degraded`, `down`);
  * device memory in use against its cap;
  * per lane: `idle` / `busy`, queue length, and the age of the oldest item. With lanes they are
    `interactive` and `bulk`. Without lanes, one lane, `worker`: the service's single job
    worker, with its state and queue length.

  When the inference server is down, an operation that needs it answers
  `inference_unavailable`. Reads of committed versions never need it.
* **Restart.** A device out-of-memory error answers `out_of_memory` for that request. The server
  frees and recovers without a manual restart, and reports `degraded` until it has.
