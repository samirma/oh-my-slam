# Inference server and lanes

Part of the [high-level specification](../high_level_spec.md) (§8, §10).

* **What it serves.** The inference server keeps every model resident except as noted below:
  * monocular depth;
  * gravity and intrinsics;
  * segmentation;
  * multi-view registration;
  * whatever else mapping needs.

  Requests pay no start-up cost for resident models. `server.sh` starts and stops the server
  and talks to it over a local socket. Only the inference server loads models, except:
  * The older mapper's COLMAP subprocess may load its built-in CPU `SIFT_LIGHTGLUE`
    matcher to re-match weak or loosely verified SIFT pairs during updates.
  * For an external multi-view engine the server may start one isolated, offline child per
    call, at most one at a time, after verifying the pinned commit and SHA-256 digests of
    sources and weights. The server owns and reaps it, terminating it on cancellation,
    shutdown or timeout. Each process confines MPS work to one thread. In this configuration
    the external engine and MapAnything load on demand; release MapAnything before starting
    the child.
* **Lanes.** These two lanes and the bulk step bound are required once `O3` itself is
  claimed. `O3-jobs` alone permits the single worker below (high_level_spec.md §12).
  * The **interactive** lane serves locate, frame analysis, dry runs and the registration phase
    of jobs.
  * The **bulk** lane serves fusion.
  * Bulk work holding the device thread is split into steps short enough that an interactive
    request waits at most one step, bounded by one frame's model time.
    A joint registration call in the child may span many frames. The server must wait off
    the device thread, keep serving interactive requests and check cancellation at least
    once per second, including while queued. The engine manifest sets a finite wall timeout
    per call including loading (`timeout_s`, 300 s for LoopMap). C12 still applies: the
    server may suspend the child while an interactive request waits for or uses the device.
    Each pause and their sum per call are bounded and do not count toward `timeout_s`; a
    suspended child still ends on cancel, stop, timeout or a crash of the server.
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
