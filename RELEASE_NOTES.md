## Unreleased

### Breaking Changes

- **`FFTConvolverError` gained a `WorkerSpawn` and a `WorkerStopped` variant** for a worker thread that could not be started or that no longer exists, and is now `#[non_exhaustive]`. Matches on it need a wildcard arm; in exchange, later variants will not be breaking.

### New Features

- **`ThreadedFFTConvolver`**: A two-stage convolver that runs the tail stage on a worker thread. `TwoStageFFTConvolver` computes the whole tail on the call that completes a tail block, which lowers the average cost per call but not the peak; this one keeps the head and transition stages on the audio thread and hands the tail block over instead, so the audio thread's cost stays steady. The handoff uses lock-free SPSC ring buffers and a wake based on the standard library's thread parking, never a mutex. The audio thread never waits for the worker: if a deadline is missed the tail contributes silence for that block period, `missed_blocks()` counts it, and the output is exact again afterwards. Keep the buffers passed to `process()` at or below `tail_block_size()`, since a larger one leaves the worker no time to deliver.

- **`ThreadedFFTConvolver::process_offline`**: Waits for the worker instead of missing a deadline, for rendering faster than real time. The output is exact for any buffer size. Not real-time safe.

- **`ThreadedFFTConvolver::init_with_setup`**: Runs a closure on the worker thread before it starts convolving, which is where a real-time priority has to be requested from on Linux and macOS. No priority is set by default, since the right value depends on what the host gave the audio callback.

- **`ThreadedFFTConvolver::split`**: Returns the convolver together with its `TailWorker` instead of spawning a thread, for callers who want to place the work themselves. `TailWorker::run` takes over a thread until the convolver is dropped, while `run_pending` does the work that is ready without blocking, so one thread can serve the tails of several convolvers.

### Chores

- **No optional dependencies, no features**: The `highpass_playback` example is gone, and with it the `audio-host`, `audio-file` and `audio-blocks` dependencies. It could only ever be compiled in CI, never run, since a runner has no audio device, and what it showed about this crate the other examples already cover. Building and testing now needs nothing beyond the crate itself, in particular not the ALSA and PulseAudio development headers.

- **Examples**: One per way of using the crate, each stating at the top what it is good for: `basic`, `two_stage`, `threaded`, `thread_priority` and `custom_thread`, plus `jitter` for measuring the per-callback cost of all three convolvers.

- **README generated from the crate docs**: The crate documentation now lives in `lib.rs` and the README is produced from it with [`cargo rdme`](https://crates.io/crates/cargo-rdme), so its code samples are compiled and run as doctests and its type references link to the API docs. A CI job fails if the two drift apart.
