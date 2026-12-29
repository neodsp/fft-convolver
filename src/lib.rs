//! # fft-convolver
//!
//! Fast, real-time safe FFT convolution for audio processing in Rust.
//!
//! Partitioned FFT convolution with zero latency, no allocations or locks while
//! processing, arbitrary input and output buffer sizes, and `f32` or `f64`
//! samples. Perfect for convolution reverbs, cabinet simulators and other
//! impulse response based effects.
//!
//! Port of [HiFi-LoFi/FFTConvolver](https://github.com/HiFi-LoFi/FFTConvolver)
//! to pure Rust.
//!
//! ## Quick Start
//!
//! ```rust
//! use fft_convolver::FFTConvolver;
//!
//! // A short impulse response: direct sound plus one echo.
//! let mut impulse_response = vec![0.0_f32; 100];
//! impulse_response[0] = 0.8;
//! impulse_response[50] = 0.3;
//!
//! // Allocates, so do this before the audio thread starts.
//! let mut convolver = FFTConvolver::default();
//! convolver.init(128, &impulse_response).unwrap();
//!
//! // Real-time safe. Input and output only have to match each other, they do not
//! // have to match the block size above.
//! let input = vec![0.25_f32; 256];
//! let mut output = vec![0.0_f32; 256];
//! convolver.process(&input, &mut output).unwrap();
//! ```
//!
//! [`set_response()`](FFTConvolver::set_response) swaps the impulse response and
//! [`reset()`](FFTConvolver::reset) clears the tail after a seek. Both are
//! real-time safe.
//!
//! ## Which convolver?
//!
//! All three produce the same output. They differ in how the work is
//! distributed.
//!
//! **[`FFTConvolver`]** uses a uniform block size and does everything on the
//! calling thread, which costs the same on every call. Start here. It is the
//! right choice up to roughly 16k samples of impulse response.
//!
//! **[`TwoStageFFTConvolver`]** adds a large tail block on top of a small head
//! block, which is several times cheaper on average for long responses. The
//! catch is that one call in every `tail_block_size / buffer_size` convolves the
//! whole tail at once and costs far more than its neighbours. Choose it for
//! offline rendering, where only the total cost matters, for swapping the
//! impulse response at runtime, and anywhere you cannot spawn a thread.
//!
//! **[`ThreadedFFTConvolver`]** splits the response the same way but hands the
//! tail to a worker thread, so the expensive call never lands on the audio
//! thread. Choose it for a long response in a real-time callback, where the CPU
//! budget is set by the worst callback rather than the average one. This matters
//! most for multi-channel signals: with [`TwoStageFFTConvolver`], every channel
//! at the same buffer size hits its tail block boundary on the same callback, so
//! the spike scales with channel count even though the typical call does not. It
//! has no `set_response()`, and its buffers should not exceed the tail block
//! size, or the worker has no time to deliver. To render offline with it, call
//! [`process_offline()`](ThreadedFFTConvolver::process_offline), which waits for
//! the worker instead of dropping a late tail.
//!
//! ## Examples
//!
//! Each one starts with what it is good for and what it is not, so you can pick
//! by reading the top of the file.
//!
//! | Example | Convolver | Good for |
//! |---|---|---|
//! | `basic` | [`FFTConvolver`] | short to medium responses; the same cost on every call |
//! | `two_stage` | [`TwoStageFFTConvolver`] | offline rendering; swapping the response at runtime; no threads |
//! | `threaded` | [`ThreadedFFTConvolver`] | long responses on an audio thread, at a steady cost per callback |
//! | `thread_priority` | [`ThreadedFFTConvolver`] | the same, with a real-time priority on the worker |
//! | `custom_thread` | [`ThreadedFFTConvolver`] | multi-channel signals: one thread serving every channel's tail, instead of one thread each |
//!
//! ```sh
//! cargo run --release --example basic
//! ```
//!
//! One more that is not about setting a convolver up: `jitter` measures the
//! per-callback cost of all three, so you can decide between them on your own
//! hardware.
//!
//! ## Benchmarks
//!
//! All numbers below are from one machine, an AMD Ryzen 7 7840U laptop, so the
//! two tables are comparable with each other. Absolute times will differ on
//! yours; run `cargo bench` and `cargo run --release --example jitter` to get
//! numbers for your own hardware, ideally the one you plan to deploy to.
//!
//! Average cost of one [`process()`](FFTConvolver::process) call, 512-sample
//! buffer:
//!
//! | IR length | [`FFTConvolver`] | [`TwoStageFFTConvolver`] | speedup |
//! |---|---|---|---|
//! | 4 096 | 5.37 µs | 8.59 µs | −1.6× (slower) |
//! | 16 384 | 15.38 µs | 13.89 µs | **1.1×** |
//! | 65 536 | 55.66 µs | 22.87 µs | **2.4×** |
//! | 131 072 | 113.53 µs | 26.97 µs | **4.2×** |
//!
//! The average hides the spike. Below is the spike factor: the 99th percentile
//! call time divided by the median, so 1.0 means every callback costs the same
//! and 10.0 means the worst callback takes ten times as long as a typical one.
//! 256-sample buffer:
//!
//! | IR length | [`FFTConvolver`] | [`TwoStageFFTConvolver`] | [`ThreadedFFTConvolver`] |
//! |---|---|---|---|
//! | 65 536 | 1.7 | 10.1 | 2.2 |
//! | 131 072 | 1.4 | 11.0 | 2.4 |
//! | 262 144 | 1.4 | 18.2 | 2.3 |
//!
//! [`TwoStageFFTConvolver`]'s spike is the algorithm and reproduces run after
//! run. What is left on the other two moves around between runs, because it is
//! the operating system scheduling a normal-priority thread. The gap widens with
//! channel count, since every channel reaches its tail block boundary on the
//! same callback.
//!
//! At very small buffers (64 samples and below) the ratio gets noisier without
//! meaning much more: the typical call there is only a few microseconds, so a
//! scheduling blip of a few tens of microseconds reads as a large multiple of a
//! tiny number. Absolute times, not the ratio, are what matter at that end; see
//! `cargo run --release --example jitter`.
//!
//! Thanks to [@orottier](https://github.com/orottier) for raising this in
//! [web-audio-api-rs#620](https://github.com/orottier/web-audio-api-rs/issues/620).
//!
//! ## Real-Time Safety
//!
//! [`process()`](FFTConvolver::process),
//! [`set_response()`](FFTConvolver::set_response) and
//! [`reset()`](FFTConvolver::reset) allocate nothing, take no locks and make no
//! syscalls. [`init()`](FFTConvolver::init) and
//! [`init_default()`](TwoStageFFTConvolver::init_default) allocate, so call them
//! before the audio thread starts.
//!
//! [`ThreadedFFTConvolver`] differs in three ways: it has no `set_response()`,
//! its [`process()`](ThreadedFFTConvolver::process) performs one thread wake per
//! tail block, and dropping it joins the worker thread, so drop it from a normal
//! thread rather than from the callback. Its
//! [`process_offline()`](ThreadedFFTConvolver::process_offline) and
//! [`sync()`](ThreadedFFTConvolver::sync) wait for the worker and are not
//! real-time safe.
//!
//! Real-time safe here means no allocations, locks or syscalls. It does not mean
//! constant time, which is what the benchmarks above are about.
//!
//! These paths are annotated with
//! [`rtsan-standalone`](https://crates.io/crates/rtsan-standalone), so
//! violations are caught by RealtimeSanitizer:
//!
//! ```sh
//! RTSAN_ENABLE=1 cargo test --lib
//! ```
//!
//! ## License
//!
//! Licensed under the MIT license.
#![deny(missing_debug_implementations)]

mod fft;
mod threaded;
mod two_stage;
mod utilities;
use crate::fft::Fft;
use crate::utilities::{
    complex_multiply_accumulate, complex_size, copy_and_pad, next_power_of_2, sum,
};
use realfft::num_complex::Complex;
use realfft::num_traits::Zero;
use realfft::{FftError, FftNum};
use rtsan_standalone::nonblocking;
use thiserror::Error;
pub use threaded::{TailWorker, ThreadedFFTConvolver};
pub use two_stage::TwoStageFFTConvolver;
pub use utilities::compute_tail_block_size;

/// Marked `#[non_exhaustive]` so that a future variant is not a breaking
/// change; match with a wildcard arm.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum FFTConvolverError {
    #[error("block size is not allowed to be zero")]
    BlockSizeZero,
    #[error("impulse response exceeds configured capacity")]
    ImpulseResponseExceedsCapacity,
    #[error("input and output buffers must have the same length")]
    InputOutputLengthMismatch,
    #[error("error in fft: {0}")]
    Fft(#[from] FftError),
    #[error("could not spawn the convolution worker thread: {0}")]
    WorkerSpawn(#[source] std::io::Error),
    #[error("the convolution worker stopped before finishing its work")]
    WorkerStopped,
}

/// FFTConvolver
/// Implementation of a partitioned FFT convolution algorithm with uniform block size.
///
/// Some notes on how to use it:
/// - After initialization with an impulse response, subsequent data portions of
///   arbitrary length can be convolved. The convolver internally can handle
///   this by using appropriate buffering.
/// - The convolver works without "latency" (except for the required
///   processing time, of course), i.e. the output always is the convolved
///   input for each processing call.
///
/// - The convolver is suitable for real-time processing which means that no
///   "unpredictable" operations like allocations, locking, API calls, etc. are
///   performed during processing (all necessary allocations and preparations take
///   place during initialization).
#[derive(Clone, Debug)]
pub struct FFTConvolver<F: FftNum> {
    ir_len: usize,
    block_size: usize,
    seg_size: usize,
    seg_count: usize,
    active_seg_count: usize,
    fft_complex_size: usize,
    segments: Vec<Vec<Complex<F>>>,
    segments_ir: Vec<Vec<Complex<F>>>,
    fft_buffer: Vec<F>,
    fft: Fft<F>,
    pre_multiplied: Vec<Complex<F>>,
    conv: Vec<Complex<F>>,
    overlap: Vec<F>,
    current: usize,
    input_buffer: Vec<F>,
    input_buffer_fill: usize,
}

impl<F: FftNum> Default for FFTConvolver<F> {
    fn default() -> Self {
        Self {
            ir_len: Default::default(),
            block_size: Default::default(),
            seg_size: Default::default(),
            seg_count: Default::default(),
            active_seg_count: Default::default(),
            fft_complex_size: Default::default(),
            segments: Default::default(),
            segments_ir: Default::default(),
            fft_buffer: Default::default(),
            fft: Default::default(),
            pre_multiplied: Default::default(),
            conv: Default::default(),
            overlap: Default::default(),
            current: Default::default(),
            input_buffer: Default::default(),
            input_buffer_fill: Default::default(),
        }
    }
}

impl<F: FftNum> FFTConvolver<F> {
    /// Initializes the convolver with an impulse response
    ///
    /// This method sets up all internal buffers and prepares the convolver for processing.
    /// The block size determines the internal partition size and affects efficiency.
    /// It will be rounded up to the next power of 2.
    ///
    /// All memory allocations happen during initialization, making subsequent processing
    /// operations real-time safe.
    ///
    /// # Arguments
    ///
    /// * `block_size` - Block size internally used by the convolver (partition size).
    ///   Will be rounded up to the next power of 2. Must be > 0.
    /// * `impulse_response` - The impulse response to convolve with. Can be empty.
    ///
    /// # Returns
    ///
    /// Returns `BlockSizeZero` if block_size is 0.
    ///
    /// # Example
    ///
    /// ```
    /// use fft_convolver::FFTConvolver;
    ///
    /// let mut convolver = FFTConvolver::<f32>::default();
    /// let ir = vec![0.5, 0.3, 0.2, 0.1];
    /// convolver.init(128, &ir).unwrap();
    /// ```
    pub fn init(
        &mut self,
        block_size: usize,
        impulse_response: &[F],
    ) -> Result<(), FFTConvolverError> {
        if block_size == 0 {
            return Err(FFTConvolverError::BlockSizeZero);
        }

        *self = Self::default();

        self.ir_len = impulse_response.len();

        if self.ir_len == 0 {
            return Ok(());
        }

        self.block_size = next_power_of_2(block_size);
        self.seg_size = 2 * self.block_size;
        self.seg_count = (self.ir_len as f64 / self.block_size as f64).ceil() as usize;
        self.active_seg_count = self.seg_count;
        self.fft_complex_size = complex_size(self.seg_size);

        // FFT
        self.fft.init(self.seg_size);
        self.fft_buffer = vec![F::zero(); self.seg_size];

        // prepare segments
        self.segments = vec![vec![Complex::zero(); self.fft_complex_size]; self.seg_count];

        // prepare ir
        self.segments_ir = vec![vec![Complex::zero(); self.fft_complex_size]; self.seg_count];
        for (i, segment) in self.segments_ir.iter_mut().enumerate() {
            let remaining = self.ir_len - (i * self.block_size);
            let size_copy = if remaining >= self.block_size {
                self.block_size
            } else {
                remaining
            };
            copy_and_pad(
                &mut self.fft_buffer,
                &impulse_response[i * self.block_size..],
                size_copy,
            );
            self.fft.forward(&mut self.fft_buffer, segment)?;
        }

        // prepare convolution buffers
        self.pre_multiplied = vec![Complex::zero(); self.fft_complex_size];
        self.conv = vec![Complex::zero(); self.fft_complex_size];
        self.overlap.resize(self.block_size, F::zero());

        // prepare input buffer
        self.input_buffer = vec![F::zero(); self.block_size];
        self.input_buffer_fill = 0;

        // reset current position
        self.current = 0;

        Ok(())
    }

    /// Updates the impulse response without reallocating buffers
    ///
    /// This method allows changing the impulse response at runtime while maintaining
    /// real-time safety by avoiding allocations. The new impulse response must not
    /// exceed the length of the original impulse response used during initialization.
    ///
    /// # Arguments
    ///
    /// * `impulse_response` - The new impulse response (must be ≤ original length)
    ///
    /// # Returns
    ///
    /// Returns `ImpulseResponseExceedsCapacity` if the new impulse response is longer
    /// than the original one.
    ///
    /// # Example
    ///
    /// ```
    /// use fft_convolver::FFTConvolver;
    ///
    /// let mut convolver = FFTConvolver::<f32>::default();
    /// let ir1 = vec![0.5, 0.3, 0.2, 0.1];
    /// convolver.init(4, &ir1).unwrap();
    ///
    /// // Update to a different impulse response of same or shorter length
    /// let ir2 = vec![0.8, 0.6, 0.4];
    /// convolver.set_response(&ir2).unwrap();
    /// ```
    #[nonblocking]
    pub fn set_response(&mut self, impulse_response: &[F]) -> Result<(), FFTConvolverError> {
        if impulse_response.len() > self.ir_len {
            return Err(FFTConvolverError::ImpulseResponseExceedsCapacity);
        }

        self.fft_buffer.fill(F::zero());
        self.conv.fill(Complex::zero());
        self.pre_multiplied.fill(Complex::zero());
        self.overlap.fill(F::zero());

        self.active_seg_count =
            (impulse_response.len() as f64 / self.block_size as f64).ceil() as usize;

        // Prepare IR
        for (i, segment) in self
            .segments_ir
            .iter_mut()
            .enumerate()
            .take(self.active_seg_count)
        {
            let remaining = impulse_response.len() - (i * self.block_size);
            let size_copy = if remaining >= self.block_size {
                self.block_size
            } else {
                remaining
            };
            copy_and_pad(
                &mut self.fft_buffer,
                &impulse_response[i * self.block_size..],
                size_copy,
            );
            self.fft.forward(&mut self.fft_buffer, segment)?;
        }

        // Clear remaining segments
        for segment in self.segments_ir.iter_mut().skip(self.active_seg_count) {
            segment.fill(Complex::zero());
        }

        self.input_buffer.fill(F::zero());
        self.input_buffer_fill = 0;
        self.current = 0;
        for segment in &mut self.segments {
            segment.fill(Complex::zero());
        }

        Ok(())
    }

    /// Convolves the input samples with the impulse response and outputs the result
    ///
    /// This is a real-time safe operation that performs no allocations. Internal buffering
    /// handles arbitrary sizes and ensures the output is always properly aligned with the
    /// input (zero latency except for processing time).
    ///
    /// If the convolver has no active impulse response, the output is filled with zeros.
    ///
    /// # Arguments
    ///
    /// * `input` - The input samples to convolve
    /// * `output` - Buffer to write the convolution result. Must have the same length as `input`.
    ///
    /// # Returns
    ///
    /// Returns `InputOutputLengthMismatch` if `input` and `output` have different lengths.
    /// Returns `Fft` error if an FFT operation fails.
    ///
    /// # Example
    ///
    /// ```
    /// use fft_convolver::FFTConvolver;
    ///
    /// let mut convolver = FFTConvolver::<f32>::default();
    /// let ir = vec![0.5, 0.3, 0.2];
    /// convolver.init(128, &ir).unwrap();
    ///
    /// let input = vec![1.0; 256];
    /// let mut output = vec![0.0; 256];
    /// convolver.process(&input, &mut output).unwrap();
    /// ```
    #[nonblocking]
    pub fn process(&mut self, input: &[F], output: &mut [F]) -> Result<(), FFTConvolverError> {
        if input.len() != output.len() {
            return Err(FFTConvolverError::InputOutputLengthMismatch);
        }

        if self.active_seg_count == 0 {
            output.fill(F::zero());
            return Ok(());
        }

        let mut processed = 0;
        while processed < output.len() {
            let input_buffer_was_empty = self.input_buffer_fill == 0;
            let processing = std::cmp::min(
                output.len() - processed,
                self.block_size - self.input_buffer_fill,
            );

            let input_buffer_pos = self.input_buffer_fill;
            self.input_buffer[input_buffer_pos..input_buffer_pos + processing]
                .copy_from_slice(&input[processed..processed + processing]);

            // Forward FFT
            copy_and_pad(&mut self.fft_buffer, &self.input_buffer, self.block_size);
            if let Err(err) = self
                .fft
                .forward(&mut self.fft_buffer, &mut self.segments[self.current])
            {
                output.fill(F::zero());
                return Err(err.into());
            }

            // complex multiplication
            if input_buffer_was_empty {
                self.pre_multiplied.fill(Complex::zero());
                for i in 1..self.active_seg_count {
                    let index_ir = i;
                    let index_audio = (self.current + i) % self.active_seg_count;
                    complex_multiply_accumulate(
                        &mut self.pre_multiplied,
                        &self.segments_ir[index_ir],
                        &self.segments[index_audio],
                    );
                }
            }
            self.conv.copy_from_slice(&self.pre_multiplied);
            complex_multiply_accumulate(
                &mut self.conv,
                &self.segments[self.current],
                &self.segments_ir[0],
            );

            // Backward FFT
            if let Err(err) = self.fft.inverse(&mut self.conv, &mut self.fft_buffer) {
                output.fill(F::zero());
                return Err(err.into());
            }

            // Add overlap
            sum(
                &mut output[processed..processed + processing],
                &self.fft_buffer[input_buffer_pos..input_buffer_pos + processing],
                &self.overlap[input_buffer_pos..input_buffer_pos + processing],
            );

            // Input buffer full => Next block
            self.input_buffer_fill += processing;
            if self.input_buffer_fill == self.block_size {
                // Input buffer is empty again now
                self.input_buffer.fill(F::zero());
                self.input_buffer_fill = 0;
                // Save the overlap
                self.overlap
                    .copy_from_slice(&self.fft_buffer[self.block_size..self.block_size * 2]);

                // Update the current segment
                self.current = if self.current > 0 {
                    self.current - 1
                } else {
                    self.active_seg_count - 1
                };
            }
            processed += processing;
        }
        Ok(())
    }

    /// Clears the internal processing state while preserving the impulse response
    ///
    /// This real-time safe operation resets all internal buffers that store the
    /// convolution state, effectively removing any "history" or "tail" from previous
    /// processing. The impulse response configuration remains intact, so processing
    /// can continue immediately.
    ///
    /// This is useful when handling stream discontinuities such as:
    /// - Seeking in audio playback
    /// - Pause/resume operations with large time gaps
    /// - Switching between different audio sources
    ///
    /// After calling `reset()`, the next `process()` call will produce output as if
    /// the convolver had just been initialized.
    ///
    /// # Example
    ///
    /// ```
    /// use fft_convolver::FFTConvolver;
    ///
    /// let mut convolver = FFTConvolver::<f32>::default();
    /// let ir = vec![0.5, 0.3, 0.2];
    /// convolver.init(128, &ir).unwrap();
    ///
    /// let input = vec![1.0; 256];
    /// let mut output = vec![0.0; 256];
    /// convolver.process(&input, &mut output).unwrap();
    ///
    /// // Clear the state when seeking to a new position
    /// convolver.reset();
    ///
    /// // Continue processing with fresh state
    /// convolver.process(&input, &mut output).unwrap();
    /// ```
    #[nonblocking]
    pub fn reset(&mut self) {
        self.input_buffer.fill(F::zero());
        self.input_buffer_fill = 0;

        self.fft_buffer.fill(F::zero());
        for segment in &mut self.segments {
            segment.fill(Complex::zero());
        }

        self.conv.fill(Complex::zero());
        self.pre_multiplied.fill(Complex::zero());

        self.overlap.fill(F::zero());
        self.current = 0;
    }
}

// Tests
#[cfg(test)]
mod tests {
    use crate::{FFTConvolver, FFTConvolverError};

    #[test]
    fn init_test() {
        let mut convolver = FFTConvolver::default();
        let ir = vec![1., 0., 0., 0.];
        convolver.init(10, &ir).unwrap();

        assert_eq!(convolver.ir_len, 4);
        assert_eq!(convolver.block_size, 16);
        assert_eq!(convolver.seg_size, 32);
        assert_eq!(convolver.seg_count, 1);
        assert_eq!(convolver.active_seg_count, 1);
        assert_eq!(convolver.fft_complex_size, 17);

        assert_eq!(convolver.segments.len(), 1);
        assert_eq!(convolver.segments.first().unwrap().len(), 17);
        for seg in &convolver.segments {
            for num in seg {
                assert_eq!(num.re, 0.);
                assert_eq!(num.im, 0.);
            }
        }

        assert_eq!(convolver.segments_ir.len(), 1);
        assert_eq!(convolver.segments_ir.first().unwrap().len(), 17);
        for seg in &convolver.segments_ir {
            for num in seg {
                assert_eq!(num.re, 1.);
                assert_eq!(num.im, 0.);
            }
        }

        assert_eq!(convolver.fft_buffer.len(), 32);
        assert_eq!(*convolver.fft_buffer.first().unwrap(), 1.);
        for &value in &convolver.fft_buffer[1..] {
            assert_eq!(value, 0.);
        }

        assert_eq!(convolver.pre_multiplied.len(), 17);
        for num in &convolver.pre_multiplied {
            assert_eq!(num.re, 0.);
            assert_eq!(num.im, 0.);
        }

        assert_eq!(convolver.conv.len(), 17);
        for num in &convolver.conv {
            assert_eq!(num.re, 0.);
            assert_eq!(num.im, 0.);
        }

        assert_eq!(convolver.overlap.len(), 16);
        for num in &convolver.overlap {
            assert_eq!(*num, 0.);
        }

        assert_eq!(convolver.input_buffer.len(), 16);
        for num in &convolver.input_buffer {
            assert_eq!(*num, 0.);
        }

        assert_eq!(convolver.input_buffer_fill, 0);
    }

    #[test]
    fn process_test() {
        let mut convolver = FFTConvolver::<f32>::default();
        let ir = vec![1., 0., 0., 0.];
        convolver.init(2, &ir).unwrap();

        let input = vec![0., 1., 2., 3.];
        let mut output = vec![0.; 4];
        convolver.process(&input, &mut output).unwrap();

        for i in 0..output.len() {
            assert_eq!(input[i], output[i]);
        }
    }

    #[test]
    fn reset_test() {
        // Create an impulse response with actual filtering characteristics
        let ir = vec![0.5, 0.3, 0.2, 0.1];
        let block_size = 4;

        // First convolver: process data, then clear, then process again
        let mut convolver1 = FFTConvolver::<f32>::default();
        convolver1.init(block_size, &ir).unwrap();

        // Process some data to build up history
        let history_input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut history_output = vec![0.0; 8];
        convolver1
            .process(&history_input, &mut history_output)
            .unwrap();

        // Clear the history
        convolver1.reset();

        // Process fresh data after clearing
        let test_input = vec![1.0, 1.0, 1.0, 1.0];
        let mut output1 = vec![0.0; 4];
        convolver1.process(&test_input, &mut output1).unwrap();

        // Second convolver: freshly initialized, process the same data
        let mut convolver2 = FFTConvolver::<f32>::default();
        convolver2.init(block_size, &ir).unwrap();
        let mut output2 = vec![0.0; 4];
        convolver2.process(&test_input, &mut output2).unwrap();

        // The outputs should be identical if clear() truly cleared all history
        for i in 0..output1.len() {
            assert!(
                (output1[i] - output2[i]).abs() < 1e-5,
                "Mismatch at index {}: cleared convolver produced {}, fresh convolver produced {}",
                i,
                output1[i],
                output2[i]
            );
        }
    }

    #[test]
    fn reset_preserves_configuration() {
        // Test that clear() preserves the convolver configuration
        let ir = vec![0.5, 0.3, 0.2, 0.1];
        let block_size = 4;

        let mut convolver = FFTConvolver::<f32>::default();
        convolver.init(block_size, &ir).unwrap();

        let ir_len = convolver.ir_len;
        let block_size_actual = convolver.block_size;
        let seg_size = convolver.seg_size;
        let seg_count = convolver.seg_count;

        // Process some data
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let mut output = vec![0.0; 4];
        convolver.process(&input, &mut output).unwrap();

        // Clear
        convolver.reset();

        // Configuration should be unchanged
        assert_eq!(convolver.ir_len, ir_len);
        assert_eq!(convolver.block_size, block_size_actual);
        assert_eq!(convolver.seg_size, seg_size);
        assert_eq!(convolver.seg_count, seg_count);
    }

    #[test]
    fn set_response_equals_init() {
        // Test that set_response produces the same results as init
        let ir1 = vec![0.5, 0.3, 0.2, 0.1];
        let ir2 = vec![0.8, 0.6, 0.4, 0.2];
        let block_size = 4;

        // Convolver 1: Initialize with ir1, then set_response to ir2
        let mut convolver1 = FFTConvolver::<f32>::default();
        convolver1.init(block_size, &ir1).unwrap();
        convolver1.set_response(&ir2).unwrap();

        // Convolver 2: Initialize directly with ir2
        let mut convolver2 = FFTConvolver::<f32>::default();
        convolver2.init(block_size, &ir2).unwrap();

        // Process the same input with both convolvers
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut output1 = vec![0.0; 8];
        let mut output2 = vec![0.0; 8];

        convolver1.process(&input, &mut output1).unwrap();
        convolver2.process(&input, &mut output2).unwrap();

        // The outputs should be identical
        for i in 0..output1.len() {
            assert!(
                (output1[i] - output2[i]).abs() < 1e-5,
                "Mismatch at index {}: set_response produced {}, init produced {}",
                i,
                output1[i],
                output2[i]
            );
        }
    }

    #[test]
    fn set_response_with_shorter_ir() {
        // Test that set_response works correctly with a shorter impulse response
        let ir1 = vec![0.5, 0.3, 0.2, 0.1, 0.05, 0.02];
        let ir2 = vec![0.8, 0.6, 0.4];
        let block_size = 4;

        // Initialize with longer IR, then set to shorter IR
        let mut convolver1 = FFTConvolver::<f32>::default();
        convolver1.init(block_size, &ir1).unwrap();
        convolver1.set_response(&ir2).unwrap();

        // Initialize directly with shorter IR
        let mut convolver2 = FFTConvolver::<f32>::default();
        convolver2.init(block_size, &ir2).unwrap();

        // Process the same input
        let input = vec![1.0, 1.0, 1.0, 1.0];
        let mut output1 = vec![0.0; 4];
        let mut output2 = vec![0.0; 4];

        convolver1.process(&input, &mut output1).unwrap();
        convolver2.process(&input, &mut output2).unwrap();

        // The outputs should be identical
        for i in 0..output1.len() {
            assert!(
                (output1[i] - output2[i]).abs() < 1e-5,
                "Mismatch at index {}: set_response produced {}, init produced {}",
                i,
                output1[i],
                output2[i]
            );
        }
    }

    #[test]
    fn set_response_too_long_returns_error() {
        // Test that set_response returns an error when IR is too long
        let ir1 = vec![0.5, 0.3, 0.2, 0.1];
        let ir2 = vec![0.8, 0.6, 0.4, 0.2, 0.1, 0.05];
        let block_size = 4;

        let mut convolver = FFTConvolver::<f32>::default();
        convolver.init(block_size, &ir1).unwrap();

        // Attempting to set a longer IR should fail
        let result = convolver.set_response(&ir2);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            FFTConvolverError::ImpulseResponseExceedsCapacity
        ));
    }

    #[test]
    fn test_zero_latency() {
        // Test that the algorithm has zero latency (no algorithmic delay)
        // An impulse at input[0] should produce output starting at output[0]
        let mut convolver = FFTConvolver::<f32>::default();

        // Use a simple impulse response: just pass through with some gain
        let ir = vec![0.5, 0.3, 0.2, 0.1];
        convolver.init(4, &ir).unwrap();

        // Send an impulse at the very first sample
        let mut input = vec![0.0; 16];
        input[0] = 1.0; // Impulse at position 0

        let mut output = vec![0.0; 16];
        convolver.process(&input, &mut output).unwrap();

        // Check that the first output sample has the impulse response
        // If there were latency, output[0] would be 0.0
        assert!(
            output[0].abs() > 0.0,
            "Output[0] should be non-zero, indicating zero latency. Got: {}",
            output[0]
        );

        // Verify the output matches the impulse response
        assert!(
            (output[0] - 0.5).abs() < 1e-5,
            "output[0] should be 0.5, got {}",
            output[0]
        );
        assert!(
            (output[1] - 0.3).abs() < 1e-5,
            "output[1] should be 0.3, got {}",
            output[1]
        );
        assert!(
            (output[2] - 0.2).abs() < 1e-5,
            "output[2] should be 0.2, got {}",
            output[2]
        );
        assert!(
            (output[3] - 0.1).abs() < 1e-5,
            "output[3] should be 0.1, got {}",
            output[3]
        );
    }

    #[test]
    fn reinit_with_shorter_ir_matches_fresh_init() {
        let long_ir = vec![0.5_f32; 1000];
        let short_ir = vec![0.8_f32, 0.6, 0.4, 0.2];
        let block_size = 4;

        // Re-initialized convolver
        let mut reinit = FFTConvolver::<f32>::default();
        reinit.init(block_size, &long_ir).unwrap();
        reinit.init(block_size, &short_ir).unwrap();

        // Freshly initialized convolver
        let mut fresh = FFTConvolver::<f32>::default();
        fresh.init(block_size, &short_ir).unwrap();

        let input = vec![1.0_f32; 64];
        let mut output_reinit = vec![0.0_f32; 64];
        let mut output_fresh = vec![0.0_f32; 64];

        reinit.process(&input, &mut output_reinit).unwrap();
        fresh.process(&input, &mut output_fresh).unwrap();

        for i in 0..output_reinit.len() {
            assert!(
                (output_reinit[i] - output_fresh[i]).abs() < 1e-5,
                "Mismatch at index {}: reinit produced {}, fresh produced {}",
                i,
                output_reinit[i],
                output_fresh[i]
            );
        }
    }

    #[test]
    fn process_mismatched_lengths_returns_error() {
        let mut convolver = FFTConvolver::<f32>::default();
        let ir = vec![1., 0., 0., 0.];
        convolver.init(4, &ir).unwrap();

        let input = vec![1.0; 4];
        let mut output = vec![0.0; 8];
        let result = convolver.process(&input, &mut output);
        assert!(matches!(
            result.unwrap_err(),
            FFTConvolverError::InputOutputLengthMismatch
        ));
    }

    #[test]
    fn reinit_with_empty_ir_produces_silence() {
        let long_ir = vec![0.5_f32; 1000];
        let block_size = 4;

        let mut convolver = FFTConvolver::<f32>::default();
        convolver.init(block_size, &long_ir).unwrap();
        convolver.init(block_size, &[]).unwrap();

        let input = vec![1.0_f32; 64];
        let mut output = vec![0.0_f32; 64];
        convolver.process(&input, &mut output).unwrap();

        for (i, &sample) in output.iter().enumerate() {
            assert!(
                sample.abs() < 1e-10,
                "Expected silence at index {}, got {}",
                i,
                sample
            );
        }
    }

    #[test]
    fn test_block_size_one() {
        let mut convolver = FFTConvolver::<f32>::default();
        let ir = vec![0.5_f32, 0.3, 0.2, 0.1];
        convolver.init(1, &ir).unwrap();
        assert_eq!(convolver.block_size, 1);

        let mut input = vec![0.0_f32; 16];
        input[0] = 1.0;
        let mut output = vec![0.0_f32; 16];
        convolver.process(&input, &mut output).unwrap();

        assert!((output[0] - 0.5).abs() < 1e-5);
        assert!((output[1] - 0.3).abs() < 1e-5);
        assert!((output[2] - 0.2).abs() < 1e-5);
        assert!((output[3] - 0.1).abs() < 1e-5);
    }

    #[test]
    fn test_large_ir() {
        // IR longer than a single block; verify output matches expectations over many segments
        let ir_len = 8192_usize;
        let block_size = 512;

        let mut ir = vec![0.0_f32; ir_len];
        ir[0] = 1.0; // identity

        let mut convolver = FFTConvolver::<f32>::default();
        convolver.init(block_size, &ir).unwrap();

        let input: Vec<f32> = (0..ir_len).map(|i| i as f32 * 0.001).collect();
        let mut output = vec![0.0_f32; ir_len];
        convolver.process(&input, &mut output).unwrap();

        for i in 0..ir_len {
            assert!(
                (output[i] - input[i]).abs() < 1e-4,
                "Mismatch at {}: input={}, output={}",
                i,
                input[i],
                output[i]
            );
        }
    }
}
