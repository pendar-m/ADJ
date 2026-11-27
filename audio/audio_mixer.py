
import threading

import librosa
import numpy as np
import sounddevice as sd
from .soundtouch_processor import SoundTouchProcessor
from .eq_processor import EQProcessor

class DualDeckMixer:

    def __init__(self, sample_rate=44100, blocksize=1024):

        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        if blocksize <= 0:
            raise ValueError("Blocksize must be positive.")

        self.sample_rate = sample_rate
        self.blocksize = blocksize

        self._stream = None

        self._decks = [None, None]
        self._positions = [0, 0]

        self._deck_started = [False, False]
        self._deck_active = [False, False]

        self._trim_gains = [1.0, 1.0]
                # Limiter
        self._limiter_ceiling = 0.95
        self._limiter_release = 0.15
        self._limiter_gain = 1.0

        self._audio_metrics = {
            "input_peak": 0.0,
            "output_peak": 0.0,
            "input_rms": 0.0,
            "output_rms": 0.0,
            "limiter_gain": 1.0
        }
        self._crossfader = 0.0
        self._eq_processors = [
            EQProcessor(sample_rate, channels=2),
            EQProcessor(sample_rate, channels=2)
        ]

        self._eq_gains = [
            {"low": 0.0, "mid": 0.0, "high": 0.0},
            {"low": 0.0, "mid": 0.0, "high": 0.0}
        ]
        
        self._ramp_start = 0.0
        self._ramp_target = 0.0
        self._ramp_total_frames = 0
        self._ramp_progress = 0

        self._crossfade_start_at_sample = None
        self._transition_at_sample = None
        self._transition_duration = 0.0
        self._transition_triggered = False

        self._control_lock = threading.RLock()
        self._finished = threading.Event()

        self._active = False
        self._stopping = False

    # ==========================================
    # AUDIO PREPARATION
    # ==========================================

    def _prepare_audio(
        self,
        audio_data,
        original_sr,
        deck_index,
        tempo_ratio=1.0
    ):
        audio = np.asarray(audio_data, dtype=np.float32)

        if audio.size == 0:
            raise ValueError("Audio data is empty.")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid values.")

        if original_sr <= 0:
            raise ValueError("Invalid sample rate.")

        if not np.isfinite(tempo_ratio) or tempo_ratio <= 0:
            raise ValueError("Tempo ratio must be positive.")

        # Convert to channels-first format.
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]

        elif audio.ndim == 2:
            if audio.shape[0] > 2 and audio.shape[1] <= 2:
                audio = audio.T

            if audio.shape[0] not in (1, 2):
                raise ValueError("Unsupported number of channels.")

        else:
            raise ValueError("Unsupported audio dimensions.")

        # Resampling.
        if original_sr != self.sample_rate:
            audio = librosa.resample(
                audio,
                orig_sr=original_sr,
                target_sr=self.sample_rate,
                axis=1
            )

        # Convert mono to stereo.
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)

        # Convert to samples-first format.
        audio = np.ascontiguousarray(audio.T, dtype=np.float32)

        # Tempo matching.
        if not np.isclose(tempo_ratio, 1.0):
            chunk_size = 8192
            processed_chunks = []

            with SoundTouchProcessor(
                sample_rate=self.sample_rate,
                channels=2
            ) as processor:

                processor.set_tempo_ratio(tempo_ratio)

                if processor.fallback_mode:
                    print(
                        f"Deck {deck_index + 1}: "
                        "SoundTouch unavailable, using Librosa fallback."
                    )
                else:
                    print(
                        f"Deck {deck_index + 1}: "
                        "Using SoundTouch."
                    )

                for start in range(0, len(audio), chunk_size):
                    chunk = audio[start:start + chunk_size]

                    output = processor.process_chunk(chunk)

                    if len(output) > 0:
                        processed_chunks.append(output)

                # Flush remaining audio.
                final_output = processor.flush()

                if len(final_output) > 0:
                    processed_chunks.append(final_output)

            if not processed_chunks:
                raise RuntimeError("Tempo processing produced no audio.")

            audio = np.concatenate(processed_chunks, axis=0)

        return np.ascontiguousarray(audio, dtype=np.float32)
    ##############################################
    @staticmethod
    def _calculate_rms(audio, start_sample, window_samples):
        end_sample = min(
            start_sample + window_samples,
            len(audio)
        )

        segment = audio[start_sample:end_sample]

        if len(segment) == 0:
            return 0.0

        return float(
            np.sqrt(
                np.mean(np.square(segment, dtype=np.float64))
            )
        )

    def _calculate_loudness_match(
        self,
        deck_a,
        deck_b,
        transition_sample,
        position_b,
        window_seconds=3.0,
        target_peak=0.70
        ):
        window_samples = int(
            window_seconds * self.sample_rate
        )

        segment_a = deck_a[
            transition_sample:transition_sample + window_samples
        ]

        segment_b = deck_b[
            position_b:position_b + window_samples
        ]

        if len(segment_a) == 0 or len(segment_b) == 0:
            return {
                "rms_a": 0.0,
                "rms_b": 0.0,
                "peak_a": 0.0,
                "peak_b": 0.0,
                "gain_a": 1.0,
                "gain_b": 1.0
            }

        rms_a = float(
            np.sqrt(np.mean(np.square(segment_a, dtype=np.float64)))
        )

        rms_b = float(
            np.sqrt(np.mean(np.square(segment_b, dtype=np.float64)))
        )

        peak_a = float(np.max(np.abs(segment_a)))
        peak_b = float(np.max(np.abs(segment_b)))

        if rms_a < 1e-6 or rms_b < 1e-6:
            return {
                "rms_a": rms_a,
                "rms_b": rms_b,
                "peak_a": peak_a,
                "peak_b": peak_b,
                "gain_a": 1.0,
                "gain_b": 1.0
            }

        # Stage Track A.
        gain_a = min(
            1.0,
            target_peak / max(peak_a, 1e-6)
        )

        # Match Track B's RMS to Track A.
        desired_gain_b = (rms_a * gain_a) / rms_b

        # Limit Track B's gain using both RMS and peak constraints.
        peak_limit_b = target_peak / max(peak_b, 1e-6)

        gain_b = min(
            desired_gain_b,
            2.0,
            peak_limit_b
        )

        return {
            "rms_a": rms_a,
            "rms_b": rms_b,
            "peak_a": peak_a,
            "peak_b": peak_b,
            "gain_a": float(gain_a),
            "gain_b": float(gain_b)
        }
    # ==========================================
    # PLAY
    # ==========================================

    def play(
        self,
        audio_a,
        sr_a,
        audio_b,
        sr_b,
        ratio_a=1.0,
        ratio_b=1.0,
        start_offset_a=0.0,
        start_offset_b=0.0,
        transition_at=None,
        crossfade_start_at=None,
        crossfade_duration=8.0
    ):

        self.stop()

        # Prepare both decks.
        deck_a = self._prepare_audio(
            audio_a,
            sr_a,
            0,
            ratio_a
        )

        deck_b = self._prepare_audio(
            audio_b,
            sr_b,
            1,
            ratio_b
        )
        for processor in self._eq_processors:
            processor.reset()
        # Validate offsets.
        offsets = [start_offset_a, start_offset_b]

        for offset in offsets:

            if not np.isfinite(offset) or offset < 0:
                raise ValueError(
                    "Start offsets must be finite and non-negative."
                )

        if (
            not np.isfinite(crossfade_duration)
            or crossfade_duration < 0
        ):
            raise ValueError(
                "Crossfade duration must be non-negative."
            )

        position_a = int(
            round(start_offset_a * self.sample_rate)
        )

        position_b = int(
            round(start_offset_b * self.sample_rate)
        )

        if position_a >= len(deck_a):
            raise ValueError("Track A offset exceeds duration.")

        if position_b >= len(deck_b):
            raise ValueError("Track B offset exceeds duration.")

        transition_sample = None
        crossfade_start_sample = None
        loudness_position_b=None
        if transition_at is not None:

            if not np.isfinite(transition_at):
                raise ValueError("Invalid transition time.")

            if transition_at <= start_offset_a:
                raise ValueError(
                    "Transition must happen after Track A starts."
                )

            transition_sample = int(
                round(transition_at * self.sample_rate)
            )

            if transition_sample >= len(deck_a):
                raise ValueError(
                    "Transition time exceeds Track A duration."
                )

            if crossfade_start_at is None:
                crossfade_start_at = transition_at

            if not np.isfinite(crossfade_start_at):
                raise ValueError("Invalid crossfade start time.")

            if crossfade_start_at < start_offset_a:
                raise ValueError(
                    "Crossfade must not start before Track A starts."
                )

            if crossfade_start_at > transition_at:
                raise ValueError(
                    "Crossfade cannot start after the transition point."
                )

            crossfade_start_sample = int(
                round(crossfade_start_at * self.sample_rate)
            )

            if crossfade_start_sample >= len(deck_a):
                raise ValueError(
                    "Crossfade start exceeds Track A duration."
                )

        elif crossfade_start_at is not None:
            raise ValueError(
                "Crossfade start requires a transition point."
            )
                # ==========================================
        # LOUDNESS MATCHING
        # ==========================================

# ==========================================
# GAIN STAGING
# ==========================================

        if transition_sample is not None:
            loudness_sample_b = (
            position_b
            if loudness_position_b is None
            else int(round(
                loudness_position_b * self.sample_rate
            ))
        )

        loudness_info = self._calculate_loudness_match(
            deck_a=deck_a,
            deck_b=deck_b,
            transition_sample=transition_sample,
            position_b=loudness_sample_b,
            window_seconds=3.0,
            target_peak=0.70
        )

        print("\n--- GAIN STAGING ---")
        print(f"Track A RMS: {loudness_info['rms_a']:.5f}")
        print(f"Track B RMS: {loudness_info['rms_b']:.5f}")
        print(f"Track A Peak: {loudness_info['peak_a']:.5f}")
        print(f"Track B Peak: {loudness_info['peak_b']:.5f}")
        print(f"Track A Gain: {loudness_info['gain_a']:.3f}")
        print(f"Track B Gain: {loudness_info['gain_b']:.3f}")
        with self._control_lock:

            self._decks = [deck_a, deck_b]

            self._positions = [
                position_a,
                position_b
            ]

            # Deck A starts immediately.
            # Deck B waits for the scheduled transition.
            self._deck_started = [True, False]

            self._deck_active = [True, True]

            self._trim_gains = [loudness_info["gain_a"],loudness_info["gain_b"]]

            self._crossfader = 0.0

            self._ramp_start = 0.0
            self._ramp_target = 0.0
            self._ramp_total_frames = 0
            self._ramp_progress = 0
            self._limiter_gain = 1.0

            self._audio_metrics = {
                "input_peak": 0.0,
                "output_peak": 0.0,
                "input_rms": 0.0,
                "output_rms": 0.0,
                "limiter_gain": 1.0}
            self._transition_at_sample = transition_sample
            self._transition_duration = crossfade_duration
            self._transition_triggered = False

            self._finished.clear()

            self._transition_at_sample = transition_sample
            self._crossfade_start_at_sample = crossfade_start_sample
            self._active = True
            self._stopping = False

        try:

            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=2,
                dtype="float32",
                callback=self._audio_callback
            )

            self._stream.start()

        except Exception:

            self._active = False
            self._finished.set()

            raise

    # ==========================================
    # SCHEDULED TRANSITION
    # ==========================================

    def _trigger_scheduled_transition(self):

        with self._control_lock:

            if self._crossfade_start_at_sample is None:
                return

            if self._transition_triggered:
                return

            current_position = self._positions[0]

            if current_position < self._crossfade_start_at_sample:
                return

            if self._positions[1] >= len(self._decks[1]):

                self._deck_active[1] = False
                self._transition_triggered = True
                self._crossfade_start_at_sample = None

                return

            self._deck_started[1] = True
            self._deck_active[1] = True

            self._ramp_start = self._crossfader
            self._ramp_target = 1.0

            self._ramp_total_frames = int(
                self._transition_duration * self.sample_rate
            )

            self._ramp_progress = 0

            if self._transition_duration == 0:
                self._crossfader = 1.0

            self._transition_triggered = True
            self._crossfade_start_at_sample = None

    # ==========================================
    # START DECK
    # ==========================================

    def start_deck(self, deck_index):

        if deck_index not in (0, 1):
            raise ValueError("Invalid deck index.")

        with self._control_lock:

            if not self._active:
                return

            if self._decks[deck_index] is None:
                return

            if self._positions[deck_index] >= len(
                self._decks[deck_index]
            ):
                self._deck_active[deck_index] = False
                return

            self._deck_started[deck_index] = True
            self._deck_active[deck_index] = True

    # ==========================================
    # CROSSFADE GAINS
    # ==========================================

    @staticmethod
    def _calculate_gains(value):

        value = np.clip(value, 0.0, 1.0)

        gain_a = np.cos(value * np.pi / 2)
        gain_b = np.sin(value * np.pi / 2)

        return gain_a, gain_b

    # ==========================================
    # GAIN CURVES
    # ==========================================

    def _get_gain_curves(self, frames):

        with self._control_lock:

            if self._ramp_total_frames > 0:

                remaining = (
                    self._ramp_total_frames
                    - self._ramp_progress
                )

                count = min(frames, remaining)

                progress = (
                    np.arange(count, dtype=np.float32)
                    + self._ramp_progress
                ) / self._ramp_total_frames

                progress = np.clip(progress, 0.0, 1.0)

                # Smoothstep interpolation.
                smooth = progress * progress * (
                    3.0 - 2.0 * progress
                )

                values = (
                    self._ramp_start
                    + (
                        self._ramp_target - self._ramp_start
                    ) * smooth
                )

                self._ramp_progress += count

                if self._ramp_progress >= self._ramp_total_frames:

                    self._crossfader = self._ramp_target

                    self._ramp_total_frames = 0
                    self._ramp_progress = 0

                if count < frames:

                    values = np.concatenate([
                        values,
                        np.full(
                            frames - count,
                            self._crossfader,
                            dtype=np.float32
                        )
                    ])

            else:

                values = np.full(
                    frames,
                    self._crossfader,
                    dtype=np.float32
                )

            gain_a = np.cos(values * np.pi / 2)
            gain_b = np.sin(values * np.pi / 2)

            gain_a *= self._trim_gains[0]
            gain_b *= self._trim_gains[1]
            print(
                f"\rCrossfader: {values[-1]:.3f} | "
                f"Deck A: {gain_a[-1]:.3f} | "
                f"Deck B: {gain_b[-1]:.3f}",
                end="",
                flush=True
            )
            return gain_a, gain_b

    # ==========================================
    # LIMITER AND AUDIO MONITOR
    # ==========================================

    def _apply_limiter(self, audio):
        if audio.size == 0:
            return

        input_peak = float(np.max(np.abs(audio)))

        input_rms = float(
            np.sqrt(np.mean(np.square(audio, dtype=np.float64)))
        )

        if input_peak > self._limiter_ceiling:
            target_gain = self._limiter_ceiling / input_peak
        else:
            target_gain = 1.0

        # Fast attack, gradual release.
        if target_gain < self._limiter_gain:
            self._limiter_gain = target_gain
        else:
            coefficient = np.exp(
                -len(audio) /
                (self.sample_rate * self._limiter_release)
            )

            self._limiter_gain = (
                target_gain
                + (self._limiter_gain - target_gain) * coefficient
            )

        audio *= self._limiter_gain

        output_peak = float(np.max(np.abs(audio)))

        output_rms = float(
            np.sqrt(np.mean(np.square(audio, dtype=np.float64)))
        )

        with self._control_lock:
            self._audio_metrics = {
                "input_peak": input_peak,
                "output_peak": output_peak,
                "input_rms": input_rms,
                "output_rms": output_rms,
                "limiter_gain": self._limiter_gain
            }

    def get_audio_metrics(self):
        with self._control_lock:
            return self._audio_metrics.copy()

    # ==========================================
    # SET CROSSFADER
    # ==========================================

    def set_crossfader(self, value, duration=0.0):

        value = float(value)
        duration = float(duration)

        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                "Crossfader must be between 0 and 1."
            )

        if not np.isfinite(duration) or duration < 0:
            raise ValueError(
                "Duration must be non-negative."
            )

        if value > 0:
            self.start_deck(1)

        if value < 1:
            self.start_deck(0)

        with self._control_lock:

            self._ramp_start = self._crossfader
            self._ramp_target = value

            self._ramp_total_frames = int(
                duration * self.sample_rate
            )

            self._ramp_progress = 0

            if duration == 0:
                self._crossfader = value

    # ==========================================
    # SMOOTH CROSSFADE
    # ==========================================

    def smooth_crossfade(self, target=1.0, duration=10.0):

        self.set_crossfader(
            target,
            duration
        )

    # ==========================================
    # SET DECK GAIN
    # ==========================================

    def set_gain(self, deck_index, gain):

        if deck_index not in (0, 1):
            raise ValueError("Invalid deck index.")

        gain = float(gain)

        if not np.isfinite(gain) or not 0.0 <= gain <= 2.0:
            raise ValueError("Gain must be between 0 and 2.")

        with self._control_lock:
            self._trim_gains[deck_index] = gain

    # ==========================================
    # AUDIO CALLBACK
    # ==========================================


    def _audio_callback(
        self,
        outdata,
        frames,
        time_info,
        status
    ):

        outdata.fill(0)

        if not self._active:
            raise sd.CallbackStop

        self._trigger_scheduled_transition()

        gain_a, gain_b = self._get_gain_curves(frames)

        gains = [gain_a, gain_b]

        with self._control_lock:

            decks = list(self._decks)
            positions = list(self._positions)
            started = list(self._deck_started)
            active = list(self._deck_active)

            eq_gains = [
                self._eq_gains[0].copy(),
                self._eq_gains[1].copy()
            ]

        for index in range(2):

            if not started[index] or not active[index]:
                continue

            deck = decks[index]

            if deck is None:
                continue

            position = positions[index]

            available = len(deck) - position

            if available <= 0:

                with self._control_lock:
                    self._deck_active[index] = False

                continue

            count = min(frames, available)

            # Extract audio chunk.
            deck_chunk = deck[position:position + count]

            # Apply independent EQ to this deck.
            raw_peak = float(np.max(np.abs(deck_chunk)))

            processed_chunk = self._eq_processors[index].process(
                deck_chunk,
                low_db=eq_gains[index]["low"],
                mid_db=eq_gains[index]["mid"],
                high_db=eq_gains[index]["high"]
            )

            processed_peak = float(np.max(np.abs(processed_chunk)))

            if raw_peak == 0 or processed_peak == 0:
                print(
                    f"\nAUDIO DEBUG | Deck {index + 1} | "
                    f"Raw Peak: {raw_peak:.6f} | "
                    f"Processed Peak: {processed_peak:.6f} | "
                    f"Trim: {self._trim_gains[index]:.4f} | "
                    f"Crossfade Gain: {gains[index][-1]:.4f}"
                )

            # Apply crossfade and trim gains.
            outdata[:count] += (
                processed_chunk *
                gains[index][:count, np.newaxis]
            )

            new_position = position + count

            with self._control_lock:

                self._positions[index] = new_position

                if new_position >= len(deck):
                    self._deck_active[index] = False

        # Check scheduled transition.
        self._trigger_scheduled_transition()

        with self._control_lock:

            remaining_active = any(
                self._deck_active[i] and self._deck_started[i]
                for i in range(2)
            )

            if not remaining_active:
                self._active = False

        if not remaining_active:

            self._finished.set()
            raise sd.CallbackStop

        # Measure input audio before limiter.
        input_peak = float(np.max(np.abs(outdata)))
        input_rms = float(np.sqrt(np.mean(outdata ** 2))) 
        # Apply limiter after mixing.
        # Apply limiter after mixing.
        self._apply_limiter(outdata)

        # Measure output audio after limiter.
        output_peak = float(np.max(np.abs(outdata)))
        output_rms = float(np.sqrt(np.mean(outdata ** 2)))

        # Update audio metrics.
        with self._control_lock:
            self._audio_metrics.update({
                "input_peak": input_peak,
                "output_peak": output_peak,
                "input_rms": input_rms,
                "output_rms": output_rms
            })


    # ==========================================
    # POSITIONS
    # ==========================================

    def get_positions(self):

        with self._control_lock:

            return [
                self._positions[i] / self.sample_rate
                for i in range(2)
            ]
        ##################################################
    def set_eq(self, deck_index, low_db=0.0, mid_db=0.0, high_db=0.0):

        if deck_index not in (0, 1):
            raise ValueError("Invalid deck index.")

        values = [low_db, mid_db, high_db]

        for value in values:
            if not np.isfinite(value) or not -12 <= value <= 12:
                raise ValueError("EQ gain must be between -12 and +12 dB.")

        with self._control_lock:
            self._eq_gains[deck_index] = {
                "low": float(low_db),
                "mid": float(mid_db),
                "high": float(high_db)
            }
    # ==========================================
    # STATUS
    # ==========================================

    def is_playing(self):

        with self._control_lock:
            return self._active

    @property
    def active(self):
        return self.is_playing()

    def wait(self, timeout=None):
        return self._finished.wait(timeout)

    # ==========================================
    # STOP
    # ==========================================

    def stop(self):

        with self._control_lock:

            self._stopping = True
            self._active = False

            stream = self._stream
            self._stream = None

        if stream is not None:

            try:

                if stream.active:
                    stream.stop()

            except Exception:
                pass

            try:
                stream.close()

            except Exception:
                pass

        with self._control_lock:

            self._decks = [None, None]
            self._crossfade_start_at_sample = None
            self._positions = [0, 0]

            self._deck_started = [False, False]
            self._deck_active = [False, False]

            self._crossfader = 0.0

            self._ramp_start = 0.0
            self._ramp_target = 0.0
            self._ramp_total_frames = 0
            self._ramp_progress = 0

            self._transition_at_sample = None
            self._transition_duration = 0.0
            self._transition_triggered = False

            self._finished.set()
            self._stopping = False
