
import numpy as np
from scipy.signal import butter, sosfilt


class EQProcessor:

    def __init__(
        self,
        sample_rate,
        channels=2,
        low_cut=250,
        high_cut=4000
    ):

        if sample_rate <= 0:
            raise ValueError("Invalid sample rate.")

        if not 0 < low_cut < high_cut < sample_rate / 2:
            raise ValueError("Invalid crossover frequencies.")

        self.sample_rate = sample_rate
        self.channels = channels

        # Low-pass filter
        self.low_sos = butter(
            2,
            low_cut,
            btype="lowpass",
            fs=sample_rate,
            output="sos"
        )

        # High-pass filter
        self.high_sos = butter(
            2,
            high_cut,
            btype="highpass",
            fs=sample_rate,
            output="sos"
        )

        self.reset()

    def reset(self):

        self.low_state = np.zeros(
            (len(self.low_sos), 2, self.channels)
        )

        self.high_state = np.zeros(
            (len(self.high_sos), 2, self.channels)
        )

    @staticmethod
    def _db_to_gain(db):

        return 10 ** (db / 20.0)

    def process(
        self,
        audio,
        low_db=0.0,
        mid_db=0.0,
        high_db=0.0
    ):

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 2 or audio.shape[1] != self.channels:
            raise ValueError("Invalid audio shape.")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid values.")

        for value in (low_db, mid_db, high_db):

            if not np.isfinite(value) or not -12 <= value <= 12:
                raise ValueError("EQ gain must be between -12 and +12 dB.")

        # Separate frequency bands.
        low, self.low_state = sosfilt(
            self.low_sos,
            audio,
            axis=0,
            zi=self.low_state
        )

        high, self.high_state = sosfilt(
            self.high_sos,
            audio,
            axis=0,
            zi=self.high_state
        )

        # Residual middle band.
        mid = audio - low - high

        # Apply individual EQ gains.
        output = (
            low * self._db_to_gain(low_db)
            + mid * self._db_to_gain(mid_db)
            + high * self._db_to_gain(high_db)
        )

        return np.ascontiguousarray(output, dtype=np.float32)
