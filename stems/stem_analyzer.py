
from pathlib import Path

import numpy as np
import soundfile as sf


class StemAnalyzer:
    def __init__(self, window_seconds=4.0):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.window_seconds = window_seconds

    def _load_audio(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Stem not found: {file_path}"
            )

        audio, sample_rate = sf.read(
            file_path,
            dtype="float32",
            always_2d=True
        )

        # Convert stereo to mono.
        audio = np.mean(audio, axis=1)

        return audio, sample_rate

    def _get_rms(self, audio):
        if len(audio) == 0:
            return 0.0

        return float(
            np.sqrt(np.mean(np.square(audio)))
        )

    def _get_spectral_features(self, audio, sample_rate):
        if len(audio) == 0:
            return 0.0, 0.0

        spectrum = np.abs(
            np.fft.rfft(audio)
        )

        frequencies = np.fft.rfftfreq(
            len(audio),
            d=1.0 / sample_rate
        )

        total_energy = np.sum(spectrum ** 2)

        if total_energy <= 1e-12:
            return 0.0, 0.0

        # Spectral centroid.
        centroid = np.sum(
            frequencies * spectrum
        ) / (np.sum(spectrum) + 1e-12)

        # Energy below 150 Hz.
        low_frequency_energy = np.sum(
            spectrum[frequencies < 150] ** 2
        )

        bass_ratio = low_frequency_energy / (
            total_energy + 1e-12
        )

        return float(centroid), float(bass_ratio)

    def _get_transient_activity(self, audio):
        if len(audio) < 1024:
            return 0.0

        frame_size = 1024
        hop_size = 512

        frame_rms = []

        for start in range(
            0,
            len(audio) - frame_size + 1,
            hop_size
        ):
            frame = audio[start:start + frame_size]

            frame_rms.append(
                self._get_rms(frame)
            )

        frame_rms = np.array(frame_rms)

        if len(frame_rms) < 2:
            return 0.0

        positive_changes = np.maximum(
            np.diff(frame_rms),
            0
        )

        return float(np.mean(positive_changes))

    def _analyze(self, audio, sample_rate, stem_name):
        window_size = int(
            self.window_seconds * sample_rate
        )

        duration = len(audio) / sample_rate

        segments = []

        for start in range(0, len(audio), window_size):
            end = min(
                start + window_size,
                len(audio)
            )

            chunk = audio[start:end]

            if len(chunk) == 0:
                continue

            rms = self._get_rms(chunk)

            centroid, bass_ratio = (
                self._get_spectral_features(
                    chunk,
                    sample_rate
                )
            )

            transient_activity = (
                self._get_transient_activity(chunk)
            )

            segment = {
                "start": start / sample_rate,
                "end": end / sample_rate,
                "energy": rms
            }

            if stem_name == "vocals":
                segment["vocal_activity"] = self._get_vocal_activity(
                    chunk,
                    sample_rate
                )

            elif stem_name == "drums":
                segment["transient_activity"] = (
                    transient_activity
                )

            elif stem_name == "bass":
                segment["low_frequency_ratio"] = (
                    bass_ratio
                )

            elif stem_name == "other":
                segment["brightness"] = centroid

            segments.append(segment)

        # Normalize energy within this stem.
        max_energy = max(
            (segment["energy"] for segment in segments),
            default=0.0
        )

        for segment in segments:
            if max_energy > 1e-12:
                normalized = (
                    segment["energy"] / max_energy
                )
            else:
                normalized = 0.0

            segment["normalized_energy"] = float(
                normalized
            )
########################
        if stem_name == "drums":
            max_transient = max(
                (
                    segment["transient_activity"]
                    for segment in segments
                ),
                default=0.0
            )

            for segment in segments:
                if max_transient > 1e-12:
                    segment["normalized_transient_activity"] = (
                        segment["transient_activity"] /
                        max_transient
                    )
                else:
                    segment["normalized_transient_activity"] = 0.0

        elif stem_name == "other":
            max_brightness = max(
                (
                    segment["brightness"]
                    for segment in segments
                ),
                default=0.0
            )

            for segment in segments:
                if max_brightness > 1e-12:
                    segment["normalized_brightness"] = (
                        segment["brightness"] /
                        max_brightness
                    )
                else:
                    segment["normalized_brightness"] = 0.0

        # Normalize vocal activity within this track.
        if stem_name == "vocals":
            max_activity = max(
                (
                    segment["vocal_activity"]
                    for segment in segments
                ),
                default=0.0
            )

            for segment in segments:
                if max_activity > 1e-12:
                    segment["vocal_activity"] = float(
                        segment["vocal_activity"] /
                        max_activity
                    )
                else:
                    segment["vocal_activity"] = 0.0

        return {
            "duration": duration,
            "sample_rate": sample_rate,
            "window_seconds": self.window_seconds,
            "segments": segments
        }

    def analyze_vocals(self, file_path):
        audio, sr = self._load_audio(file_path)
        return self._analyze(audio, sr, "vocals")

    def analyze_drums(self, file_path):
        audio, sr = self._load_audio(file_path)
        return self._analyze(audio, sr, "drums")

    def analyze_bass(self, file_path):
        audio, sr = self._load_audio(file_path)
        return self._analyze(audio, sr, "bass")

    def analyze_other(self, file_path):
        audio, sr = self._load_audio(file_path)
        return self._analyze(audio, sr, "other")

    def analyze_all(self, stems):
        required_stems = [
            "vocals",
            "drums",
            "bass",
            "other"
        ]

        missing = [
            name
            for name in required_stems
            if name not in stems
        ]

        if missing:
            raise ValueError(
                f"Missing stems: {missing}"
            )

        return {
            "vocals": self.analyze_vocals(
                stems["vocals"]
            ),
            "drums": self.analyze_drums(
                stems["drums"]
            ),
            "bass": self.analyze_bass(
                stems["bass"]
            ),
            "other": self.analyze_other(
                stems["other"]
            )
        }
    
    def _get_vocal_activity(self, audio, sample_rate):
        frame_size = int(0.1 * sample_rate)

        frame_energies = []

        for start in range(0, len(audio), frame_size):
            frame = audio[start:start + frame_size]

            if len(frame) == 0:
                continue

            frame_energies.append(self._get_rms(frame))

        if not frame_energies:
            return 0.0

        frame_energies = np.array(frame_energies)

        max_energy = np.max(frame_energies)

        if max_energy <= 1e-8:
            return 0.0

        threshold = max_energy * 0.15

        active_frames = np.sum(
            frame_energies > threshold
        )

        return float(active_frames / len(frame_energies))

