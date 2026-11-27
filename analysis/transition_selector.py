
import numpy as np

from .energy_analyzer import EnergyAnalyzer


class TransitionCandidateSelector:
    def __init__(
        self,
        top_k=10,
        energy_weight=0.25,
        trend_weight=0.25,
        section_weight=0.15,
        stem_weight=0.15,
        vocal_weight=0.20,
        trend_window=8.0,
        trend_threshold=0.08,
        vocal_sample_interval=1.0,
    ):
        self.top_k = top_k

        self.energy_weight = energy_weight
        self.trend_weight = trend_weight
        self.section_weight = section_weight
        self.stem_weight = stem_weight
        self.vocal_weight = vocal_weight

        self.trend_window = trend_window
        self.trend_threshold = trend_threshold
        self.vocal_sample_interval = vocal_sample_interval

        self.energy_analyzer = EnergyAnalyzer()

    def _get_segment(self, structure, timestamp):
        for segment in structure.get("segments", []):
            if segment["start"] <= timestamp < segment["end"]:
                return segment
        return None

    def _get_energy(self, structure, timestamp):
        segment = self._get_segment(structure, timestamp)

        if segment is None:
            return 0.0

        return float(segment.get("normalized_energy", 0.0))

    def _get_section_distance(self, timestamp, boundaries):
        if not boundaries:
            return 0.0

        valid_boundaries = []

        for boundary in boundaries:
            if isinstance(boundary, dict):
                boundary = (
                    boundary.get("time")
                    or boundary.get("timestamp")
                    or boundary.get("start")
                )

            try:
                boundary = float(boundary)
            except (TypeError, ValueError):
                continue

            if np.isfinite(boundary):
                valid_boundaries.append(boundary)

        if not valid_boundaries:
            return 0.0

        return min(
            abs(float(timestamp) - boundary)
            for boundary in valid_boundaries
        )

    def _get_energy_trend(self, structure, timestamp):
        segments = structure.get("segments", [])

        if not segments:
            return 0.0

        start_time = timestamp - self.trend_window
        end_time = timestamp

        values = [
            segment["normalized_energy"]
            for segment in segments
            if segment["start"] < end_time
            and segment["end"] > start_time
        ]

        if len(values) < 2:
            return 0.0

        return float(values[-1] - values[0])

    def _trend_penalty(self, trend_a, trend_b):
        difference = trend_a - trend_b

        if abs(difference) < self.trend_threshold:
            return 0.0

        return min(abs(difference), 1.0)

    def _select_crossfade_duration(
        self,
        energy_difference,
        trend_penalty,
        bpm,
        beats_per_phrase,
    ):
        if energy_difference <= 0.10 and trend_penalty <= 0.25:
            phrase_count = 4

        elif energy_difference <= 0.20 and trend_penalty < 0.65:
            phrase_count = 2

        else:
            phrase_count = 1

        duration = (
            beats_per_phrase
            * phrase_count
            * 60.0
            / bpm
        )

        return duration, phrase_count

    def _section_penalty(self, timestamp, boundaries):
        distance = self._get_section_distance(
            timestamp,
            boundaries,
        )

        return min(distance / 8.0, 1.0)

    def _get_stem_segment(self, stems, stem_name, timestamp):
        if not stems:
            return None

        stem_data = stems.get(stem_name)

        if not stem_data:
            return None

        for segment in stem_data.get("segments", []):
            if segment["start"] <= timestamp < segment["end"]:
                return segment

        return None

    def _get_stem_features(self, stems, timestamp):
        if not stems:
            return {
                "vocal_activity": 0.0,
                "drum_activity": 0.0,
                "bass_activity": 0.0,
                "brightness": 0.0,
            }

        vocals = self._get_stem_segment(
            stems, "vocals", timestamp
        )

        drums = self._get_stem_segment(
            stems, "drums", timestamp
        )

        bass = self._get_stem_segment(
            stems, "bass", timestamp
        )

        other = self._get_stem_segment(
            stems, "other", timestamp
        )

        return {
            "vocal_activity": (
                vocals.get("vocal_activity", 0.0)
                if vocals else 0.0
            ),

            "drum_activity": (
                drums.get("normalized_transient_activity", 0.0)
                if drums else 0.0
            ),

            "bass_activity": (
                bass.get("normalized_energy", 0.0)
                * bass.get("low_frequency_ratio", 0.0)
                if bass else 0.0
            ),

            "brightness": (
                other.get("normalized_brightness", 0.0)
                if other else 0.0
            ),
        }

    def _calculate_stem_penalties(
        self,
        features_a,
        features_b,
    ):
        drum_penalty = abs(
            features_a["drum_activity"]
            - features_b["drum_activity"]
        )

        bass_penalty = min(
            features_a["bass_activity"],
            features_b["bass_activity"],
        )

        brightness_penalty = abs(
            features_a["brightness"]
            - features_b["brightness"]
        )

        stem_penalty = (
            0.35 * drum_penalty
            + 0.45 * bass_penalty
            + 0.20 * brightness_penalty
        )

        return min(stem_penalty, 1.0)

    def _calculate_vocal_overlap(
        self,
        stems_a,
        stems_b,
        source_time_a,
        source_time_b,
        crossfade_duration,
        ratio_b,
    ):
        if not stems_a or not stems_b:
            return 0.0

        sample_count = max(
            2,
            int(
                crossfade_duration
                / self.vocal_sample_interval
            ),
        )

        elapsed_times = np.linspace(
            0.0,
            crossfade_duration,
            sample_count,
        )

        penalties = []

        for elapsed in elapsed_times:
            time_a = (
                source_time_a
                - crossfade_duration
                + elapsed
            )

            time_b = (
                source_time_b
                - crossfade_duration / ratio_b
                + elapsed / ratio_b
            )

            features_a = self._get_stem_features(
                stems_a,
                time_a,
            )

            features_b = self._get_stem_features(
                stems_b,
                time_b,
            )

            vocal_a = features_a["vocal_activity"]
            vocal_b = features_b["vocal_activity"]

            overlap = min(vocal_a, vocal_b)

            penalties.append(overlap)

        return float(np.mean(penalties))

    def select(
        self,
        phrases_a,
        phrases_b,
        structure_a,
        structure_b,
        sections_a,
        sections_b,
        cue_a,
        cue_b,
        ratio_b,
        bpm_a,
        duration_a,
        duration_b,
        beats_per_phrase=16,
        stems_a=None,
        stems_b=None,
    ):
        candidates = []
        total_combinations = 0

        if ratio_b <= 0 or bpm_a <= 0:
            raise ValueError("BPM ratio and BPM must be positive.")

        processed_duration_b = duration_b * ratio_b
        def extract_times(phrases):
            if isinstance(phrases, dict):
                phrases = phrases.get("boundaries", [])

            result = []

            for phrase in phrases:
                if isinstance(phrase, (int, float, np.number)):
                    result.append(float(phrase))

                elif isinstance(phrase, dict):
                    value = (
                        phrase.get("start")
                        or phrase.get("time")
                        or phrase.get("timestamp")
                    )

                    if value is not None:
                        result.append(float(value))

            return result


        phrases_a = extract_times(phrases_a)
        phrases_b = extract_times(phrases_b)
        for source_time_a in phrases_a:
            if source_time_a < cue_a:
                continue

            for source_time_b in phrases_b:
                if source_time_b < cue_b:
                    continue

                total_combinations += 1

                processed_time_b = source_time_b * ratio_b

                energy_a = self._get_energy(
                    structure_a,
                    source_time_a,
                )

                energy_b = self._get_energy(
                    structure_b,
                    source_time_b,
                )

                energy_difference = abs(
                    energy_a - energy_b
                )

                trend_a = self._get_energy_trend(
                    structure_a,
                    source_time_a,
                )

                trend_b = self._get_energy_trend(
                    structure_b,
                    source_time_b,
                )

                trend_penalty = self._trend_penalty(
                    trend_a,
                    trend_b,
                )

                crossfade_duration, phrase_count = (
                    self._select_crossfade_duration(
                        energy_difference,
                        trend_penalty,
                        bpm_a,
                        beats_per_phrase,
                    )
                )

                # Candidate timestamps represent the END
                # of the crossfade.

                start_a = (
                    source_time_a - crossfade_duration
                )

                start_b = (
                    source_time_b
                    - crossfade_duration / ratio_b
                )

                if start_a < 0:
                    continue

                if source_time_a > duration_a:
                    continue

                if start_b < 0:
                    continue

                if source_time_b > duration_b:
                    continue

                if source_time_a < cue_a:
                    continue

                if source_time_b < cue_b:
                    continue

                section_penalty_a = self._section_penalty(
                    source_time_a,
                    sections_a,
                )

                section_penalty_b = self._section_penalty(
                    source_time_b,
                    sections_b,
                )

                section_penalty = (
                    section_penalty_a
                    + section_penalty_b
                ) / 2.0

                features_a = self._get_stem_features(
                    stems_a,
                    source_time_a,
                )

                features_b = self._get_stem_features(
                    stems_b,
                    source_time_b,
                )

                stem_penalty = self._calculate_stem_penalties(
                    features_a,
                    features_b,
                )

                vocal_penalty = self._calculate_vocal_overlap(
                    stems_a,
                    stems_b,
                    source_time_a,
                    source_time_b,
                    crossfade_duration,
                    ratio_b,
                )

                score = (
                    self.energy_weight * energy_difference
                    + self.trend_weight * trend_penalty
                    + self.section_weight * section_penalty
                    + self.stem_weight * stem_penalty
                    + self.vocal_weight * vocal_penalty
                )

                candidates.append({
                    "source_time_a": float(source_time_a),
                    "source_time_b": float(source_time_b),

                    "processed_time_b": float(
                        processed_time_b
                    ),

                    "crossfade_start_a": float(start_a),
                    "crossfade_start_b": float(start_b),

                    "crossfade_duration": float(
                        crossfade_duration
                    ),

                    "crossfade_phrases": phrase_count,

                    "energy_penalty": float(
                        energy_difference
                    ),

                    "trend_penalty": float(
                        trend_penalty
                    ),

                    "section_penalty": float(
                        section_penalty
                    ),

                    "stem_penalty": float(
                        stem_penalty
                    ),

                    "vocal_penalty": float(
                        vocal_penalty
                    ),

                    "score": float(score),
                })

        candidates.sort(
            key=lambda candidate: candidate["score"]
        )

        best_candidate = (
            candidates[0]
            if candidates
            else None
        )

        return (
            best_candidate,
            candidates[:self.top_k],
            total_combinations,
        )
