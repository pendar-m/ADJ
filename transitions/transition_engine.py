import numpy as np


class TransitionEngine:

    def __init__(
        self,
        top_k=10,
        energy_weight=0.25,
        trend_weight=0.20,
        section_weight=0.15,
        phrase_weight=0.15,
        bpm_weight=0.15,
        drop_weight=0.10,
        trend_window=8.0,
        trend_threshold=0.08,
        max_bpm_difference=8.0,
        drop_window=8.0,
        crossfade_min=4.0,
        crossfade_max=16.0
    ):

        weights = [
            energy_weight,
            trend_weight,
            section_weight,
            phrase_weight,
            bpm_weight,
            drop_weight
        ]

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if any(w < 0 for w in weights):
            raise ValueError("Weights cannot be negative.")

        if not np.isclose(sum(weights), 1.0):
            raise ValueError("Weights must add up to 1.0.")

        if max_bpm_difference <= 0:
            raise ValueError("max_bpm_difference must be positive.")

        if crossfade_min <= 0 or crossfade_max < crossfade_min:
            raise ValueError("Invalid crossfade duration range.")

        self.top_k = top_k

        self.weights = {
            "energy": energy_weight,
            "trend": trend_weight,
            "section": section_weight,
            "phrase": phrase_weight,
            "bpm": bpm_weight,
            "drop": drop_weight
        }

        self.trend_window = trend_window
        self.trend_threshold = trend_threshold
        self.max_bpm_difference = max_bpm_difference
        self.drop_window = drop_window

        self.crossfade_min = crossfade_min
        self.crossfade_max = crossfade_max

    # --------------------------------------------------
    # ENERGY
    # --------------------------------------------------

    @staticmethod
    def _get_energy(structure, timestamp):

        for segment in structure["segments"]:

            if segment["start"] <= timestamp < segment["end"]:
                return float(segment["normalized_energy"])

        return None

    @staticmethod
    def _mean_energy(segments, start, end):

        weighted_sum = 0.0
        total_duration = 0.0

        for segment in segments:

            overlap_start = max(start, segment["start"])
            overlap_end = min(end, segment["end"])

            overlap = overlap_end - overlap_start

            if overlap > 0:

                weighted_sum += (
                    segment["normalized_energy"] * overlap
                )

                total_duration += overlap

        if total_duration == 0:
            return None

        return weighted_sum / total_duration

    def _get_energy_trend(self, structure, timestamp):

        segments = structure["segments"]

        before = self._mean_energy(
            segments,
            timestamp - self.trend_window,
            timestamp
        )

        after = self._mean_energy(
            segments,
            timestamp,
            timestamp + self.trend_window
        )

        if before is None or after is None:
            return "UNKNOWN"

        change = after - before

        if change >= self.trend_threshold:
            return "RISING"

        if change <= -self.trend_threshold:
            return "FALLING"

        return "STABLE"

    @staticmethod
    def _trend_penalty(trend_a, trend_b):

        penalties = {
            ("FALLING", "RISING"): 0.0,
            ("STABLE", "RISING"): 0.1,
            ("FALLING", "STABLE"): 0.2,
            ("STABLE", "STABLE"): 0.25,
            ("RISING", "RISING"): 0.35,
            ("FALLING", "FALLING"): 0.65,
            ("RISING", "STABLE"): 0.70,
            ("STABLE", "FALLING"): 0.70,
            ("RISING", "FALLING"): 1.0
        }

        return penalties.get((trend_a, trend_b), 0.5)

    # --------------------------------------------------
    # SECTION
    # --------------------------------------------------

    @staticmethod
    def _section_distance(timestamp, boundaries):

        if not boundaries:
            return None

        return min(
            abs(timestamp - boundary)
            for boundary in boundaries
        )

    @staticmethod
    def _section_penalty(distance_a, distance_b):

        distances = [
            d for d in [distance_a, distance_b]
            if d is not None
        ]

        if not distances:
            return 0.5

        return min(np.mean(distances) / 8.0, 1.0)

    # --------------------------------------------------
    # PHRASE
    # --------------------------------------------------

    @staticmethod
    def _phrase_penalty(time_a, time_b, phrases_a, phrases_b):

        boundaries_a = np.asarray(
            phrases_a["boundaries"],
            dtype=np.float64
        )

        boundaries_b = np.asarray(
            phrases_b["boundaries"],
            dtype=np.float64
        )

        if len(boundaries_a) == 0 or len(boundaries_b) == 0:
            return 0.5

        distance_a = np.min(np.abs(boundaries_a - time_a))
        distance_b = np.min(np.abs(boundaries_b - time_b))

        average_distance = (distance_a + distance_b) / 2.0

        return min(average_distance / 4.0, 1.0)

    # --------------------------------------------------
    # BPM
    # --------------------------------------------------

    def _bpm_penalty(self, bpm_a, bpm_b):

        difference = abs(bpm_a - bpm_b)

        return min(
            difference / self.max_bpm_difference,
            1.0
        )

    # --------------------------------------------------
    # DROP RISK
    # --------------------------------------------------

    def _drop_risk(self, structure, timestamp):

        segments = structure["segments"]

        before = self._mean_energy(
            segments,
            timestamp - self.drop_window,
            timestamp
        )

        after = self._mean_energy(
            segments,
            timestamp,
            timestamp + self.drop_window
        )

        if before is None or after is None:
            return 0.5

        energy_change = after - before

        # Large sudden energy increase is treated as a potential drop.
        return min(max(energy_change, 0.0) / 0.5, 1.0)

    # --------------------------------------------------
    # CROSSFADE
    # --------------------------------------------------

    def _crossfade_duration(self, energy_difference, bpm_difference):

        energy_factor = min(energy_difference, 1.0)

        bpm_factor = min(
            bpm_difference / self.max_bpm_difference,
            1.0
        )

        penalty = (energy_factor + bpm_factor) / 2.0

        duration = (
            self.crossfade_max
            - penalty * (
                self.crossfade_max - self.crossfade_min
            )
        )

        return round(duration, 2)

    # --------------------------------------------------
    # MAIN SELECTOR
    # --------------------------------------------------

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
        bpm_b
    ):

        if ratio_b <= 0:
            raise ValueError("ratio_b must be positive.")

        if bpm_a <= 0 or bpm_b <= 0:
            raise ValueError("BPM values must be positive.")

        candidates = []

        boundaries_a = phrases_a["boundaries"]
        boundaries_b = phrases_b["boundaries"]

        for time_a in boundaries_a:

            source_time_a = cue_a + time_a

            energy_a = self._get_energy(
                structure_a,
                source_time_a
            )

            if energy_a is None:
                continue

            trend_a = self._get_energy_trend(
                structure_a,
                source_time_a
            )

            section_distance_a = self._section_distance(
                source_time_a,
                sections_a["boundaries"]
            )

            drop_a = self._drop_risk(
                structure_a,
                source_time_a
            )

            for time_b in boundaries_b:

                source_time_b = cue_b + (time_b * ratio_b)

                energy_b = self._get_energy(
                    structure_b,
                    source_time_b
                )

                if energy_b is None:
                    continue

                trend_b = self._get_energy_trend(
                    structure_b,
                    source_time_b
                )

                section_distance_b = self._section_distance(
                    source_time_b,
                    sections_b["boundaries"]
                )

                drop_b = self._drop_risk(
                    structure_b,
                    source_time_b
                )

                energy_difference = abs(
                    energy_a - energy_b
                )

                trend_penalty = self._trend_penalty(
                    trend_a,
                    trend_b
                )

                section_penalty = self._section_penalty(
                    section_distance_a,
                    section_distance_b
                )

                phrase_penalty = self._phrase_penalty(
                    time_a,
                    time_b,
                    phrases_a,
                    phrases_b
                )

                bpm_penalty = self._bpm_penalty(
                    bpm_a,
                    bpm_b
                )

                drop_penalty = max(drop_a, drop_b)

                score = (
                    self.weights["energy"] * energy_difference
                    + self.weights["trend"] * trend_penalty
                    + self.weights["section"] * section_penalty
                    + self.weights["phrase"] * phrase_penalty
                    + self.weights["bpm"] * bpm_penalty
                    + self.weights["drop"] * drop_penalty
                )

                crossfade_duration = self._crossfade_duration(
                    energy_difference,
                    abs(bpm_a - bpm_b)
                )

                candidates.append({

                    "track_a_time": float(time_a),
                    "track_b_time": float(time_b),

                    "source_time_a": float(source_time_a),
                    "source_time_b": float(source_time_b),

                    "energy_a": round(energy_a, 3),
                    "energy_b": round(energy_b, 3),

                    "trend_a": trend_a,
                    "trend_b": trend_b,

                    "energy_penalty": round(
                        energy_difference, 3
                    ),

                    "trend_penalty": round(
                        trend_penalty, 3
                    ),

                    "section_penalty": round(
                        section_penalty, 3
                    ),

                    "phrase_penalty": round(
                        phrase_penalty, 3
                    ),

                    "bpm_penalty": round(
                        bpm_penalty, 3
                    ),

                    "drop_risk_a": round(drop_a, 3),
                    "drop_risk_b": round(drop_b, 3),

                    "crossfade_duration": crossfade_duration,

                    "score": round(score, 4)
                })

        candidates.sort(
            key=lambda item: item["score"]
        )

        return {
            "best_candidate": (
                candidates[0] if candidates else None
            ),

            "candidates": candidates[:self.top_k],

            "total_combinations": len(candidates)
        }