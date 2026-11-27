
class TransitionEngine:

    def __init__(self, mixer, selector):
        self.mixer = mixer
        self.selector = selector
        self.last_transition = None

    def select_transition(self, **analysis_data):
        best, candidates, total = self.selector.select(
            **analysis_data
        )

        if best is None:
            raise RuntimeError(
                f"No valid transition candidate found. "
                f"Total combinations: {total}"
            )

        return {
            "best_candidate": best,
            "candidates": candidates,
            "total_combinations": total,
        }

    @staticmethod
    def build_transition_plan(candidate, bpm_a, bpm_b):

        if bpm_a <= 0 or bpm_b <= 0:
            raise ValueError("BPM values must be positive.")

        required_keys = (
            "source_time_a",
            "source_time_b",
            "crossfade_duration"
        )

        for key in required_keys:
            if key not in candidate:
                raise ValueError(f"Candidate is missing: {key}")

        transition_at = float(candidate["source_time_a"])
        source_time_b = float(candidate["source_time_b"])
        crossfade_duration = float(candidate["crossfade_duration"])

        if min(transition_at, source_time_b) < 0:
            raise ValueError("Invalid transition timing.")

        if crossfade_duration <= 0:
            raise ValueError("Crossfade duration must be positive.")

        bpm_ratio = bpm_b / bpm_a
        tempo_factor_b = bpm_a / bpm_b

        processed_time_b = source_time_b / tempo_factor_b

        crossfade_start_at = transition_at - crossfade_duration
        start_offset_b = processed_time_b - crossfade_duration

        if crossfade_start_at < 0:
            raise ValueError("Crossfade starts before Track A begins.")

        if start_offset_b < 0:
            raise ValueError(
                "Track B does not have enough audio before its selected entry."
            )

        return {
            "transition_at": transition_at,
            "crossfade_start_at": crossfade_start_at,
            "start_offset_b": start_offset_b,
            "processed_time_b": processed_time_b,
            "crossfade_duration": crossfade_duration,
            "tempo_factor_b": tempo_factor_b,
            "bpm_ratio": bpm_ratio
        }

    def execute_transition(
        self,
        audio_a,
        sr_a,
        audio_b,
        sr_b,
        candidate,
        bpm_a,
        bpm_b,
        start_offset_a=0.0
    ):

        plan = self.build_transition_plan(
            candidate=candidate,
            bpm_a=bpm_a,
            bpm_b=bpm_b
        )

        requested_start_a = float(start_offset_a)

        if requested_start_a < 0:
            raise ValueError("Track A start offset cannot be negative.")

        # Track A must be ready before the crossfade begins.
        effective_start_a = min(
            requested_start_a,
            plan["crossfade_start_at"]
        )

        print("\n========== TRANSITION PLAN ==========")
        print(f"Track A starts: {effective_start_a:.2f}s")
        print(f"Track B starts: {plan['start_offset_b']:.2f}s")
        print(f"Crossfade starts: {plan['crossfade_start_at']:.2f}s")
        print(f"Transition point: {plan['transition_at']:.2f}s")
        print(f"Crossfade duration: {plan['crossfade_duration']:.2f}s")
        print(f"Track B tempo factor: {plan['tempo_factor_b']:.4f}")
        print("=====================================\n")

        self.mixer.play(
            audio_a=audio_a,
            sr_a=sr_a,
            audio_b=audio_b,
            sr_b=sr_b,

            ratio_a=1.0,
            ratio_b=plan["tempo_factor_b"],

            start_offset_a=effective_start_a,
            start_offset_b=plan["start_offset_b"],

            transition_at=plan["transition_at"],
            crossfade_start_at=plan["crossfade_start_at"],
            crossfade_duration=plan["crossfade_duration"]
        )

        self.last_transition = plan

        return plan

    def execute_best(
        self,
        audio_a,
        sr_a,
        audio_b,
        sr_b,
        selection_result,
        bpm_a,
        bpm_b,
        start_offset_a=0.0
    ):

        candidate = selection_result.get("best_candidate")

        if candidate is None:
            raise RuntimeError("No best candidate available.")

        return self.execute_transition(
            audio_a=audio_a,
            sr_a=sr_a,
            audio_b=audio_b,
            sr_b=sr_b,
            candidate=candidate,
            bpm_a=bpm_a,
            bpm_b=bpm_b,
            start_offset_a=start_offset_a
        )

    def stop(self):

        self.mixer.stop()
        self.last_transition = None
