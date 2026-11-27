# import time
# import numpy as np
# from audio.audio_loader import load_audio
# from audio.audio_mixer import DualDeckMixer

# from analysis.bpm_detector import detect_bpm
# from analysis.beat_matcher import BeatMatcher
# from analysis.beat_aligner import BeatAligner
# from analysis.beat_verifier import BeatVerifier
# from analysis.phrase_detector import PhraseDetector
# from analysis.structure_analyzer import StructureAnalyzer
# from analysis.section_detector import SectionDetector
# from analysis.transition_selector import TransitionCandidateSelector


# TRACK_A_PATH = "Calvin Harris - Summer.mp3"
# TRACK_B_PATH = "Calvin Harris - Feel So Close (Radio Edit).mp3"

# CROSSFADE_DURATION = 8.0


# def analyze_track(name, audio, sample_rate):
#     result = detect_bpm(audio, sample_rate)

#     bpm = result["bpm"]
#     beat_times = np.asarray(
#         result["beat_times"],
#         dtype=np.float64
#     )

#     if len(beat_times) < 2:
#         raise ValueError(f"{name}: Not enough beats detected.")

#     intervals = np.diff(beat_times)
#     median_interval = np.median(intervals)
#     expected_interval = 60.0 / bpm

#     # Reconstruct potentially missed beats.
#     if expected_interval * 1.5 < median_interval < expected_interval * 2.5:
#         reconstructed = []

#         for i in range(len(beat_times) - 1):
#             reconstructed.append(beat_times[i])

#             midpoint = (
#                 beat_times[i] + beat_times[i + 1]
#             ) / 2.0

#             reconstructed.append(midpoint)

#         reconstructed.append(beat_times[-1])

#         beat_times = np.asarray(
#             reconstructed,
#             dtype=np.float64
#         )

#         print(f"{name}: Missing beats reconstructed.")

#     print(f"\n{name}")
#     print(f"BPM: {bpm}")
#     print(f"Beats detected: {len(beat_times)}")
#     print(f"Median beat interval: {np.median(np.diff(beat_times)):.4f}s")

#     return {
#         "bpm": bpm,
#         "beat_times": beat_times
#     }


# # ==========================================
# # LOAD AUDIO
# # ==========================================

# print("Loading tracks...")

# audio_a, sr_a = load_audio(TRACK_A_PATH)
# audio_b, sr_b = load_audio(TRACK_B_PATH)

# print("Tracks loaded.")


# # ==========================================
# # BPM AND BEAT ANALYSIS
# # ==========================================

# print("\nAnalyzing BPM and beats...")

# track_a = analyze_track("TRACK A", audio_a, sr_a)
# track_b = analyze_track("TRACK B", audio_b, sr_b)

# bpm_a = track_a["bpm"]
# bpm_b = track_b["bpm"]

# beats_a = track_a["beat_times"]
# beats_b = track_b["beat_times"]


# # ==========================================
# # TEMPO MATCHING
# # ==========================================

# print("\nMatching tempos...")

# beat_matcher = BeatMatcher(max_tempo_change=0.10)

# tempo_result = beat_matcher.analyze(
#     source_bpm=bpm_b,
#     target_bpm=bpm_a
# )

# print("Tempo ratio:", tempo_result["tempo_ratio"])
# print("Tempo change:", tempo_result["tempo_change_percent"], "%")
# print("Can match:", tempo_result["can_match"])

# if not tempo_result["can_match"]:
#     raise ValueError("Tracks cannot be tempo matched.")

# ratio_b = tempo_result["tempo_ratio"]


# # ==========================================
# # BEAT ALIGNMENT
# # ==========================================

# print("\nAligning beats...")

# aligner = BeatAligner()

# alignment = aligner.align(
#     beats_a,
#     beats_b
# )

# cue_a = alignment["cue_a"]
# cue_b = alignment["cue_b"]

# print("Track A Cue:", cue_a)
# print("Track B Cue:", cue_b)


# # ==========================================
# # BEAT VERIFICATION
# # ==========================================

# print("\nVerifying beat alignment...")

# verifier = BeatVerifier(tolerance=0.05)

# verification = verifier.verify(
#     beats_a=beats_a,
#     beats_b=beats_b,
#     bpm_a=bpm_a,
#     bpm_b=bpm_b,
#     cue_a=cue_a,
#     cue_b=cue_b,
#     tempo_ratio=ratio_b
# )

# print("Track A Tempo Valid:", verification["tempo_a_valid"])
# print("Track B Tempo Valid:", verification["tempo_b_valid"])
# print("Phase Aligned:", verification["phase_aligned"])
# print(
#     "Phase Difference:",
#     round(verification["phase_difference"], 4),
#     "seconds"
# )


# # ==========================================
# # STRUCTURE ANALYSIS
# # ==========================================

# print("\nAnalyzing track structures...")

# structure_analyzer = StructureAnalyzer(
#     window_seconds=4.0
# )

# structure_a = structure_analyzer.analyze(
#     audio_a,
#     sr_a
# )

# structure_b = structure_analyzer.analyze(
#     audio_b,
#     sr_b
# )

# print("Track A segments:", len(structure_a["segments"]))
# print("Track B segments:", len(structure_b["segments"]))


# # ==========================================
# # SECTION DETECTION
# # ==========================================

# print("\nDetecting sections...")

# section_detector = SectionDetector()

# sections_a = section_detector.detect(structure_a)
# sections_b = section_detector.detect(structure_b)

# print("Track A boundaries:", sections_a["boundaries"])
# print("Track B boundaries:", sections_b["boundaries"])


# # ==========================================
# # PHRASE DETECTION
# # ==========================================

# print("\nDetecting phrases...")

# phrase_detector = PhraseDetector(
#     beats_per_phrase=16
# )

# phrases_a = phrase_detector.detect(
#     beat_times=beats_a,
#     bpm=bpm_a,
#     cue_time=cue_a
# )

# phrases_b = phrase_detector.detect(
#     beat_times=beats_b,
#     bpm=bpm_b,
#     cue_time=cue_b
# )

# print("Track A phrases:", phrases_a["count"])
# print("Track B phrases:", phrases_b["count"])


# # ==========================================
# # TRANSITION SELECTION
# # ==========================================

# print("\nSelecting transition...")

# selector = TransitionCandidateSelector(
#     top_k=10
# )

# selection = selector.select(
#     phrases_a=phrases_a,
#     phrases_b=phrases_b,
#     structure_a=structure_a,
#     structure_b=structure_b,
#     sections_a=sections_a,
#     sections_b=sections_b,
#     cue_a=cue_a,
#     cue_b=cue_b,
#     ratio_b=ratio_b,
#     bpm_a=bpm_a,
#     beats_per_phrase=16
# )

# best = selection["best_candidate"]

# print("Total candidates:", selection["total_combinations"])

# if best is None:
#     raise ValueError("No valid transition candidates found.")

# print("\n========== BEST TRANSITION ==========")

# print("Track A transition:", best["source_time_a"])
# print("Track B entry:", best["source_time_b"])
# print("Track B processed entry:", best["processed_time_b"])

# print("Energy A:", best["energy_a"])
# print("Energy B:", best["energy_b"])

# print("Trend A:", best["trend_a"])
# print("Trend B:", best["trend_b"])

# print("Score:", best["score"])

# print("\n========== TOP CANDIDATES ==========")

# for index, candidate in enumerate(selection["candidates"], start=1):
#     print(
#         f"{index}. "
#         f"A: {candidate['source_time_a']:.2f}s | "
#         f"B: {candidate['source_time_b']:.2f}s | "
#         f"Score: {candidate['score']:.4f}"
#     )
# TEST_MODE = True
# PREVIEW_SECONDS = 10.0

# # ==========================================
# # AUDIO PLAYBACK
# # ==========================================

# TEST_MODE = True
# PREVIEW_SECONDS = 10.0

# print("\nPreparing mixer...")

# mixer = DualDeckMixer(sample_rate=sr_a)
# mixer.set_eq(
#     deck_index=0,
#     low_db=6,
#     mid_db=0,
#     high_db=0
# )

# mixer.set_eq(
#     deck_index=1,
#     low_db=-6,
#     mid_db=0,
#     high_db=0
# )
# try:
#     print("\nStarting playback...")

#     if TEST_MODE:
#         start_offset_a = max(
#             0.0,
#             best["source_time_a"] - PREVIEW_SECONDS
#         )

#         start_offset_b = max(
#             0.0,
#             best["processed_time_b"] - PREVIEW_SECONDS
#         )
#     else:
#         start_offset_a = 0.0
#         start_offset_b = 0.0

#     crossfade_duration = best["crossfade_duration"]

#     print("\n========== PLAYBACK CONFIGURATION ==========")
#     print(f"Track A Start: {start_offset_a:.2f}s")
#     print(f"Track B Start: {start_offset_b:.2f}s")
#     print(f"Transition At: {best['source_time_a']:.2f}s")
#     print(f"Crossfade Bars: {best['crossfade_bars']}")
#     print(f"Crossfade Phrases: {best['crossfade_phrases']}")
#     print(f"Crossfade Duration: {crossfade_duration:.2f}s")

#     mixer.play(
#         audio_a=audio_a,
#         sr_a=sr_a,

#         audio_b=audio_b,
#         sr_b=sr_b,

#         ratio_a=1.0,
#         ratio_b=ratio_b,

#         start_offset_a=start_offset_a,
#         start_offset_b=start_offset_b,

#         transition_at=best["source_time_a"],
#         crossfade_duration=crossfade_duration
        
#     )
#     print("\n--- MIXER GAIN DEBUG ---")

#     print("Trim Gains:", mixer._trim_gains)

#     print("EQ Gains:", mixer._eq_gains)

#     print("Crossfader:", mixer._crossfader)
#     print("\nTrack A started.")
#     print("Track B scheduled.")

#     print("\n========== PLAYBACK MONITOR ==========")

#     last_metrics_time = 0.0

#     while mixer.is_playing():

#         positions = mixer.get_positions()
#         current_time = time.monotonic()

#         if current_time - last_metrics_time >= 2.0:

#             metrics = mixer.get_audio_metrics()

#             status = (
#                 f"Deck A: {positions[0]:.2f}s | "
#                 f"Deck B: {positions[1]:.2f}s | "
#                 f"Input Peak: {metrics['input_peak']:.4f} | "
#                 f"Output Peak: {metrics['output_peak']:.4f} | "
#                 f"Input RMS: {metrics['input_rms']:.4f} | "
#                 f"Output RMS: {metrics['output_rms']:.4f} | "
#                 f"Limiter: {metrics['limiter_gain']:.4f}"
#             )

#             print(f"\r{' ' * 180}\r{status}", end="", flush=True)

#             last_metrics_time = current_time

#         time.sleep(0.1)

#     print("\n\nPlayback finished.")

# finally:
#     mixer.stop()
#     print("Mixer stopped.")





import time
from pathlib import Path

import numpy as np

from audio.audio_loader import load_audio
from audio.audio_mixer import DualDeckMixer

from analysis.bpm_detector import detect_bpm
from analysis.beat_matcher import BeatMatcher
from analysis.beat_aligner import BeatAligner
from analysis.beat_verifier import BeatVerifier
from analysis.phrase_detector import PhraseDetector
from analysis.structure_analyzer import StructureAnalyzer
from analysis.section_detector import SectionDetector
from analysis.transition_selector import TransitionCandidateSelector

from stems.stem_analyzer import StemAnalyzer
from transitions.transition_engine import TransitionEngine


# ==========================================================
# CONFIGURATION
# ==========================================================

TRACK_A_PATH = "Calvin Harris - Summer.mp3"
TRACK_B_PATH = "Calvin Harris - Feel So Close (Radio Edit).mp3"

STEMS_DIRECTORY = Path("separated/htdemucs")

PREVIEW_SECONDS = 10.0
BEATS_PER_PHRASE = 16

TEST_EQ = False


# ==========================================================
# HELPERS
# ==========================================================

def get_duration(audio, sample_rate):
    return audio.shape[-1] / sample_rate


def get_stem_paths(track_path):
    track_name = Path(track_path).stem
    stem_folder = STEMS_DIRECTORY / track_name

    required_stems = ["vocals", "drums", "bass", "other"]

    stems = {}

    for stem_name in required_stems:
        stem_path = stem_folder / f"{stem_name}.wav"

        if not stem_path.exists():
            raise FileNotFoundError(
                f"Missing stem: {stem_path}\n"
                "Run stem separation before this test."
            )

        stems[stem_name] = str(stem_path)

    return stems


def analyze_track(name, audio, sample_rate):
    print(f"\nAnalyzing {name}...")

    result = detect_bpm(audio, sample_rate)

    bpm = float(result["bpm"])

    beat_times = np.asarray(
        result["beat_times"],
        dtype=np.float64
    )

    if len(beat_times) < 2:
        raise ValueError(f"{name}: Not enough beats detected.")

    intervals = np.diff(beat_times)
    median_interval = float(np.median(intervals))

    expected_interval = 60.0 / bpm

    if expected_interval * 1.5 < median_interval < expected_interval * 2.5:
        reconstructed = []

        for i in range(len(beat_times) - 1):
            reconstructed.append(beat_times[i])

            midpoint = (
                beat_times[i] + beat_times[i + 1]
            ) / 2.0

            reconstructed.append(midpoint)

        reconstructed.append(beat_times[-1])

        beat_times = np.asarray(
            reconstructed,
            dtype=np.float64
        )

        print("Missing beats reconstructed.")

    print(f"BPM: {bpm:.2f}")
    print(f"Beats: {len(beat_times)}")
    print(f"Median beat interval: {np.median(np.diff(beat_times)):.4f}s")

    return {
        "bpm": bpm,
        "beat_times": beat_times
    }


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    # ------------------------------------------------------
    # 1. LOAD AUDIO
    # ------------------------------------------------------

    print("\n========== AUDIO LOADING ==========")

    audio_a, sr_a = load_audio(TRACK_A_PATH)
    audio_b, sr_b = load_audio(TRACK_B_PATH)

    duration_a = get_duration(audio_a, sr_a)
    duration_b = get_duration(audio_b, sr_b)

    print("Tracks loaded.")
    print(f"Track A duration: {duration_a:.2f}s")
    print(f"Track B duration: {duration_b:.2f}s")


    # ------------------------------------------------------
    # 2. BPM AND BEAT DETECTION
    # ------------------------------------------------------

    print("\n========== BPM AND BEAT ANALYSIS ==========")

    track_a = analyze_track("TRACK A", audio_a, sr_a)
    track_b = analyze_track("TRACK B", audio_b, sr_b)

    bpm_a = track_a["bpm"]
    bpm_b = track_b["bpm"]

    beats_a = track_a["beat_times"]
    beats_b = track_b["beat_times"]


    # ------------------------------------------------------
    # 3. TEMPO MATCHING
    # ------------------------------------------------------

    print("\n========== TEMPO MATCHING ==========")

    beat_matcher = BeatMatcher(max_tempo_change=0.10)

    tempo_result = beat_matcher.analyze(
        source_bpm=bpm_b,
        target_bpm=bpm_a
    )

    print("Tempo change:", tempo_result["tempo_change_percent"], "%")
    print("Can match:", tempo_result["can_match"])

    if not tempo_result["can_match"]:
        raise ValueError("Tracks cannot be tempo matched.")

    # Selector ratio: source BPM B / target BPM A.
    selector_ratio_b = bpm_b / bpm_a

    print(f"Selector tempo ratio: {selector_ratio_b:.6f}")


    # ------------------------------------------------------
    # 4. BEAT ALIGNMENT
    # ------------------------------------------------------

    print("\n========== BEAT ALIGNMENT ==========")

    aligner = BeatAligner()

    alignment = aligner.align(
        beats_a,
        beats_b
    )

    cue_a = alignment["cue_a"]
    cue_b = alignment["cue_b"]

    print("Track A cue:", cue_a)
    print("Track B cue:", cue_b)


    # ------------------------------------------------------
    # 5. BEAT VERIFICATION
    # ------------------------------------------------------

    print("\n========== BEAT VERIFICATION ==========")

    verifier = BeatVerifier(tolerance=0.05)

    verification = verifier.verify(
        beats_a=beats_a,
        beats_b=beats_b,
        bpm_a=bpm_a,
        bpm_b=bpm_b,
        cue_a=cue_a,
        cue_b=cue_b,
        tempo_ratio=selector_ratio_b
    )

    print("Track A tempo valid:", verification["tempo_a_valid"])
    print("Track B tempo valid:", verification["tempo_b_valid"])
    print("Phase aligned:", verification["phase_aligned"])
    print("Phase difference:", verification["phase_difference"])

    if not verification["tempo_a_valid"] or not verification["tempo_b_valid"]:
        raise ValueError("Beat verification failed.")


    # ------------------------------------------------------
    # 6. STRUCTURE ANALYSIS
    # ------------------------------------------------------

    print("\n========== STRUCTURE ANALYSIS ==========")

    structure_analyzer = StructureAnalyzer(
        window_seconds=4.0
    )

    structure_a = structure_analyzer.analyze(
        audio_a,
        sr_a
    )

    structure_b = structure_analyzer.analyze(
        audio_b,
        sr_b
    )

    print("Track A segments:", len(structure_a["segments"]))
    print("Track B segments:", len(structure_b["segments"]))


    # ------------------------------------------------------
    # 7. SECTION DETECTION
    # ------------------------------------------------------

    print("\n========== SECTION DETECTION ==========")

    section_detector = SectionDetector()

    sections_a = section_detector.detect(structure_a)
    sections_b = section_detector.detect(structure_b)

    print("Track A boundaries:", len(sections_a["boundaries"]))
    print("Track B boundaries:", len(sections_b["boundaries"]))


    # ------------------------------------------------------
    # 8. PHRASE DETECTION
    # ------------------------------------------------------

    print("\n========== PHRASE DETECTION ==========")

    phrase_detector = PhraseDetector(
        beats_per_phrase=BEATS_PER_PHRASE
    )

    phrases_a = phrase_detector.detect(
        beat_times=beats_a,
        bpm=bpm_a,
        cue_time=cue_a
    )

    phrases_b = phrase_detector.detect(
        beat_times=beats_b,
        bpm=bpm_b,
        cue_time=cue_b
    )

    print("Track A phrases:", phrases_a["count"])
    print("Track B phrases:", phrases_b["count"])


    # ------------------------------------------------------
    # 9. STEM ANALYSIS
    # ------------------------------------------------------

    print("\n========== STEM ANALYSIS ==========")

    stem_paths_a = get_stem_paths(TRACK_A_PATH)
    stem_paths_b = get_stem_paths(TRACK_B_PATH)

    stem_analyzer = StemAnalyzer(
        window_seconds=4.0
    )

    stems_a = stem_analyzer.analyze_all(stem_paths_a)
    stems_b = stem_analyzer.analyze_all(stem_paths_b)

    print("Track A stems analyzed:", list(stems_a.keys()))
    print("Track B stems analyzed:", list(stems_b.keys()))


    # ------------------------------------------------------
    # 10. TRANSITION SELECTION
    # ------------------------------------------------------

    print("\n========== TRANSITION SELECTION ==========")

    selector = TransitionCandidateSelector(
        top_k=10
    )

    selection = selector.select(
        phrases_a=phrases_a,
        phrases_b=phrases_b,

        structure_a=structure_a,
        structure_b=structure_b,

        sections_a=sections_a,
        sections_b=sections_b,

        cue_a=cue_a,
        cue_b=cue_b,

        ratio_b=selector_ratio_b,
        bpm_a=bpm_a,

        duration_a=duration_a,
        duration_b=duration_b,

        beats_per_phrase=BEATS_PER_PHRASE,

        stems_a=stems_a,
        stems_b=stems_b
    )
    best_candidate, top_candidates, total_combinations = selection

    selection = {
        "best_candidate": best_candidate,
        "candidates": top_candidates,
        "total_combinations": total_combinations,
    }
    best = selection["best_candidate"]

    print("Total combinations:", selection["total_combinations"])

    if best is None:
        raise ValueError("No valid transition candidates found.")

    print("\n========== BEST TRANSITION ==========")

    print(f"Track A entry: {best['source_time_a']:.2f}s")
    print(f"Track B entry: {best['source_time_b']:.2f}s")
    print(f"Track B processed entry: {best['processed_time_b']:.2f}s")

    print("Energy penalty:", best["energy_penalty"])
    print("Trend penalty:", best["trend_penalty"])
    print("Section penalty:", best["section_penalty"])
    print("Stem penalty:", best["stem_penalty"])
    print("Vocal penalty:", best["vocal_penalty"])

    print("Crossfade duration:", best["crossfade_duration"])
    print("Crossfade phrases:", best["crossfade_phrases"])
    print("Score:", best["score"])

    print("\n========== TOP CANDIDATES ==========")

    for index, candidate in enumerate(
        selection["candidates"],
        start=1
    ):
        print(
            f"{index}. "
            f"A: {candidate['source_time_a']:.2f}s | "
            f"B: {candidate['source_time_b']:.2f}s | "
            f"Score: {candidate['score']:.4f}"
        )


    # ------------------------------------------------------
    # 11. TRANSITION ENGINE
    # ------------------------------------------------------

    print("\n========== TRANSITION ENGINE ==========")

    mixer = DualDeckMixer(
        sample_rate=sr_a
    )

    if TEST_EQ:
        mixer.set_eq(
            deck_index=0,
            low_db=6,
            mid_db=0,
            high_db=0
        )

        mixer.set_eq(
            deck_index=1,
            low_db=-6,
            mid_db=0,
            high_db=0
        )

    engine = TransitionEngine(
        mixer=mixer,
        selector=selector
    )

    start_offset_a = max(
        0.0,
        best["source_time_a"] - PREVIEW_SECONDS
    )

    print("Track A start:", start_offset_a)
    print("Transition at:", best["source_time_a"])


    # ------------------------------------------------------
    # 12. PLAYBACK
    # ------------------------------------------------------

    try:

        print("\n========== STARTING PLAYBACK ==========")

        engine.execute_transition(
            audio_a=audio_a,
            sr_a=sr_a,
            audio_b=audio_b,
            sr_b=sr_b,
            candidate=best,
            bpm_a=bpm_a,
            bpm_b=bpm_b,
            start_offset_a=start_offset_a
        )

        print("Playback started.")

        print("\n========== PLAYBACK MONITOR ==========")

        last_metrics_time = 0.0

        while mixer.is_playing():

            positions = mixer.get_positions()
            current_time = time.monotonic()

            if current_time - last_metrics_time >= 2.0:

                metrics = mixer.get_audio_metrics()

                status = (
                    f"Deck A: {positions[0]:.2f}s | "
                    f"Deck B: {positions[1]:.2f}s | "
                    f"Input Peak: {metrics['input_peak']:.4f} | "
                    f"Output Peak: {metrics['output_peak']:.4f} | "
                    f"Input RMS: {metrics['input_rms']:.4f} | "
                    f"Output RMS: {metrics['output_rms']:.4f} | "
                    f"Limiter: {metrics['limiter_gain']:.4f}"
                )

                print(
                    f"\r{' ' * 180}\r{status}",
                    end="",
                    flush=True
                )

                last_metrics_time = current_time

            time.sleep(0.1)

        print("\n\nPlayback finished.")

    except KeyboardInterrupt:
        print("\nPlayback interrupted.")

    finally:
        engine.stop()
        print("Mixer stopped.")


if __name__ == "__main__":
    main()
