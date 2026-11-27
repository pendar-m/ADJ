
from pathlib import Path
import subprocess
import sys


class StemSeparator:
    def __init__(
        self,
        output_dir="separated",
        model="htdemucs",
        device="cuda",
        segment=7,
        shifts=1
    ):
        self.output_dir = Path(output_dir)
        self.model = model
        self.device = device
        self.segment = segment
        self.shifts = shifts

        self.stem_names = [
            "vocals",
            "drums",
            "bass",
            "other"
        ]

    def separate(self, track_path, overwrite=False):
        track_path = Path(track_path)

        if not track_path.exists():
            raise FileNotFoundError(
                f"Track not found: {track_path}"
            )

        track_name = track_path.stem

        result_dir = (
            self.output_dir /
            self.model /
            track_name
        )

        output_paths = {
            name: result_dir / f"{name}.wav"
            for name in self.stem_names
        }

        # Reuse existing results if all stems are available.
        if (
            not overwrite
            and all(path.exists() for path in output_paths.values())
        ):
            print("Stems already exist. Skipping separation.")

            return {
                name: str(path)
                for name, path in output_paths.items()
            }

        command = [
            sys.executable,
            "-m", "demucs",
            "-n", self.model,
            "-d", self.device,
            "--segment", str(self.segment),
            "--shifts", str(self.shifts),
            "--out", str(self.output_dir),
            str(track_path)
        ]

        print(f"Separating: {track_name}")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Demucs separation failed:\n"
                + result.stderr[-3000:]
            )

        missing_stems = [
            name
            for name, path in output_paths.items()
            if not path.exists()
        ]

        if missing_stems:
            raise RuntimeError(
                f"Missing output stems: {missing_stems}"
            )

        print("Stem separation completed.")

        return {
            name: str(path)
            for name, path in output_paths.items()
        }
