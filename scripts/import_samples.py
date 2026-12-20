"""Load your own audio + ground truth into the stt-benchmark database.

Run from the repo root so its data paths line up:
    uv run python scripts/import_samples.py path/to/manifest.csv

manifest.csv (UTF-8, header row), audio paths relative to the CSV:
    audio,text
    clips/001.wav,"Mbote, nazali malamu. Je pense que le vaccin ezali malamu."

Any format librosa reads (wav/mp3/m4a/ogg/flac). Re-running is idempotent: the
sample id comes from the audio path, so rows are upserted, not duplicated.
"""

import asyncio
import csv
import sys
import uuid
from pathlib import Path

import librosa

from stt_benchmark.config import get_config
from stt_benchmark.dataset.downloader import audio_array_to_pcm
from stt_benchmark.models import AudioSample, GroundTruth
from stt_benchmark.storage.database import Database


async def main(manifest: Path) -> None:
    config = get_config()
    config.ensure_dirs()
    db = Database()
    await db.initialize()

    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows):
        audio_rel, text = row["audio"].strip(), row["text"].strip()
        if not text:
            sys.exit(f"row {i + 2}: empty ground truth for {audio_rel}")
        audio, sr = librosa.load(manifest.parent / audio_rel, sr=None, mono=True)
        pcm = audio_array_to_pcm(audio, sr)  # 16 kHz s16le, what the harness plays

        sample_id = str(uuid.uuid5(uuid.NAMESPACE_URL, audio_rel))
        audio_path = config.audio_dir / f"{sample_id}.pcm"
        audio_path.write_bytes(pcm)

        await db.insert_sample(
            AudioSample(
                sample_id=sample_id,
                audio_path=str(audio_path),
                duration_seconds=len(pcm) / 2 / 16000,
                language="lin-fra",
                dataset_index=i,
            )
        )
        await db.insert_ground_truth(
            GroundTruth(sample_id=sample_id, text=text, model_used="human", verified_by="human")
        )
        print(f"{audio_rel} -> {sample_id} ({len(pcm) / 32000:.1f}s)")

    print(f"Imported {len(rows)} samples into {db.db_path}")
    await db.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))
