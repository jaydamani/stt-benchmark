"""Plain (non-semantic) WER, computed locally. Fallback when no ANTHROPIC_API_KEY is set.

Lowercases, strips punctuation, splits on whitespace, then counts word-level
substitutions/deletions/insertions with jiwer. Unlike semantic WER, every
word difference counts (spelling variants, fillers, contractions), so numbers
run higher and are not comparable with Claude-judged scores. Results are stored
under their own judge label, so `stt-benchmark wer` never mixes the two.
"""

import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import jiwer

from stt_benchmark.models import ServiceName, WERMetrics
from stt_benchmark.storage.database import Database

PLAIN_JUDGE = "plain-wer rev=2"  # bump when scoring changes, so old rows aren't mixed in


def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation (keeping letters incl. accents, digits, apostrophes), split."""
    text = unicodedata.normalize("NFC", text).lower().replace("\u2019", "'")
    text = "".join(c if c.isalnum() or c == "'" or c.isspace() else " " for c in text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) of a minimum word alignment.

    Uses jiwer (RapidFuzz C++ Levenshtein), the reference WER implementation,
    so scores match published WER figures.
    """
    if not ref or not hyp:  # jiwer rejects an empty reference
        return 0, len(ref), len(hyp)
    out = jiwer.process_words(" ".join(ref), " ".join(hyp))
    return out.substitutions, out.deletions, out.insertions


class PlainWEREvaluator:
    """Same interface as SemanticWEREvaluator, no API calls."""

    judge = PLAIN_JUDGE

    def __init__(self, db_path: Path | None = None):
        self.db = Database(db_path=db_path)

    async def warm_cache(self) -> None:
        pass

    async def close(self) -> None:
        await self.db.close()

    async def evaluate_service(
        self,
        service_name: ServiceName,
        model_name: str | None = None,
        progress_callback: Callable | None = None,
    ) -> list[WERMetrics]:
        await self.db.initialize()
        samples = await self.db.get_samples_without_wer(service_name, model_name)
        results = []
        for n, sample in enumerate(samples, 1):
            result, gt = await self.db.get_result_with_ground_truth(
                sample.sample_id, service_name, model_name
            )
            if result and result.transcription and gt:
                ref, hyp = normalize(gt.text), normalize(result.transcription)
                subs, dels, ins = edit_counts(ref, hyp)
                metrics = WERMetrics(
                    sample_id=sample.sample_id,
                    service_name=service_name,
                    model_name=model_name,
                    wer=(subs + dels + ins) / len(ref) if ref else float(bool(hyp)),
                    substitutions=subs,
                    deletions=dels,
                    insertions=ins,
                    reference_words=len(ref),
                    normalized_reference=" ".join(ref),
                    normalized_hypothesis=" ".join(hyp),
                    judge=self.judge,
                    timestamp=datetime.now(UTC),
                )
                await self.db.insert_wer_metrics(metrics)
                results.append(metrics)
            if progress_callback:
                progress_callback(n, len(samples), sample.sample_id)
        return results
