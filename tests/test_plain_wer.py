import asyncio

from stt_benchmark.evaluation.plain_wer import (
    PLAIN_JUDGE,
    PlainWEREvaluator,
    edit_counts,
    normalize,
)
from stt_benchmark.models import AudioSample, BenchmarkResult, GroundTruth, ServiceName
from stt_benchmark.storage.database import Database


def test_normalize_drops_punctuation_keeps_accents():
    assert normalize("Mbote, Je pense que le vaccin ezali MALAMU. Piqûre !") == [
        "mbote",
        "je",
        "pense",
        "que",
        "le",
        "vaccin",
        "ezali",
        "malamu",
        "piqûre",
    ]
    assert normalize("l’hôpital c'est") == ["l'hôpital", "c'est"]


def test_edit_counts():
    assert edit_counts(["a", "b", "c"], ["a", "b", "c"]) == (0, 0, 0)
    assert edit_counts(["a", "b", "c"], ["a", "x", "c"]) == (1, 0, 0)
    assert edit_counts(["a", "b", "c"], ["a", "c"]) == (0, 1, 0)
    assert edit_counts(["a", "b"], ["a", "b", "c"]) == (0, 0, 1)
    assert edit_counts(["a", "b"], []) == (0, 2, 0)
    assert edit_counts([], ["a"]) == (0, 0, 1)
    # one of each: "b"->"x", "d" dropped, "e" added
    assert edit_counts(["a", "b", "c", "d"], ["a", "x", "c", "e", "f"])[0] >= 1
    assert sum(edit_counts(["a", "b", "c", "d"], ["a", "x", "c", "e", "f"])) == 3


def test_evaluate_service_stores_metrics(tmp_path):
    async def run():
        db = Database(db_path=tmp_path / "t.db")
        await db.initialize()
        try:
            await db.insert_sample(
                AudioSample(sample_id="s1", audio_path="x", duration_seconds=1.0, dataset_index=0)
            )
            await db.insert_ground_truth(
                GroundTruth(sample_id="s1", text="Nazali malamu, merci.", model_used="human")
            )
            await db.insert_result(
                BenchmarkResult(
                    sample_id="s1",
                    service_name=ServiceName.GLADIA,
                    transcription="nazali malamo merci",
                    audio_duration_seconds=1.0,
                )
            )
        finally:
            await db.close()

        ev = PlainWEREvaluator(db_path=tmp_path / "t.db")
        try:
            [m] = await ev.evaluate_service(ServiceName.GLADIA)
        finally:
            await ev.close()
        assert (m.substitutions, m.deletions, m.insertions, m.reference_words) == (1, 0, 0, 3)
        assert abs(m.wer - 1 / 3) < 1e-9
        assert m.judge == PLAIN_JUDGE

    asyncio.run(run())
