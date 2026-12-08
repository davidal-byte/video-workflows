import datetime
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mistralai.workflows.testing import create_test_worker
from mistralai.workflows.testing.fixtures import mock_upsert_search_attributes, temporal_env  # noqa: F401  (pytest fixtures)

from worker.workflows import video_script as vs
from worker.workflows.video_script import VideoScriptInput, VideoScriptWriter, write_script

MODEL_REPLY = {
    "title": "Kenapa Langit Biru?",
    "hook": "Pernah bertanya kenapa langit biru, bukan merah?",
    "scenes": [
        {"number": 1, "title": "Pertanyaan", "narration": "Pernah bertanya kenapa langit biru? " * 3,
         "visual": "A sun drawing", "on_screen_text": "Kenapa langit biru?", "seconds": 8},
        {"number": 7, "title": "Jawaban", "narration": "Udara menyebarkan cahaya biru lebih kuat.",
         "visual": "Blue light bouncing", "on_screen_text": None, "seconds": 4},
    ],
    "sources_note": "general knowledge",
}


def test_target_words_scales_with_minutes_and_language():
    assert vs.target_words("id", 5) == 625
    assert vs.target_words("en", 2) == 300
    assert vs.target_words("xx", 1) == 130


def test_messages_carry_topic_length_and_source_only_when_given():
    msgs = vs.build_messages(VideoScriptInput(topic="Langit biru", target_minutes=4))
    user = msgs[1]["content"]
    assert "Langit biru" in user and "about 500 words" in user and "Bahasa Indonesia" in user
    assert "SOURCE MATERIAL" not in user
    with_src = vs.build_messages(VideoScriptInput(topic="x", source_text="Fakta A."))[1]["content"]
    assert "Fakta A." in with_src


def test_assemble_renumbers_scenes_and_counts_words():
    out = vs.assemble(VideoScriptInput(topic="t"), MODEL_REPLY, "m")
    assert [s.number for s in out.scenes] == [1, 2]
    assert out.word_count == 15 + 6
    assert out.narration_markdown.startswith("# Kenapa Langit Biru?")
    assert "## Jawaban" in out.narration_markdown


def test_assemble_rejects_empty_scenes():
    with pytest.raises(ValueError):
        vs.assemble(VideoScriptInput(topic="t"), {"title": "x", "scenes": []}, "m")


async def test_activity_calls_model_with_json_mode():
    reply = MagicMock()
    reply.choices = [MagicMock(message=MagicMock(content=json.dumps(MODEL_REPLY)))]
    client = MagicMock()
    client.chat.complete_async = AsyncMock(return_value=reply)
    with patch.object(vs, "get_mistral_client", return_value=client):
        out = await write_script(VideoScriptInput(topic="Langit biru", model="mistral-small-latest"))
    kwargs = client.chat.complete_async.call_args.kwargs
    assert kwargs["model"] == "mistral-small-latest"
    assert kwargs["response_format"] == {"type": "json_object"}
    assert out.title == "Kenapa Langit Biru?" and out.model == "mistral-small-latest"


async def test_workflow_dry_run_end_to_end(temporal_env, mock_upsert_search_attributes):  # noqa: F811
    async with create_test_worker(temporal_env, [VideoScriptWriter], [write_script]):
        result = await temporal_env.client.execute_workflow(
            "video-script-writer",
            VideoScriptInput(topic="Langit biru", dry_run=True),
            id=f"test-{uuid.uuid4()}",
            task_queue="test-task-queue",
            execution_timeout=datetime.timedelta(seconds=60),
        )
    title = result["title"] if isinstance(result, dict) else result.title
    assert title == "[DRY RUN] Langit biru"
