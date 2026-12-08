"""Write a narrated video script, with a scene breakdown, from a topic or an article.

The script is written by a Mistral model. Indonesian narration by default; the scene
breakdown is shaped so it can be turned into an explainroo `script.md` + `scenes.js`.
"""

from __future__ import annotations

import datetime
import json
import math

from pydantic import BaseModel, Field

import mistralai.workflows as workflows
from mistralai.workflows.client import get_mistral_client

# Average narration pace used to size the script (words per minute).
WORDS_PER_MINUTE = {"id": 125, "en": 150}
DEFAULT_WPM = 130


class VideoScriptInput(BaseModel):
    topic: str = Field(description="What the video is about, e.g. 'Kenapa langit berwarna biru'.")
    source_text: str | None = Field(
        default=None,
        description="Optional article, notes or facts to base the script on. Only these facts are used when given.",
    )
    language: str = Field(default="id", description="Narration language code: 'id' (Indonesian) or 'en'.")
    target_minutes: float = Field(default=5, ge=0.5, le=15, description="Target spoken length in minutes.")
    audience: str = Field(default="penonton YouTube umum", description="Who the video is for.")
    tone: str = Field(default="santai, jelas, bersemangat", description="Voice and tone of the narration.")
    model: str = Field(default="mistral-medium-latest", description="Mistral model that writes the script.")
    dry_run: bool = Field(default=False, description="Return a placeholder script without calling the model.")


class Scene(BaseModel):
    number: int
    title: str
    narration: str
    visual: str = Field(description="What is drawn or shown on screen while this is said.")
    on_screen_text: str | None = None
    seconds: float


class VideoScriptOutput(BaseModel):
    title: str
    hook: str
    scenes: list[Scene]
    narration_markdown: str = Field(description="The full narration, ready to paste into explainroo's script.md.")
    word_count: int
    estimated_minutes: float
    target_minutes: float
    language: str
    model: str
    sources_note: str


def target_words(language: str, minutes: float) -> int:
    return int(round(WORDS_PER_MINUTE.get(language, DEFAULT_WPM) * minutes))


def build_messages(inp: VideoScriptInput) -> list[dict[str, str]]:
    words = target_words(inp.language, inp.target_minutes)
    n_scenes = max(3, min(24, math.ceil(inp.target_minutes * 2.5)))
    lang_name = {"id": "Bahasa Indonesia", "en": "English"}.get(inp.language, inp.language)
    system = (
        "You are a senior scriptwriter for narrated explainer videos (faceless YouTube, animated explainers). "
        "You write spoken narration that is easy to follow by ear: short sentences, one idea per sentence, "
        "concrete examples, no lists read aloud, no markdown inside narration. "
        "Each scene pairs narration with one clear visual that shows the idea moving (a diagram, an object, "
        "a chart drawn to scale), not a slide of bullet points. "
        "Never invent statistics, quotes, names or dates. When source material is given, use only facts from it; "
        "otherwise use only well-established general knowledge and say so in sources_note. "
        "Reply with a single JSON object and nothing else."
    )
    source = (
        f"\n\nSOURCE MATERIAL (use only these facts):\n<<<\n{inp.source_text.strip()}\n>>>"
        if inp.source_text and inp.source_text.strip()
        else ""
    )
    user = (
        f"Write a narrated video script.\n"
        f"Topic: {inp.topic}\n"
        f"Narration language: {lang_name}\n"
        f"Audience: {inp.audience}\n"
        f"Tone: {inp.tone}\n"
        f"Target length: about {inp.target_minutes:g} minutes of narration, about {words} words in total "
        f"(stay within 10%).\n"
        f"Structure: a hook in the first 10 seconds (a question or a surprising fact), then about {n_scenes} scenes "
        f"that build one idea at a time, then a short recap and a call to action.\n"
        f"Return JSON with exactly these keys:\n"
        f'{{"title": str, "hook": str, "scenes": [{{"number": int, "title": str, "narration": str, '
        f'"visual": str, "on_screen_text": str|null, "seconds": number}}], "sources_note": str}}\n'
        f"'title', 'hook', 'narration' and 'on_screen_text' in {lang_name}; 'visual' in English (for the animator). "
        f"'seconds' is the spoken length of that scene's narration. The first scene's narration starts with the hook."
        f"{source}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def assemble(inp: VideoScriptInput, raw: dict, model: str) -> VideoScriptOutput:
    scenes = [Scene(**s) for s in raw.get("scenes", [])]
    if not scenes:
        raise ValueError("The model returned no scenes.")
    for i, s in enumerate(scenes, start=1):
        s.number = i
    narration_md = "\n\n".join(f"## {s.title}\n\n{s.narration.strip()}" for s in scenes)
    words = sum(len(s.narration.split()) for s in scenes)
    wpm = WORDS_PER_MINUTE.get(inp.language, DEFAULT_WPM)
    return VideoScriptOutput(
        title=str(raw.get("title", inp.topic)),
        hook=str(raw.get("hook", "")),
        scenes=scenes,
        narration_markdown=f"# {raw.get('title', inp.topic)}\n\n{narration_md}\n",
        word_count=words,
        estimated_minutes=round(words / wpm, 1),
        target_minutes=inp.target_minutes,
        language=inp.language,
        model=model,
        sources_note=str(raw.get("sources_note", "")),
    )


def placeholder(inp: VideoScriptInput) -> dict:
    return {
        "title": f"[DRY RUN] {inp.topic}",
        "hook": "[dry run: no model called]",
        "scenes": [
            {"number": 1, "title": "Hook", "narration": "Placeholder narration.", "visual": "Placeholder visual.",
             "on_screen_text": None, "seconds": 5},
        ],
        "sources_note": "dry run",
    }


@workflows.activity(start_to_close_timeout=datetime.timedelta(minutes=6), retry_policy_max_attempts=3)
async def write_script(inp: VideoScriptInput) -> VideoScriptOutput:
    """Ask a Mistral model for the script as JSON and shape it into the output."""
    if inp.dry_run:
        return assemble(inp, placeholder(inp), "dry-run")
    client = get_mistral_client(timeout_ms=300_000)
    response = await client.chat.complete_async(
        model=inp.model,
        messages=build_messages(inp),
        response_format={"type": "json_object"},
        temperature=0.6,
    )
    content = response.choices[0].message.content
    if isinstance(content, list):  # content chunks
        content = "".join(getattr(c, "text", "") for c in content)
    return assemble(inp, json.loads(content), inp.model)


@workflows.workflow.define(name="video-script-writer")
class VideoScriptWriter:
    @workflows.workflow.entrypoint
    async def run(self, input: VideoScriptInput) -> VideoScriptOutput:
        return await write_script(input)
