# video-workflows

Mistral Workflows for video production.

## `video-script-writer`

Writes a narrated video script (Indonesian by default) from a topic or an article, with a scene
breakdown — narration, the visual to draw, on-screen text and timing per scene — ready to turn into an
[explainroo](https://github.com/vincentsch/explainroo) `script.md` + `scenes.js`.

Input (JSON):

```json
{
  "topic": "Kenapa langit berwarna biru",
  "source_text": "optional article or notes; only these facts are used",
  "language": "id",
  "target_minutes": 5,
  "audience": "penonton YouTube umum",
  "tone": "santai, jelas, bersemangat",
  "model": "mistral-medium-latest",
  "dry_run": false
}
```

Output: `title`, `hook`, `scenes[]`, `narration_markdown`, `word_count`, `estimated_minutes`, `sources_note`.
Pace assumed: 125 words/minute for Indonesian, 150 for English.

## Develop

```bash
uv sync
uv run pytest
```

## Deploy

Managed deployment on Mistral (needs pay-as-you-go on the organization and the Mistral GitHub App on this
repository). Dockerfile: `deploy/docker/Dockerfile.worker`, build context: repository root.
