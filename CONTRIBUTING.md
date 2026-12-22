# Contributing

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked
uv run pytest
uv run sonar demo
```

For a bug, open a GitHub issue with the command and expected and actual results. For hardware issues, include your computer, speaker and microphone models, operating system, audio settings, and the output of `uv run sonar diagnose`. Remove personal details from logs before posting. Do not post security vulnerabilities in a public issue; see [SECURITY.md](SECURITY.md).
