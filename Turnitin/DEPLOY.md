# Deploying the AI Writing Checker

## Streamlit Community Cloud
Merging into the branch your app watches (normally `main`) redeploys it automatically.
The model needs about 2 GB of RAM. The first start after a deploy downloads it
(1.7 GB, a few minutes), and later visits reuse it.

## Docker / Hugging Face Spaces (optional)
Use this if you want more memory or a container image. The `Dockerfile` downloads the
model at build time, so visitors never wait for it.

```bash
docker build -t ai-checker .
docker run -p 7860:7860 ai-checker      # then open http://localhost:7860
```

For a free Hugging Face Space: create a Space with SDK **Docker**, upload `Dockerfile`,
`requirements.txt`, `ai_check.py`, `report_html.py` and `web_app.py`, and put this
header at the top of the Space's `README.md`:

```yaml
---
title: AI Writing Checker
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---
```
