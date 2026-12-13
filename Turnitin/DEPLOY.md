# Deploying the AI Writing Checker

## Streamlit Community Cloud (current)
Merging into the branch your app watches (normally `main`) redeploys it automatically.
Streamlit Cloud has under 6 GB of memory, so the app runs **classifier-only mode** there
(its own calibrated threshold). That is accurate but less robust to brand-new AI models
than the full ensemble.

## Hugging Face Spaces (recommended for full accuracy, free)
The free CPU tier has 16 GB of RAM, so the full classifier + Binoculars ensemble runs.

1. Create a Space at https://huggingface.co/new-space, SDK **Docker**, template **Blank**, hardware **CPU basic (free)**.
2. Upload (or `git push`) these files from this folder to the Space:
   `Dockerfile`, `requirements.txt`, `ai_check.py`, `report_html.py`, `web_app.py`
3. Replace the Space's `README.md` header with:

```yaml
---
title: AI Writing Checker
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

The first build takes ~10 minutes (it downloads ~3.5 GB of models into the image).
A 2,500-word essay then takes roughly 2-4 minutes on the free CPU.
