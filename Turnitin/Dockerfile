# Hugging Face Spaces (Docker SDK, free CPU tier: 16 GB RAM) - runs the full ensemble.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the models at build time so the first visitor doesn't wait for them.
RUN python -c "from huggingface_hub import snapshot_download as d; \
[d(m, allow_patterns=['*.json','*.safetensors','*.model','*.txt']) for m in \
('desklib/ai-text-detector-academic-v1.01','Qwen/Qwen2.5-0.5B','Qwen/Qwen2.5-0.5B-Instruct')]"

COPY --chown=user ai_check.py report_html.py web_app.py ./
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "web_app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
