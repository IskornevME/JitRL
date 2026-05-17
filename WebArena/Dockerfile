FROM mcr.microsoft.com/playwright/python:v1.55.0-noble

WORKDIR /workspace

RUN python -m pip install --upgrade pip

RUN pip install \
    browsergym-core \
    browsergym-experiments \
    browsergym-webarena \
    openai \
    tiktoken \
    numpy \
    pillow \
    python-dotenv \
    transformers \
    accelerate \
    sentencepiece \
    protobuf

RUN pip uninstall -y \
    langgraph \
    langgraph-checkpoint \
    langgraph-prebuilt \
    langgraph-sdk \
    langgraph-api \
    langgraph-runtime-inmem || true

RUN pip install --force-reinstall --no-cache-dir \
    "langchain==0.1.20" \
    "langchain-core==0.1.53" \
    "langchain-community==0.0.38" \
    "langchain-openai==0.1.7" \
    "langsmith<0.2.0" \
    "greenlet==3.0.3" \
    "browsergym-webarenalite==0.14.3" \
    "browsergym-webarena-verified==0.14.3" \
    faiss-cpu \
    rank-bm25

# Playwright browsers/deps already included in base image, but harmless to ensure package side:
RUN python -m playwright install chromium

CMD ["/bin/bash"]