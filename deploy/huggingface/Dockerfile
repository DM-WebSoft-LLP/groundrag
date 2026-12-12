# GroundRAG as a Hugging Face Docker Space.
# Builds the server straight from the public repo and serves the web UI on 7860.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
    "groundrag-dmwebsoft[server] @ git+https://github.com/DM-WebSoft-LLP/groundrag.git@v0.2.2"

# Hugging Face routes to app_port (see README); bind to all interfaces.
ENV GROUNDRAG_HOST=0.0.0.0 \
    PORT=7860

EXPOSE 7860

CMD ["groundrag", "serve"]
