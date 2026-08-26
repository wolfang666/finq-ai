# Running FinQ AI

## Local Development

From the project root:

```bash
./setup.sh
```

Then use two terminals.

### Terminal 1 — FastAPI

```bash
source .venv/bin/activate
uvicorn serving.api.main:app --reload --port 8000
```

### Terminal 2 — React

```bash
cd frontend
npm run dev
```

The Vite development server proxies `/api/*` and `/analyse/*` to FastAPI on port 8000.

## Required Environment Variable

Create a `.env` file in the project root:

```env
GROQ_API_KEY=...
```

Optional:

```env
GROQ_MODEL=openai/gpt-oss-120b
SENTIMENT_LLM_MODEL=qwen/qwen3.6-27b
LOG_LEVEL=INFO
```

Never commit the `.env` file or API keys to Git.

## Health Check

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"healthy","service":"FinQ AI API","version":"1.0.0"}
```

## Production / Demo Deployment

Build the frontend:

```bash
cd frontend
npm install
npm run build
```

Serve the generated `frontend/dist` directory with Nginx and proxy `/api/` and `/analyse/` to FastAPI.

The planned deployment target is a single AWS EC2 instance using Docker Compose.

Keep secrets in environment variables and expose only HTTP/HTTPS and SSH through the security group.

## Troubleshooting

### `vite: Permission denied`

Do not package or copy `node_modules`. `node_modules` should never be committed or copied between environments.

Remove it and reinstall:

```bash
cd frontend
rm -rf node_modules
npm install
npm run dev
```

### FinBERT unavailable

Verify the core versions:

```bash
python -c "import transformers, tokenizers, huggingface_hub, fsspec; print(transformers.__version__, tokenizers.__version__, huggingface_hub.__version__, fsspec.__version__)"
```

The supported baseline is:

```text
transformers      4.44.2
tokenizers        0.19.1
huggingface-hub   0.25.2
fsspec            2024.6.1
```

### Guardrails dependency issues

The current Guardrails environment uses:

```text
guardrails-ai    0.9.3
```

Do not upgrade Guardrails or the Hugging Face packages independently without checking dependency compatibility first.
