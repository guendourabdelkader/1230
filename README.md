# Invoice Processing Agent

An API service that reads PDF and image invoices, extracts structured fields
with Ollama or Gemini, flags missing or inconsistent values, and returns JSON or
CSV. The API does not store uploaded documents or initiate payments. Review
extracted values before using them for accounting or payment decisions.

## Free demo deployment

`render.yaml` configures a free Render web service using the Gemini API. This is
for sample invoices only, not real or confidential financial documents. Google's
Gemini free-tier terms say submitted content may be used to improve services
and warn not to submit sensitive or confidential information. Google also
requires paid services for API clients made available to users in the EEA,
Switzerland, or UK. The free hosting service can sleep when idle and has usage
limits. Check provider terms and availability for your location before
deploying.

See [Gemini API terms](https://ai.google.dev/gemini-api/terms) and
[Render free-service limits](https://render.com/docs/free).

The API key previously pasted into chat should be revoked. Create a replacement
Google AI Studio API key, then:

1. Put this project in a GitHub repository. Do not commit `.env` or API keys.
2. In Render, create a **Blueprint** from that repository and select the free
   plan.
3. Enter the new key as `GEMINI_API_KEY` when prompted. Render generates the
   separate `INVOICE_API_KEY` used to protect your app.
4. Open the deployed service's `/docs`, authorize with `INVOICE_API_KEY`, then
   upload only non-sensitive sample invoices.

The Gemini API key stays in the server's environment; do not put it in browser
code, source control, or this chat. The service sends invoice images to Google
for extraction when using this demo configuration.

## Deploy on a private server

The Docker Compose setup runs the API, Ollama, and Caddy for automatic HTTPS.
Your computer only needs a browser to use the deployed service; Docker and
Ollama run on the server. Use this option or a paid AI service for real invoices.

The server needs Docker Engine with the Compose plugin, a DNS name pointing to
the server, and inbound TCP ports 80 and 443 open. A GPU is recommended for
reasonable model performance. Install NVIDIA Container Toolkit on a compatible
GPU server to use the GPU Compose configuration.

On the server, copy `.env.example` to `.env`, set `DOMAIN` to your DNS name, and
replace `INVOICE_API_KEY` with a strong random secret:

```sh
cp .env.example .env
openssl rand -hex 32
```

Keep `.env` private and do not commit it. Start the server from the project
directory:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
```

On a CPU-only server, use:

```sh
docker compose up --build -d
```

The first startup downloads the model and may take several minutes. Caddy
obtains an HTTPS certificate once the DNS name points to the server and ports 80
and 443 are reachable. The Ollama model service and API are not directly
published to the internet; requests go through Caddy over HTTPS.

## Process an invoice

Use the server's domain and the API key from `.env`. For JSON:

```sh
curl -H "X-API-Key: YOUR_API_KEY" -F "file=@invoice.pdf" https://your-domain.example/process
```

For CSV:

```sh
curl -H "X-API-Key: YOUR_API_KEY" -F "file=@invoice.pdf" -F "response_format=csv" https://your-domain.example/process
```

The interactive API documentation is at `https://your-domain.example/docs`.
Authorize with the API key before processing. Uploads are limited to 20 MiB;
PDFs to 10 pages; images and rendered PDF pages to 8 megapixels. The response
includes the extracted fields and warnings for missing or inconsistent values.

## Local development

Requirements: Python 3.10+, [Ollama](https://ollama.com/), and a vision-capable
model such as `gemma3`.

```powershell
ollama pull gemma3
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:AI_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "gemma3"
$env:INVOICE_API_KEY = "local-development-secret"
.\.venv\Scripts\python.exe -m uvicorn invoice_agent.main:app --host 127.0.0.1 --port 8000
```

The API listens on localhost. Include `-H "X-API-Key: local-development-secret"`
when sending requests.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
