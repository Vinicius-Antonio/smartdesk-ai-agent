# SmartDesk AI Agent

Orquestrador de Atendimento Conversacional Omnichannel construído em **Python 3.11+**, **FastAPI** e **Google Gemini (`google-genai`)**, simulando o núcleo decisório de um Contato Inteligente (estilo plataforma Blip).

O sistema recebe mensagens via webhook, classifica a intenção do usuário com **Structured Outputs**, aplica **Guardrails**, responde dúvidas de políticas usando **RAG** sobre arquivos Markdown, consulta pedidos em um ERP simulado via **Function Calling (Tools)** e realiza **Human Handoff** automático com resumo estruturado da conversa.

---

## Arquitetura & Fluxo de Decisão

```mermaid
flowchart TD
    A["POST /webhook/message"] --> B{"Sessão em HUMAN_HANDOFF?"}
    B -- "Sim" --> C["Retorna aviso imediato sem acionar LLM"]
    B -- "Não" --> D["Router / Classificador de Intenção + Guardrails"]

    D --> E{"Intenção / Sentimento"}
    E -- "SAUDACAO" --> S["Resposta de boas-vindas + Menu"]
    E -- "DUVIDA_POLITICA" --> G["Pipeline RAG: Busca em /docs/*.md"]
    E -- "CONSULTA_TRANSACIONAL" --> H["Pipeline Tools: Function Calling mock_erp"]
    E -- "FORA_DE_ESCOPO" --> F["Bloqueio Guardrail + Incrementa Fallback"]
    E -- "RECLAMACAO_CRITICA / PEDIDO_HUMANO / FRUSTRADO" --> I["Aciona Human Handoff"]

    G --> J{"Score >= 0.55?"}
    J -- "Não" --> F
    J -- "Sim" --> K["Resposta fundamentada com citação da fonte"]

    H --> L["Executa Tool -> Recebe JSON -> Formata resposta"]

    F --> M{"Fallbacks >= 2?"}
    M -- "Sim" --> I
    M -- "Não" --> N["Solicita reformulação"]

    I --> O["Status = HUMAN_HANDOFF + Gera HandoffSummary"]

    S & K & L & N & O & C --> P["Persiste turno no SQLite + Retorna JSON com Telemetria"]
```

---

## Stack Tecnológica

- **API & Web:** FastAPI + Uvicorn + Pydantic v2 (`pydantic-settings`)
- **IA Generativa:** `google-genai` (`gemini-2.5-flash` para raciocínio/Structured Outputs/Tools e `text-embedding-004` para embeddings)
- **RAG Leve:** Chunking por seções `##` em `/docs/*.md`, cache local em JSON (`docs_embeddings.json` validado por hash SHA-256) e similaridade de cosseno via `numpy`
- **Persistência de Sessão:** SQLite nativo (`sessions` e `messages`)
- **Qualidade & Containers:** `pytest`, `httpx`, `ruff`, `Dockerfile` e `docker-compose.yml`

---

## Como Executar Localmente

### 1. Configurar ambiente virtual e dependências

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configurar variáveis de ambiente

```powershell
Copy-Item .env.example .env
# Edite o .env e informe sua GEMINI_API_KEY
```

### 3. Subir a API FastAPI

```powershell
uvicorn app.main:app --reload --port 8000
```

Documentação interativa disponível em:
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

---

## Execução com Docker

```bash
cp .env.example .env
# Informe sua GEMINI_API_KEY no arquivo .env
docker compose up --build
```

---

## Executando os Testes Automatizados

Toda a suíte `pytest` utiliza mocks determinísticos para a API do Gemini e banco SQLite isolado por teste:

```powershell
pytest -v
ruff check .
```

---

## Exemplos de Uso (`cURL`)

### 1. Saudação Inicial
```bash
curl -X POST http://127.0.0.1:8000/webhook/message \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "5511999990001",
    "user_name": "Maria",
    "message": "Oi, tudo bem?"
  }'
```

### 2. Dúvida de Política (RAG com citação de fonte)
```bash
curl -X POST http://127.0.0.1:8000/webhook/message \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "5511999990001",
    "user_name": "Maria",
    "message": "Qual o prazo para devolver uma compra por arrependimento?"
  }'
```

### 3. Consulta Transacional (Tools / `mock_erp`)
Pedidos disponíveis no mock: `1001` (Em trânsito), `1002` (Entregue) e `1003` (Aguardando pagamento).
```bash
curl -X POST http://127.0.0.1:8000/webhook/message \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "5511999990001",
    "user_name": "Maria",
    "message": "Onde está meu pedido 1001?"
  }'
```

### 4. Consultar Histórico e Resetar Sessão
```bash
curl http://127.0.0.1:8000/sessions/5511999990001
curl -X POST http://127.0.0.1:8000/sessions/5511999990001/reset
```
