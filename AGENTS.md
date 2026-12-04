# Plano de Especificação & Arquitetura: `smartdesk-ai-agent`

## 1. Visão Geral e Objetivo do Produto

Construir um **Orquestrador de Atendimento Conversacional Omnichannel** em Python (FastAPI) que simula o núcleo de um **Contato Inteligente** (estilo plataforma Blip). O sistema recebe mensagens via webhook, classifica a intenção do usuário com saída estruturada, decide de forma determinística entre responder via base de conhecimento (**RAG**), executar ações em sistemas externos (**Tools/Function Calling**), bloquear mensagens fora de escopo (**Guardrails**) ou transferir para um atendente humano (**Human Handoff**) com geração automática de resumo da conversa.

---

## 2. Stack Tecnológica & Restrições Estritas

* **Linguagem:** Python 3.11+
* **Framework Web:** FastAPI + Uvicorn
* **Validação e Contratos:** Pydantic v2 (`BaseModel`, `Literal`, `Field`)
* **SDK de IA:** `google-genai` (usando `gemini-2.5-flash` para baixa latência e suporte nativo a *Structured Outputs* e *Function Calling*)
* **Persistência de Sessão:** SQLite (`sqlite3` nativo ou `aiosqlite`) para manter estado, histórico de mensagens e contador de falhas (*fallbacks*) sem dependências pesadas.
* **Busca na Base de Conhecimento (RAG):** Busca semântica leve usando embeddings da API do Gemini (`text-embedding-004`) armazenados em memória/JSON local ou `numpy` (cosine similarity) lendo arquivos `.md` da pasta `/docs`. *Evite bancos vetoriais pesados para manter o setup rápido e reproduzível.*
* **Testes:** `pytest` + `httpx` (`TestClient`) com mocks das chamadas de LLM para garantir testes determinísticos e rápidos.
* **Containerização:** `Dockerfile` e `docker-compose.yml`.

---

## 3. Arquitetura do Sistema (Fluxo de Dados)

```mermaid
flowchart TD
    A[POST /webhook/message] --> B{Sessão em HUMAN_HANDOFF?}
    B -- Sim --> C[Retorna aviso: Aguardando atendente humano]
    B -- Não --> D[Router / Classificador de Intenção + Guardrails]
    
    D --> E{Intenção Detectada?}
    E -- FORA_DE_ESCOPO --> F[Resposta Padrão de Bloqueio + Incrementa Fallback]
    E -- DUVIDA_POLITICA --> G[Pipeline RAG: Busca em /docs/*.md]
    E -- CONSULTA_TRANSACIONAL --> H[Pipeline Tools: Function Calling mock_erp]
    E -- RECLAMACAO_CRITICA / PEDIDO_HUMANO --> I[Aciona Human Handoff]
    
    G --> J{Confiança / Resposta Encontrada?}
    J -- Não --> F
    J -- Sim --> K[Gera resposta fundamentada com citação da fonte]
    
    H --> L[Executa Tool -> Recebe JSON -> Formata Resposta]
    
    F --> M{Fallbacks >= 2?}
    M -- Sim --> I
    M -- Não --> N[Solicita reformulação / Oferece menu]
    
    I --> O[Altera status para HUMAN_HANDOFF + Gera Resumo Estruturado]
    
    K & L & N & O & C --> P[Salva turno no SQLite + Retorna JSON com Telemetria]

```

---

## 4. Estrutura de Diretórios

```text
smartdesk-ai-agent/
├── app/
│   ├── __init__.py
│   ├── main.py                 # App FastAPI, rotas e tratamento global de erros
│   ├── config.py               # Variáveis de ambiente (GEMINI_API_KEY, etc.) via pydantic-settings
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── chat.py             # Modelos Pydantic (WebhookRequest, WebhookResponse, IntentClassification, HandoffSummary)
│   ├── database/
│   │   ├── __init__.py
│   │   └── session_store.py    # CRUD SQLite: sessões, status (BOT | HUMAN_HANDOFF), histórico e fallback_count
│   ├── services/
│   │   ├── __init__.py
│   │   └── mock_erp.py         # Simulação de ERP/CRM (pedidos, status de entrega, abertura de ticket)
│   └── agent/
│       ├── __init__.py
│       ├── router.py           # Classificação de intenção e guardrails (Structured Output)
│       ├── rag.py              # Indexação e busca por similaridade nos arquivos /docs
│       ├── tools.py            # Definição e execução das ferramentas conectadas ao mock_erp
│       ├── handoff.py          # Lógica de transbordo e geração do resumo para o atendente
│       └── orchestrator.py     # Cérebro central que coordena o fluxo completo por turno
├── docs/
│   ├── politica_trocas.md      # Regras fictícias de troca e devolução (ex: prazo de 7 dias, lacre)
│   ├── prazos_entrega.md       # Regras de frete e prazos por região
│   └── formas_pagamento.md     # Regras de Pix, cartão e estorno
├── tests/
│   ├── __init__.py
│   ├── test_router.py          # Testes unitários de classificação e guardrails
│   ├── test_rag.py             # Testes da recuperação de documentos
│   └── test_webhook_flow.py    # Testes de integração ponta a ponta (RAG, Tools, Fallback -> Handoff)
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml              # Dependências e configurações do pytest/ruff
└── README.md                   # Documentação executiva com diagrama Mermaid e exemplos de cURL

```

---

## 5. Contratos de Dados (Schemas Pydantic)

O agente de IA deve implementar estes contratos exatos em `app/schemas/chat.py`:

```python
from typing import Literal, Optional, List
from pydantic import BaseModel, Field

IntentType = Literal[
    "DUVIDA_POLITICA",
    "CONSULTA_TRANSACIONAL",
    "RECLAMACAO_CRITICA",
    "PEDIDO_HUMANO",
    "SAUDACAO",
    "FORA_DE_ESCOPO"
]

class WebhookRequest(BaseModel):
    session_id: str = Field(..., description="Identificador único da conversa/cliente (ex: telefone)")
    user_name: str = Field(default="Cliente", description="Nome do usuário")
    message: str = Field(..., min_length=1, description="Texto enviado pelo usuário")

class IntentClassification(BaseModel):
    intent: IntentType
    confidence: float = Field(..., ge=0.0, le=1.0)
    extracted_entity: Optional[str] = Field(None, description="ID do pedido ou dado relevante extraído")
    sentiment: Literal["POSITIVO", "NEUTRO", "FRUSTRADO"]
    reasoning: str = Field(..., description="Breve justificativa da classificação")

class HandoffSummary(BaseModel):
    customer_name: str
    main_issue: str
    collected_entities: List[str]
    sentiment: str
    suggested_action: str

class TelemetryData(BaseModel):
    intent_detected: IntentType
    confidence: float
    pipeline_used: Literal["RULE_BASED", "RAG", "TOOLS", "HANDOFF", "GUARDRAIL"]
    source_document: Optional[str] = None
    fallback_count: int
    handoff_triggered: bool
    latency_ms: int

class WebhookResponse(BaseModel):
    session_id: str
    status: Literal["BOT", "HUMAN_HANDOFF"]
    reply: str
    handoff_summary: Optional[HandoffSummary] = None
    telemetry: TelemetryData

```

---

## 6. Regras de Negócio e Comportamento dos Módulos

1. **Banco de Dados Mockado (`app/services/mock_erp.py`):**
* Deve conter um dicionário em memória com pelo menos 3 pedidos de exemplo:
* `"1001"`: Status `"Em trânsito"`, Transportadora `"Loggi"`, Previsão `"08/12/2026"`, Item `"Teclado Mecânico"`.
* `"1002"`: Status `"Entregue"`, Data entrega `"01/12/2026"`, Item `"Monitor 27"`.
* `"1003"`: Status `"Aguardando pagamento"`, Item `"Mouse Sem Fio"`.


* Função `get_order_status(order_id: str) -> dict`: retorna dados do pedido ou `{"error": "Pedido não encontrado"}`.
* Função `create_support_ticket(session_id: str, reason: str) -> dict`: gera um protocolo aleatório (ex: `TKT-8492`) e retorna confirmação.


2. **Controle de Sessão (`app/database/session_store.py`):**
* Tabela `sessions`: `session_id (TEXT PK)`, `status (TEXT)`, `fallback_count (INT)`, `updated_at (TEXT)`.
* Tabela `messages`: `id (INT PK AUTOINCREMENT)`, `session_id (TEXT)`, `role (TEXT: 'user' | 'assistant')`, `content (TEXT)`, `created_at (TEXT)`.
* Se `status == "HUMAN_HANDOFF"`, novas mensagens não devem acionar o LLM; devem retornar imediatamente que o atendimento já está na fila humana (a menos que seja chamado um endpoint `POST /sessions/{session_id}/reset` para reiniciar a demo).


3. **RAG (`app/agent/rag.py`):**
* Ao iniciar a aplicação (evento `lifespan` do FastAPI), lê todos os arquivos `.md` de `/docs`, divide por seções (`##`), gera os embeddings uma única vez e salva em cache local (`docs_embeddings.json`) para economizar chamadas de API.
* Na consulta, calcula a similaridade de cosseno. Se o score máximo for `< 0.55`, considera que a informação não existe na base (evitando alucinação) e aciona o fluxo de *Fallback*.
* Se encontrar trecho relevante, passa o contexto para o Gemini com a instrução estrita: *"Responda apenas com base no contexto fornecido. Cite o nome do documento fonte."*


4. **Transbordo Humano (`app/agent/handoff.py`):**
* Acionado imediatamente se: `intent in ["RECLAMACAO_CRITICA", "PEDIDO_HUMANO"]` OU `sentiment == "FRUSTRADO"` OU `fallback_count >= 2`.
* Lê as últimas 10 mensagens da sessão no SQLite e solicita ao Gemini um `HandoffSummary` estruturado para exibir no payload da resposta.



---

## 7. Roteiro de Execução em Sprints (Prompts prontos para o seu Agente)

Execute o desenvolvimento em **4 passos sequenciais** para evitar que o agente de código gere arquivos incompletos ou com erros de importação:

* **Passo 1 (Fundação & Dados):**
> *"Crie a estrutura inicial do projeto `smartdesk-ai-agent` com `pyproject.toml`, `.env.example`, `app/config.py`, `app/schemas/chat.py`, `app/database/session_store.py`, `app/services/mock_erp.py` e os 3 arquivos Markdown da pasta `/docs` com regras realistas de e-commerce. Garanta tipagem estrita e docstrings."*


* **Passo 2 (Módulos de IA — Router, RAG, Tools e Handoff):**
> *"Implemente os módulos dentro de `app/agent/` (`router.py`, `rag.py`, `tools.py` e `handoff.py`) usando o SDK oficial `google-genai`. Use Structured Outputs para o Router e o HandoffSummary, e implemente cache de embeddings em disco no `rag.py`."*


* **Passo 3 (Orquestrador & API FastAPI):**
> *"Implemente `app/agent/orchestrator.py` integrando o fluxo completo (Sessão -> Router -> RAG/Tools/Guardrail -> Fallback -> Handoff) e crie os endpoints em `app/main.py` (`POST /webhook/message`, `GET /sessions/{session_id}`, `POST /sessions/{session_id}/reset` e `GET /health`)."*


* **Passo 4 (Testes Automatizados, Docker & Documentação):**
> *"Crie a suíte de testes em `tests/` usando `pytest` com mocks para o Gemini validando todos os fluxos (RAG, consulta de pedido válido/inválido, bloqueio de guardrail e transbordo após 2 fallbacks). Adicione `Dockerfile`, `docker-compose.yml` e um `README.md` completo com diagrama Mermaid e exemplos de uso."*



---
