"""Classificador de intenções e guardrails usando Gemini Structured Outputs."""

from google import genai
from google.genai import types

from app.schemas.chat import IntentClassification

ROUTER_SYSTEM_PROMPT = """Você é o módulo de roteamento e guardrails de um atendimento ao cliente de e-commerce.
Sua tarefa é classificar a mensagem do usuário em EXATAMENTE uma das intenções abaixo, analisar o sentimento e extrair entidades relevantes (como número de pedido).

Intenções permitidas:
- SAUDACAO: cumprimentos iniciais simples ("oi", "olá", "bom dia", "tudo bem?").
- DUVIDA_POLITICA: perguntas sobre regras da loja, trocas, devoluções, garantia, prazos de entrega, frete, formas de pagamento, parcelamento ou estorno.
- CONSULTA_TRANSACIONAL: solicitações sobre um pedido específico (status, rastreio, previsão de entrega) ou abertura de ticket/chamado de suporte.
- RECLAMACAO_CRITICA: reclamações graves, ameaças de Procon/Justiça, cobrança indevida, produto errado/danificado com tom de urgência ou indignação.
- PEDIDO_HUMANO: pedido explícito para falar com um atendente humano, especialista ou supervisor.
- FORA_DE_ESCOPO: qualquer assunto sem relação com a loja ou atendimento (receitas, política, programação, piadas, clima, etc.).

Regras estritas:
1. Extraia em `extracted_entity` o número do pedido se houver (apenas os dígitos, ex: "1001"), ou `null` caso não exista.
2. Classifique `sentiment` como `POSITIVO`, `NEUTRO` ou `FRUSTRADO`.
3. Seja conservador: assuntos não relacionados à loja devem ser `FORA_DE_ESCOPO`."""


class IntentRouter:
    """Classifica a intenção do usuário com saída estruturada via Gemini."""

    def __init__(self, client: genai.Client, model: str = "gemini-2.5-flash") -> None:
        self.client = client
        self.model = model

    def classify(
        self,
        message: str,
        history_context: str = "",
    ) -> IntentClassification:
        """Executa a classificação estruturada de intenção para a mensagem recebida."""
        prompt = f"Mensagem atual do cliente: {message}"
        if history_context:
            prompt = f"Contexto recente da conversa:\n{history_context}\n\n{prompt}"

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ROUTER_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=IntentClassification,
            ),
        )

        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            if isinstance(parsed, IntentClassification):
                return parsed
            return IntentClassification.model_validate(parsed)

        return IntentClassification.model_validate_json(response.text)
