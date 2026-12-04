"""Testes unitários do classificador de intenções e guardrails (`IntentRouter`)."""

from types import SimpleNamespace

from app.agent.router import IntentRouter
from app.schemas.chat import IntentClassification
from tests.conftest import FakeGenAIClient


def test_router_classifies_transactional_intent_with_entity(
    fake_genai_client: FakeGenAIClient,
) -> None:
    expected = IntentClassification(
        intent="CONSULTA_TRANSACIONAL",
        confidence=0.96,
        extracted_entity="1001",
        sentiment="NEUTRO",
        reasoning="Cliente perguntou sobre o andamento do pedido 1001.",
    )
    fake_genai_client.models.generate_responses.append(
        SimpleNamespace(parsed=expected, text="")
    )

    router = IntentRouter(client=fake_genai_client)  # type: ignore[arg-type]
    result = router.classify("Onde está meu pedido #1001?")

    assert result.intent == "CONSULTA_TRANSACIONAL"
    assert result.extracted_entity == "1001"
    assert result.confidence == 0.96
    assert result.sentiment == "NEUTRO"


def test_router_parses_json_text_when_parsed_attribute_is_none(
    fake_genai_client: FakeGenAIClient,
) -> None:
    json_payload = (
        '{"intent": "FORA_DE_ESCOPO", "confidence": 0.99, '
        '"extracted_entity": null, "sentiment": "NEUTRO", '
        '"reasoning": "Pergunta sobre receita culinária fora do escopo da loja."}'
    )
    fake_genai_client.models.generate_responses.append(
        SimpleNamespace(parsed=None, text=json_payload)
    )

    router = IntentRouter(client=fake_genai_client)  # type: ignore[arg-type]
    result = router.classify("Me passe uma receita de bolo de cenoura")

    assert result.intent == "FORA_DE_ESCOPO"
    assert result.extracted_entity is None


def test_router_detects_frustrated_sentiment_and_critical_complaint(
    fake_genai_client: FakeGenAIClient,
) -> None:
    expected = IntentClassification(
        intent="RECLAMACAO_CRITICA",
        confidence=0.94,
        extracted_entity="1002",
        sentiment="FRUSTRADO",
        reasoning="Cliente ameaçou acionar o Procon por produto danificado.",
    )
    fake_genai_client.models.generate_responses.append(
        SimpleNamespace(parsed=expected, text="")
    )

    router = IntentRouter(client=fake_genai_client)  # type: ignore[arg-type]
    result = router.classify(
        "Meu pedido 1002 veio quebrado e ninguém resolve, vou abrir reclamação no Procon!"
    )

    assert result.intent == "RECLAMACAO_CRITICA"
    assert result.sentiment == "FRUSTRADO"
    assert result.extracted_entity == "1002"
