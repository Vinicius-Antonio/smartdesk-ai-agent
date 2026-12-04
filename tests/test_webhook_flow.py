"""Testes de integração ponta a ponta para os fluxos do webhook e sessões."""

from types import SimpleNamespace

from app.schemas.chat import HandoffSummary, IntentClassification


def test_webhook_greeting_flow(test_client_with_mocks) -> None:
    client, fake_client, _, _ = test_client_with_mocks
    fake_client.models.generate_responses.append(
        SimpleNamespace(
            parsed=IntentClassification(
                intent="SAUDACAO",
                confidence=0.98,
                extracted_entity=None,
                sentiment="POSITIVO",
                reasoning="Saudação inicial.",
            ),
            text="",
        )
    )

    response = client.post(
        "/webhook/message",
        json={"session_id": "5511999990001", "user_name": "Ana", "message": "Olá!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "BOT"
    assert "Ana" in data["reply"]
    assert data["telemetry"]["pipeline_used"] == "RULE_BASED"
    assert data["telemetry"]["handoff_triggered"] is False


def test_webhook_rag_flow_cites_source_document(test_client_with_mocks) -> None:
    client, fake_client, _, _ = test_client_with_mocks
    fake_client.models.embed_vectors = {"troca": [1.0, 0.0, 0.0]}
    fake_client.models.generate_responses.extend(
        [
            SimpleNamespace(
                parsed=IntentClassification(
                    intent="DUVIDA_POLITICA",
                    confidence=0.95,
                    extracted_entity=None,
                    sentiment="NEUTRO",
                    reasoning="Pergunta sobre política de troca.",
                ),
                text="",
            ),
            SimpleNamespace(
                text="O prazo de devolução é de 7 dias corridos com lacre intacto (politica_trocas.md)."
            ),
        ]
    )

    response = client.post(
        "/webhook/message",
        json={
            "session_id": "5511999990002",
            "user_name": "Bruno",
            "message": "Como funciona a troca por arrependimento?",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "BOT"
    assert data["telemetry"]["pipeline_used"] == "RAG"
    assert data["telemetry"]["source_document"] == "politica_trocas.md"
    assert "politica_trocas.md" in data["reply"]


def test_webhook_tools_flow_valid_and_invalid_orders(test_client_with_mocks) -> None:
    client, fake_client, _, _ = test_client_with_mocks

    # Pedido válido 1001
    fake_client.models.generate_responses.extend(
        [
            SimpleNamespace(
                parsed=IntentClassification(
                    intent="CONSULTA_TRANSACIONAL",
                    confidence=0.97,
                    extracted_entity="1001",
                    sentiment="NEUTRO",
                    reasoning="Consulta do pedido 1001.",
                ),
                text="",
            ),
            SimpleNamespace(
                function_calls=[
                    SimpleNamespace(
                        name="consultar_status_pedido",
                        args={"order_id": "1001"},
                    )
                ],
                text="",
            ),
            SimpleNamespace(
                text="Seu pedido 1001 (Teclado Mecânico) está Em trânsito pela Loggi, com previsão para 08/12/2026."
            ),
        ]
    )

    resp_valid = client.post(
        "/webhook/message",
        json={
            "session_id": "5511999990003",
            "user_name": "Carla",
            "message": "Qual o status do pedido 1001?",
        },
    )
    assert resp_valid.status_code == 200
    assert resp_valid.json()["telemetry"]["pipeline_used"] == "TOOLS"
    assert "1001" in resp_valid.json()["reply"]

    # Pedido inválido 9999
    fake_client.models.generate_responses.extend(
        [
            SimpleNamespace(
                parsed=IntentClassification(
                    intent="CONSULTA_TRANSACIONAL",
                    confidence=0.93,
                    extracted_entity="9999",
                    sentiment="NEUTRO",
                    reasoning="Consulta do pedido 9999.",
                ),
                text="",
            ),
            SimpleNamespace(
                function_calls=[
                    SimpleNamespace(
                        name="consultar_status_pedido",
                        args={"order_id": "9999"},
                    )
                ],
                text="",
            ),
            lambda kwargs: SimpleNamespace(
                text=(
                    "Não encontramos o pedido 9999."
                    if "Pedido não encontrado" in kwargs["contents"]
                    else "Erro"
                )
            ),
        ]
    )

    resp_invalid = client.post(
        "/webhook/message",
        json={
            "session_id": "5511999990003",
            "user_name": "Carla",
            "message": "E o pedido 9999?",
        },
    )
    assert resp_invalid.status_code == 200
    assert "Não encontramos o pedido 9999." in resp_invalid.json()["reply"]


def test_webhook_guardrail_and_handoff_after_two_fallbacks_and_reset(
    test_client_with_mocks,
) -> None:
    client, fake_client, _, _ = test_client_with_mocks
    session_id = "5511999990004"

    def _out_of_scope_response() -> SimpleNamespace:
        return SimpleNamespace(
            parsed=IntentClassification(
                intent="FORA_DE_ESCOPO",
                confidence=0.99,
                extracted_entity=None,
                sentiment="NEUTRO",
                reasoning="Assunto fora do escopo de e-commerce.",
            ),
            text="",
        )

    # 1º fallback -> bloqueio guardrail, permanece em BOT
    fake_client.models.generate_responses.append(_out_of_scope_response())
    r1 = client.post(
        "/webhook/message",
        json={
            "session_id": session_id,
            "user_name": "Diego",
            "message": "Qual a previsão do tempo em Tóquio?",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "BOT"
    assert d1["telemetry"]["pipeline_used"] == "GUARDRAIL"
    assert d1["telemetry"]["fallback_count"] == 1
    assert d1["telemetry"]["handoff_triggered"] is False

    # 2º fallback -> aciona HUMAN_HANDOFF e gera HandoffSummary
    fake_client.models.generate_responses.extend(
        [
            _out_of_scope_response(),
            SimpleNamespace(
                parsed=HandoffSummary(
                    customer_name="Diego",
                    main_issue="Cliente enviou duas solicitações fora do escopo automatizado.",
                    collected_entities=[],
                    sentiment="NEUTRO",
                    suggested_action="Realizar triagem inicial com atendente humano.",
                ),
                text="",
            ),
        ]
    )
    r2 = client.post(
        "/webhook/message",
        json={
            "session_id": session_id,
            "user_name": "Diego",
            "message": "Me conte uma piada.",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "HUMAN_HANDOFF"
    assert d2["telemetry"]["pipeline_used"] == "HANDOFF"
    assert d2["telemetry"]["fallback_count"] == 2
    assert d2["telemetry"]["handoff_triggered"] is True
    assert d2["handoff_summary"]["customer_name"] == "Diego"

    # 3ª mensagem na mesma sessão não deve chamar o LLM
    calls_before_short_circuit = len(fake_client.models.generate_calls)
    r3 = client.post(
        "/webhook/message",
        json={
            "session_id": session_id,
            "user_name": "Diego",
            "message": "Tem alguém aí?",
        },
    )
    assert r3.status_code == 200
    assert r3.json()["status"] == "HUMAN_HANDOFF"
    assert len(fake_client.models.generate_calls) == calls_before_short_circuit

    # Consulta sessão e valida histórico
    session_resp = client.get(f"/sessions/{session_id}")
    assert session_resp.status_code == 200
    assert session_resp.json()["status"] == "HUMAN_HANDOFF"
    assert len(session_resp.json()["messages"]) == 4

    # Reset da sessão retorna para BOT
    reset_resp = client.post(f"/sessions/{session_id}/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["status"] == "BOT"
    assert reset_resp.json()["fallback_count"] == 0
    assert reset_resp.json()["messages"] == []
