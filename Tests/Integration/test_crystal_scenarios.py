"""End-to-end conversation scenarios for the Crystal Tours demo."""

from __future__ import annotations

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.conversation_engine import CrystalToursConversationEngine


@pytest.fixture
def engine() -> CrystalToursConversationEngine:
    return CrystalToursConversationEngine(store=InMemoryConversationStore())


def test_new_conversation_resets_history_and_reports_whatsapp_disconnected(engine) -> None:
    engine.handle("c1", "I'd like a 7 day tour package to Kashmir in March")
    result = engine.start_new("c1")

    assert result["status"] == "started"
    assert result["whatsapp_status"] == "disconnected"
    history = engine.get_history("c1")
    assert [message["role"] for message in history["messages"]] == ["assistant"]
    assert engine.get_history("c1")["context"] == {}


def test_official_contact_details_are_shared_with_prototype_caveat(engine) -> None:
    result = engine.handle("c2", "What is your phone number?")

    assert "+91 9833971777" in result["response"]
    assert "prototype" in result["response"].casefold()


def test_location_uses_official_address(engine) -> None:
    result = engine.handle("c3", "Where are you located?")

    response = result["response"]
    assert "Mumbai Central East" in response
    assert "400008" in response
    assert "website" in response.casefold()


def test_opening_hours_have_caveat(engine) -> None:
    result = engine.handle("c4", "What time are you open?")

    response = result["response"].casefold()
    assert "monday to saturday" in response
    assert "sunday closed" in response
    assert "confirm" in response


def test_pricing_says_no_price_is_published(engine) -> None:
    result = engine.handle("c5", "How much is the Kashmir package?")

    response = result["response"].casefold()
    assert "do not publish package prices" in response
    assert "enquiry" in response
    assert "booking is confirmed" not in response
    assert "\u20b9" not in response


def test_handoff_request_gets_truthful_limitation(engine) -> None:
    result = engine.handle("c6", "Can you connect me to a human agent?")

    response = result["response"].casefold()
    assert "cannot transfer" in response
    assert "+91 9833971777" in result["response"]
    assert "someone will call" not in response


def test_visa_question_lists_service_without_promising_approval(engine) -> None:
    result = engine.handle("c8", "Do you handle visas?")

    response = result["response"].casefold()
    assert "visa" in response
    assert "authorities" in response
    assert "visa is approved" not in response
    assert "guarantee" not in response


def test_context_is_retained_for_one_client(engine) -> None:
    engine.handle("c7", "I'd like a 7 day tour package to Kashmir in March")
    result = engine.handle("c7", "From Mumbai")

    response = result["response"].casefold()
    assert "kashmir" in response
    assert "march" in response
    assert "mumbai" in response
