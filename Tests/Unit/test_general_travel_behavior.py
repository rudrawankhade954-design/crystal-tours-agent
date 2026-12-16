"""Regression tests for concise, general travel conversation behaviour."""

from __future__ import annotations

import re

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import AIProvider, GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    CrystalToursConversationEngine,
    detect_intent,
    extract_context,
)
from app.Services.knowledge import load_knowledge


def mock_engine() -> CrystalToursConversationEngine:
    return CrystalToursConversationEngine(
        store=InMemoryConversationStore(), provider=MockAIProvider()
    )


def sentence_count(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+(?:\s|$)", text.strip()) if part])


def test_system_prompt_is_a_general_travel_prompt() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    for term in ("Crystal Tours", "Mumbai Central East", "2007", "visa", "travel assistant"):
        assert term in prompt
    assert "prototype" in prompt


def test_system_prompt_requests_short_conversational_replies() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "default to 2-5 sentences" in prompt
    assert "at most one useful follow-up question" in prompt
    assert "full itinerary" in prompt
    assert "checklist" in prompt
    assert "Avoid headings" in prompt


def test_system_prompt_forbids_medical_and_unverified_advice() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "medical, vaccination or legal advice" in prompt
    assert "never guarantee a visa" in prompt
    assert "cannot perform a live check" in prompt
    assert "Do not present older model knowledge as current" in prompt


def test_hi_gets_a_short_natural_greeting() -> None:
    result = mock_engine().handle("greeting-client", "Hi")
    response = result["response"]

    assert "crystal tours" in response.casefold()
    assert "WhatsApp is disconnected" in response
    assert "no customer data is written to disk" in response.casefold()
    assert "What are you planning" in response
    assert sentence_count(response) <= 5
    assert "COVID" not in response.casefold()


def test_visible_greetings_do_not_use_a_religious_salaam() -> None:
    mock_reply = MockAIProvider().generate(
        "Hi", "greeting", {}, load_knowledge(), "initial"
    )

    assert "hello" in mock_reply.casefold()
    assert "namaste" not in mock_reply.casefold()
    assert "assalamu alaikum" not in AIProvider.NEW_CONVERSATION_MESSAGE.casefold()


@pytest.mark.parametrize(
    ("message", "expected_detail", "allowed_intents"),
    [
        (
            "I want a 7 day tour package to Kashmir in March",
            "Jammu & Kashmir",
            {"appointment", "services", "packages"},
        ),
        (
            "Do you book flights to Dubai?",
            "Flight ticketing",
            {"appointment", "services"},
        ),
        ("Do you handle Dubai visas?", "Visa assistance", {"visa", "appointment"}),
        ("I need a hotel in Goa", "Hotel booking", {"appointment", "services"}),
        ("Can you arrange an airport transfer?", "transfers", {"services"}),
    ],
)
def test_services_and_packages_are_handled_conversationally(
    message: str, expected_detail: str, allowed_intents: set[str]
) -> None:
    result = mock_engine().handle("service-" + expected_detail, message)
    response = result["response"]

    assert expected_detail in response
    assert result["intent"] in allowed_intents
    assert "COVID" not in response.casefold()
    assert sentence_count(response) <= 6


def test_service_and_location_context_is_extracted() -> None:
    context = extract_context("I want a tour package to Kerala in March from Mumbai")

    assert context["service"] == "Tour package"
    assert context["destination"] == "Kerala"
    assert context["date"] == "March"
    assert context["location"] == "Mumbai"

    assert detect_intent("I want a tour package to Kerala in March") == "packages"
    assert detect_intent("I'd like to book a package") == "appointment"


def test_package_price_question_says_no_price_is_published() -> None:
    result = mock_engine().handle(
        "price-client", "Do you have the 7 day Kashmir package? What is the price?"
    )
    response = result["response"]

    assert "do not publish package prices" in response.casefold()
    assert "cannot" in response.casefold()
    assert "available at" not in response.casefold()
    assert "\u20b9" not in response


def test_appointment_request_is_not_a_booking_claim() -> None:
    result = mock_engine().handle(
        "appointment-client",
        "I'd like to book a 7 day tour package to Kashmir for March.",
    )
    response = result["response"]

    assert result["intent"] == "appointment"
    assert "cannot" in response.casefold()
    assert "confirm a booking" in response.casefold()
    assert "website" in response.casefold()
    assert "whatsapp" in response.casefold()


def test_visa_question_does_not_promise_approval() -> None:
    result = mock_engine().handle("visa-client", "Can you get me a visa?")

    assert result["intent"] == "visa"
    response = result["response"].casefold()
    assert "authorities" in response
    assert "cannot" in response
    assert "visa is approved" not in response


def test_payment_question_does_not_invent_terms() -> None:
    result = mock_engine().handle("payment-client", "Can I pay by UPI?")

    assert result["intent"] == "payment"
    response = result["response"].casefold()
    assert "advance" in response
    assert "cannot take payments" in response


def test_cancellation_policy_is_quoted_with_caveat() -> None:
    result = mock_engine().handle("policy-client", "What is your cancellation policy?")

    assert result["intent"] == "policy"
    response = result["response"].casefold()
    assert "25% of the total package cost" in response
    assert "confirm" in response
    assert "this prototype" in response


def test_offer_question_does_not_invent_a_discount() -> None:
    result = mock_engine().handle("offer-client", "Do you have any offers?")

    assert result["intent"] == "offers"
    response = result["response"].casefold()
    assert "15% off" in response
    assert "no terms" in response
    assert "confirm" in response


def test_default_responses_avoid_long_checklists() -> None:
    engine = mock_engine()
    prompts = [
        "Hi",
        "I want a 7 day tour package to Kashmir in March",
        "Do you book flights to Dubai?",
        "How much is the Kerala package?",
        "Can you get me a Dubai visa?",
    ]
    responses = [
        engine.handle(f"check-{index}", text)["response"]
        for index, text in enumerate(prompts)
    ]
    combined = "\n".join(responses).casefold()

    assert "covid" not in combined
    assert "vaccination" not in combined
    assert "\n-" not in combined
    for response in responses:
        assert sentence_count(response) <= 6
        assert len(response.split()) <= 90


def test_missing_details_are_asked_once_and_not_repeated() -> None:
    provider = MockAIProvider()
    profile = load_knowledge()

    partial = provider.generate(
        "ok",
        "unknown",
        {
            "traveller": "family",
            "service": "Tour package",
            "destination": "Kashmir",
            "date": "March",
        },
        profile,
        "collecting_details",
    )
    assert "a family traveller" in partial
    assert "Tour package" in partial
    assert "March" in partial
    assert "departure city" in partial
    assert "which package" not in partial.casefold()

    complete = provider.generate(
        "ok",
        "unknown",
        {
            "traveller": "family",
            "service": "Tour package",
            "destination": "Kashmir",
            "date": "March",
            "location": "Mumbai",
        },
        profile,
        "collecting_details",
    )
    assert "Tour package" in complete
    assert "March" in complete
    assert "Mumbai" in complete
    assert "could you also tell me" not in complete.casefold()
    assert "which package" not in complete.casefold()
    assert "budget" in complete.casefold() or "preferences" in complete.casefold()


def test_short_detail_reply_continues_the_enquiry_conversation() -> None:
    assert detect_intent("March") == "unknown"

    result = mock_engine().handle("detail-only", "March")

    assert result["intent"] == "appointment"
    assert result["context"]["date"] == "March"
    assert "march" in result["response"].casefold()
