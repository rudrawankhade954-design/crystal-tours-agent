# Crystal Tours AI Assistant

An isolated, WhatsApp-style conversational agent for **Crystal Tours**, a tour and
travel agency at 8th Floor, Office No. 10R, Navjivan Commercial Building No. 03,
Dr. D. B. Marg, Mumbai Central East, Mumbai 400008. The agency was established
in 2007 and offers domestic and international tour packages, flight ticketing,
hotel bookings, visa assistance and transfers.

This is a **prototype demonstration**. It is not connected to the brand's live
WhatsApp, booking, payment or reservation systems, and it cannot confirm prices,
seat or room availability, visa outcomes, bookings or payments.

## What it does

- Holds a natural, conversation-first chat with real conversation history.
- Answers general travel questions separately from verified business facts.
- Keeps replies short (normally 2-5 sentences, one follow-up question).
- Uses an in-memory conversation store only: no customer data is written to disk.
- Runs in deterministic mock mode until **Crystal Tours-specific** Groq values
  are configured.
- Shows provenance for every business fact in `data/knowledge/`.

## Business facts

All business-specific claims come from `data/knowledge/business.json`, with
source URLs and access dates in `data/knowledge/sources.json` and
`data/knowledge/evidence_ledger.json`. The official website
(https://crystaltour.in) was reviewed on 2026-12-13.

Key details:

- Office: 8th Floor, Office No. 10R, Navjivan Commercial Building No. 03,
  Dr. D. B. Marg, Mumbai Central East, Mumbai 400008
- Phone: +91 9833971777 and +91 7700041742
- WhatsApp: +91 7208671777 and +91 7700041742 are listed on the Contact page;
  the site footer labels +91 7700041742 and +91 9833971777 as phone and WhatsApp
- Email: bookings.crystaltour@gmail.com
- Instagram: https://www.instagram.com/crystaltours_/
- Facebook: https://www.facebook.com/people/Crystal-Tours/100054353478411/
- Hours: Monday to Saturday, 09:00 AM to 07:00 PM; Sunday closed (confirm before
  visiting)
- Services: domestic and international tour packages, flight ticketing, hotel
  bookings, visa assistance, local and international transfers, personalised
  itineraries
- Domestic destinations listed: Andaman & Nicobar Island, Goa, Gujarat, Himachal
  Pradesh, Hyderabad, Jammu & Kashmir, Karnataka, Kerala, Leh-Ladakh, Madhya
  Pradesh, Maharashtra, North East, Orissa, Rajasthan, Sikkim, Tamil Nadu
- International destinations listed: Azerbaijan, Bali, Bhutan, Dubai, Malaysia,
  Maldives, Mauritius, Nepal, Singapore, Sri Lanka, Thailand, Vietnam
- Named packages with durations are listed (for example Vietnam Tour 07 Days /
  06 Nights, Kashmir Paradise Tour 07 Days / 06 Nights, Kerala Delight 08 Days /
  07 Nights, Whole of Rajasthan 12 Days / 11 Nights, Golden Triangle Tour 06 Days
  / 05 Nights)
- Inclusions on reviewed package pages: pick-up and drop, accommodation with
  breakfast and dinner as per itinerary, private vehicle as per itinerary, tolls,
  driver allowance and parking. Exclusions include GST, airfare, rail fare,
  ferries and helicopter rides, optional activities, guide and entrance fees,
  personal expenses and any upgrades
- Prices: **no package prices are published** on the reviewed pages; package
  pages show "Contact for further details", so every rate is quoted on enquiry
- Payment: 50% advance to confirm a booking, with the balance due 15 days before
  departure; no cheque payment on the day of departure
- Cancellation: 25% of the total package cost at 21-30 days before arrival, 50%
  at 15-21 days, 75% at 7-15 days, 100% within 7 days or for a no-show.
  Cancellation requests must be emailed between 10:00 AM and 6:00 PM, and
  individual hotels may apply stricter terms
- Offers: package pages display a "15% off on all booking" banner, but no terms,
  eligibility rules, exclusions or end date are published

The assistant must not invent any price, discount, offer, availability, visa
outcome, itinerary inclusion or policy, and must tell the customer that Crystal
Tours confirms final pricing and availability directly.

## Safety rules

- No invented prices, discounts, offers, availability, inclusions, policies,
  contact details, booking statuses, visa outcomes or callbacks.
- A customer's own budget, dates and departure city are treated as enquiry
  context, never as a business price or confirmation.
- If no currency is stated, the assistant asks which currency instead of
  assuming one.
- No medical, vaccination or legal advice; health and document questions are
  referred to the traveller's doctor or the authorities.
- No false handoff: the assistant cannot forward an enquiry to a person.
- Provider errors are reported honestly; mock text is never substituted for a
  failed live AI response.
- Hours are quoted with a caveat and never presented as live status.

## Project layout

```
crystal-tours-agent/
  main.py                       FastAPI app, health check, static hosting
  app/
    API/chat.py                 HTTP and WebSocket chat endpoints
    API/whatsapp.py             Disabled WhatsApp integration stub
    Core/config.py              Settings and environment handling
    Core/memory_store.py        Bounded in-memory conversation store
    Models/business.py          Provenance-labelled knowledge models
    Services/ai_provider.py     Mock and optional Groq providers, guardrails
    Services/conversation_engine.py  Intent, context and reply orchestration
    Services/knowledge.py       Knowledge loaders
  data/knowledge/               Business facts, sources and evidence ledger
  static/                       Chat interface
  Tests/                        Unit and integration tests
  render.yaml                   Render Blueprint (autoDeploy: false)
```

## Run locally

```powershell
cd crystal-tours-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8023
```

`.env` keeps `AI_PROVIDER_MODE=auto`, so the Groq key is used whenever it is
present. To force deterministic offline replies for a demo, set
`$env:AI_PROVIDER_MODE = "mock"` in that terminal before starting the app.

Open http://127.0.0.1:8023. Localhost is only for development; deployment
targets Render directly.

### Check whether the AI is actually connected

- The chat header shows **AI connected** when Groq is active, or
  **Mock demo mode - AI not connected** when it is not.
- `GET /health` reports `ai_provider_mode`, `provider_status` and
  `groq_configured`.
- If you see mock mode in a deployment, the server is missing `GROQ_API_KEY` or
  `GROQ_MODEL`. Add them in the Render dashboard and redeploy. The app never
  pretends mock replies are AI output.

## Run the tests

```powershell
python -m pytest -q
```

Tests never call a real AI provider and never spend API credits.

## Provider configuration

The default `AI_PROVIDER_MODE=auto` uses Groq only when **both** `GROQ_API_KEY`
and `GROQ_MODEL` are set; otherwise it stays in deterministic mock mode.

The demo Groq key is stored in the local gitignored `.env` (and in the Render
dashboard), never in the repository. For a real client, use a separate API key.

## Render deployment

See `DEPLOY_RENDER.md`. The blueprint sets `autoDeploy: false`, so no release
happens without an explicit human action.

## Limitations

- No live WhatsApp connection.
- No booking, payment or provider API access.
- No persistent customer storage.
- Website content can change at any time and is not a live quote.
