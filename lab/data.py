"""Synthetic corpus for a fictional B2B used-car auction platform, "LaneMarket".

Three document families, chosen because each stresses retrieval differently:
- contract: long numbered legal clauses (chunking, Q3)
- faq: short natural-language Q&A (dense retrieval shines on paraphrases, Q4)
- report: vehicle condition reports full of IDs, VINs, plates, names (BM25 shines on
  exact tokens, Q4; PII redaction, Q18)

The eval set mixes all three so hybrid search has something to prove.
Swap this file for your own data (e.g. internal docs) once the labs make sense.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Document:
    id: str
    title: str
    text: str
    type: str
    metadata: dict = field(default_factory=dict)


CONTRACT = """LANEMARKET BUYER TERMS AND CONDITIONS

1. DEFINITIONS
1.1 "Platform" means the LaneMarket online auction service.
1.2 "Buyer" means a professional trader registered on the Platform with a verified VAT number.
1.3 "Hammer Price" means the final winning bid amount, excluding fees and VAT.
1.4 "Condition Report" means the inspection document published with each Vehicle.

2. REGISTRATION AND ELIGIBILITY
2.1 Only professional traders may register. Consumers are not eligible to buy on the Platform.
2.2 The Buyer must provide a valid VAT number, company registration and an authorised signatory.
2.3 LaneMarket may suspend any account that provides false information, without notice.

3. BIDDING
3.1 Every bid is binding and cannot be withdrawn once placed.
3.2 Automatic proxy bids are executed in increments of EUR 50 up to the Buyer's maximum.
3.3 If a bid is placed in the final 60 seconds of an auction, the auction is extended by 60 seconds.
3.4 The seller may set a reserve price. If the reserve is not met, the sale is subject to seller approval within 48 hours.

4. FEES AND PAYMENT
4.1 A buyer fee of 2.5 percent of the Hammer Price applies, with a minimum fee of EUR 150.
4.2 Payment of the full amount must be received within 3 business days of the auction end.
4.3 Late payment incurs interest of 1 percent per month and a fixed administrative charge of EUR 75.
4.4 If payment is not received within 10 business days, LaneMarket may cancel the sale and charge a cancellation fee of 10 percent of the Hammer Price.

5. COLLECTION AND TRANSPORT
5.1 The Buyer must collect the Vehicle within 7 calendar days after payment is confirmed.
5.2 After 7 days, storage costs of EUR 15 per day apply.
5.3 LaneMarket transport may be booked at checkout; delivery time is typically 5 to 10 business days.

6. VEHICLE CONDITION AND CLAIMS
6.1 Vehicles are sold as described in the Condition Report.
6.2 The Buyer may file a claim for damage not disclosed in the Condition Report within 48 hours of collection.
6.3 Claims for mechanical defects are accepted only for engine, gearbox and differential, and only if the odometer reading is below 150,000 km.
6.4 Cosmetic damage below EUR 300 per panel does not qualify for a claim.
6.5 Accepted claims are settled by repair cost compensation or, at LaneMarket's discretion, cancellation of the sale.

7. DOCUMENTS
7.1 Registration documents are dispatched after full payment, typically within 5 business days.
7.2 For cross-border sales, the Buyer is responsible for re-registration in the destination country.

8. LIABILITY
8.1 LaneMarket's total liability is limited to the buyer fee paid for the relevant Vehicle.
8.2 LaneMarket is not liable for indirect or consequential loss, including loss of profit.

9. DATA PROTECTION
9.1 Personal data is processed in accordance with the GDPR.
9.2 Seller personal data shown in documents must not be used for any purpose other than completing the transaction.

10. GOVERNING LAW
10.1 These terms are governed by Belgian law. The courts of Brussels have exclusive jurisdiction.
"""

FAQS = [
    ("How do I reset my password?", "Use the 'Forgot password' link on the login page. A reset link valid for 30 minutes is emailed to you."),
    ("Can private individuals buy cars?", "No. Only registered professional traders with a valid VAT number can buy on LaneMarket."),
    ("When will I receive the car papers?", "Registration documents are sent once full payment is received, usually within five business days."),
    ("What happens if I pay late?", "Late payment costs 1% interest per month plus a EUR 75 administrative charge. After 10 business days the sale can be cancelled."),
    ("Why did the auction end later than scheduled?", "Bids in the last 60 seconds extend the auction by another 60 seconds to give everyone a fair chance."),
    ("How do I report hidden damage?", "File a claim in your dashboard within 48 hours of collecting the vehicle, with photos of the undisclosed damage."),
    ("Can I cancel a bid by mistake?", "Bids are binding and cannot be withdrawn. Contact support immediately if you believe there was a technical error."),
    ("How much is the buyer fee?", "The buyer fee is 2.5% of the hammer price with a minimum of EUR 150."),
    ("Do you deliver vehicles?", "Yes, LaneMarket transport can be booked at checkout. Delivery usually takes 5 to 10 business days."),
    ("What does 'subject to seller approval' mean?", "The reserve price was not reached, so the seller has 48 hours to accept or reject your highest bid."),
    ("How long can I leave the car at the compound?", "You have 7 calendar days after payment confirmation. After that, storage costs EUR 15 per day."),
    ("Is the gearbox covered if it fails?", "Mechanical claims cover engine, gearbox and differential, but only for vehicles under 150,000 km."),
    ("How do proxy bids work?", "Set a maximum and the platform bids for you in EUR 50 steps until your maximum is reached."),
    ("Which law applies to my purchase?", "Belgian law applies and Brussels courts have exclusive jurisdiction."),
    ("Small scratches were not in the report, can I claim?", "Cosmetic damage below EUR 300 per panel is not eligible for a claim."),
    ("How do I change my company VAT number?", "Go to Account > Company details and upload the new VAT certificate; changes are verified within one business day."),
    ("Can I export a car to another country?", "Yes. For cross-border purchases you are responsible for re-registering the vehicle in the destination country."),
    ("What is LaneMarket's liability if something goes wrong?", "Liability is capped at the buyer fee you paid for that vehicle, and excludes indirect losses such as lost profit."),
]

MAKES = [("Volkswagen", "Golf"), ("BMW", "320d"), ("Peugeot", "308"), ("Renault", "Clio"), ("Audi", "A4"),
         ("Toyota", "Corolla"), ("Skoda", "Octavia"), ("Ford", "Transit"), ("Mercedes", "Sprinter"), ("Volvo", "XC60")]
DAMAGES = ["scratch on rear bumper", "dent on driver door", "cracked windscreen", "worn front tyres",
           "stone chips on bonnet", "missing service book", "warning light: engine management",
           "clutch slipping on test drive", "no visible damage", "curb rash on two alloy wheels"]
FIRST = ["Jan", "Sofie", "Pieter", "Emma", "Luc", "Marie", "Tom", "Lotte", "Koen", "Anke"]
LAST = ["Peeters", "Janssens", "Maes", "Jacobs", "Mertens", "Willems", "Claes", "Goossens", "Wouters", "De Smet"]


def _vin(rng: random.Random) -> str:
    chars = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
    return "WVW" + "".join(rng.choice(chars) for _ in range(14))


def make_reports(n: int = 15, seed: int = 7) -> list[Document]:
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        make, model = MAKES[i % len(MAKES)]
        vin = _vin(rng)
        plate = f"{rng.randint(1, 2)}-{''.join(rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ') for _ in range(3))}-{rng.randint(100, 999)}"
        km = rng.randint(20_000, 240_000)
        year = rng.randint(2014, 2023)
        dmg = rng.sample(DAMAGES, 2)
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        email = f"{fn.lower()}.{ln.lower().replace(' ', '')}@example-dealer.be"
        phone = f"+32 4{rng.randint(70, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
        lot = f"LM-{24000 + i}"
        text = (
            f"Condition report for lot {lot}. {year} {make} {model}, VIN {vin}, plate {plate}. "
            f"Odometer: {km:,} km. Findings: {dmg[0]}; {dmg[1]}. "
            f"Seller contact: {fn} {ln}, {email}, {phone}. "
            f"Inspection grade: {rng.choice(['A', 'B', 'C', 'D'])}."
        )
        docs.append(Document(id=f"report-{i:02d}", title=f"Condition report {lot}", text=text, type="report",
                             metadata={"lot": lot, "vin": vin, "plate": plate, "km": km, "make": make, "model": model}))
    return docs


def load_corpus() -> list[Document]:
    docs = [Document(id="contract", title="Buyer Terms and Conditions", text=CONTRACT, type="contract")]
    docs += [Document(id=f"faq-{i:02d}", title=q, text=f"Q: {q}\nA: {a}", type="faq") for i, (q, a) in enumerate(FAQS)]
    docs += make_reports()
    return docs


def load_eval_set() -> list[dict]:
    """Questions with gold evidence. `gold` = substrings that must appear in a retrieved chunk.

    Using evidence substrings (not chunk ids) keeps the eval valid when you change the
    chunker, which is exactly the experiment Q3 asks you to run.
    """
    reports = make_reports()
    r3, r7 = reports[3], reports[7]
    return [
        {"q": "What is the minimum buyer fee?", "gold": ["minimum fee of EUR 150"], "answer": "EUR 150", "kind": "contract"},
        {"q": "How many days do I have to pay after the auction?", "gold": ["within 3 business days"], "answer": "3 business days", "kind": "contract"},
        {"q": "Can a consumer purchase a vehicle?", "gold": ["Consumers are not eligible"], "answer": "No", "kind": "paraphrase"},
        {"q": "my bid went through by accident, can I take it back", "gold": ["cannot be withdrawn"], "answer": "No, bids are binding", "kind": "paraphrase"},
        {"q": "What does storage cost after the free period?", "gold": ["EUR 15 per day"], "answer": "EUR 15 per day", "kind": "contract"},
        {"q": "Is a gearbox failure on a car with 180,000 km covered?", "gold": ["below 150,000 km"], "answer": "No, only below 150,000 km", "kind": "reasoning"},
        {"q": "Deadline to report undisclosed damage?", "gold": ["within 48 hours of collection"], "answer": "48 hours after collection", "kind": "contract"},
        {"q": "What is the cancellation fee if I never pay?", "gold": ["cancellation fee of 10 percent"], "answer": "10% of the hammer price", "kind": "contract"},
        {"q": "Which courts handle disputes?", "gold": ["courts of Brussels"], "answer": "Brussels", "kind": "contract"},
        {"q": "Why was the auction extended?", "gold": ["extended by 60 seconds"], "answer": "A bid in the final 60 seconds", "kind": "paraphrase"},
        {"q": "Can I claim for a small scratch worth EUR 120?", "gold": ["below EUR 300 per panel"], "answer": "No", "kind": "reasoning"},
        {"q": "What is LaneMarket's maximum liability?", "gold": ["limited to the buyer fee"], "answer": "The buyer fee paid", "kind": "contract"},
        {"q": f"What is the mileage of VIN {r3.metadata['vin']}?", "gold": [r3.metadata["vin"]], "answer": f"{r3.metadata['km']:,} km", "kind": "exact_id"},
        {"q": f"What damage was found on lot {r7.metadata['lot']}?", "gold": [r7.metadata["lot"]], "answer": "see report", "kind": "exact_id"},
        {"q": f"Which car has plate {r3.metadata['plate']}?", "gold": [r3.metadata["plate"]], "answer": f"{r3.metadata['make']} {r3.metadata['model']}", "kind": "exact_id"},
        {"q": "How fast do proxy bids increase?", "gold": ["increments of EUR 50"], "answer": "EUR 50 steps", "kind": "contract"},
        {"q": "Who is responsible for registering an exported car abroad?", "gold": ["re-registration in the destination country"], "answer": "The buyer", "kind": "paraphrase"},
        {"q": "What happens when the reserve is not reached?", "gold": ["seller approval within 48 hours"], "answer": "Seller has 48h to approve", "kind": "contract"},
    ]
