"""Generate a fully synthetic FinCrime corpus in data/raw/ (+ data/gold.json for evaluation).

All people, companies, accounts and amounts are fictional. Three planted stories:
  FC-1042  layering / structuring / round-tripping through Cyprus-BVI-UAE shell companies
  FC-1077  money-mule fan-in and rapid onward movement
  FC-1099  sanctions screening false positive
plus ~250 ordinary transactions as noise.   Usage: python data/generate_synthetic.py
"""
from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
random.seed(42)

TEXTS: dict[str, str] = {}

TEXTS["policy_aml_program.md"] = """# Anti-Money Laundering Program Policy

## Purpose and scope
Harborview Bank maintains a risk-based anti-money laundering (AML) program in line with the Bank Secrecy Act, FinCEN guidance and FATF recommendations. The program applies to all customers, products and delivery channels.

## Transaction monitoring
Automated monitoring scenarios generate alerts for unusual activity, including cash transactions close to the USD 10,000 currency transaction report (CTR) threshold, rapid movement of funds, activity involving high-risk jurisdictions, and payments inconsistent with the customer's profile. Every alert must be reviewed by a financial crimes analyst within five business days.

## Suspicious activity reporting
When an analyst determines that activity is suspicious, a Suspicious Activity Report (SAR) must be filed with FinCEN within 30 calendar days of the date of initial detection. If no suspect can be identified, the deadline extends to 60 days. Continuing activity is re-reviewed every 90 days. SAR filings are strictly confidential; staff must never tell a customer that a report has been filed.

## Escalation
Cases involving possible sanctions exposure, politically exposed persons, or total suspicious value above USD 250,000 are escalated to the Head of Financial Crimes and the MLRO for review before the filing decision.

## Record keeping
Transaction records, customer due diligence files, alert dispositions and SAR supporting documents are retained for at least five years from the date of the report or the end of the relationship, whichever is later.
"""

TEXTS["procedure_kyc_edd.md"] = """# KYC and Enhanced Due Diligence Procedure

## Customer due diligence
At onboarding the bank identifies and verifies each customer, identifies the beneficial owners holding 25 percent or more of a legal entity, and records the expected purpose and volume of the account. Companies must supply registration documents, a register of directors and an ownership chart.

## Enhanced due diligence triggers
Enhanced due diligence (EDD) applies to politically exposed persons (PEPs), their family members and close associates, customers with complex ownership involving nominee directors or shell companies, customers linked to high-risk jurisdictions, and any customer whose behaviour is inconsistent with the stated profile.

## EDD measures
For a PEP or other high-risk customer the analyst must obtain senior management approval before establishing or continuing the relationship, establish the source of wealth and the source of funds with supporting evidence, run adverse media searches, and apply enhanced ongoing monitoring with a review at least every twelve months. Where the beneficial owner cannot be established, the bank must not open the account and should consider filing a SAR.

## Shell and nominee structures
Companies with no apparent business activity, shared registered addresses, nominee directors or bearer shares are treated as high risk. A business rationale for any layered ownership across multiple jurisdictions must be documented.
"""

TEXTS["procedure_sanctions_screening.md"] = """# Sanctions Screening Procedure

## Screening scope
Customers, beneficial owners, directors and payment counterparties are screened against the OFAC SDN list, the EU consolidated list and the UN Security Council list at onboarding, on every list update and in real time for payments.

## Alert handling
A name match produces an alert that must be dispositioned the same business day. The analyst compares the full name, date of birth, nationality, address, identifiers and any aliases against the list entry. A match is a true match only when at least two independent identifiers agree.

## False positives
Where only the name is similar and other identifiers differ, the alert is closed as a false positive and the reasoning is recorded. Common causes are shared surnames, transliteration differences and similarly named companies. The decision must be reviewed by a second analyst before closure. A false positive is never a reason to relax future screening of the same customer.

## True matches
On a true or possible match the transaction is blocked or rejected, the relationship is frozen where required, and the matter is escalated immediately to the Sanctions Officer. Blocked property reports are filed with OFAC within ten business days.
"""

TEXTS["typology_structuring.md"] = """# Typology: Structuring (Smurfing)

Structuring is the deliberate splitting of a large sum into several smaller transactions to stay below a reporting threshold, such as the USD 10,000 currency transaction report limit. The individual amounts look unremarkable, but the pattern is not.

## Red flags
- Several deposits, withdrawals or wires just under the threshold, for example USD 9,400, 9,600 and 9,800, within a few days.
- Use of multiple branches, ATMs or accounts on the same day to keep each transaction small.
- Customers who change the amount when told about reporting requirements.
- Round or near-identical amounts repeated across consecutive days with no commercial explanation.
- Funds moved onward quickly to the same counterparty after each transaction.

## Recommended action
Aggregate the transactions across accounts and branches for the review window, document the aggregate value, and file a SAR describing the pattern. Structuring is an offence in its own right even if the underlying funds are legitimate.
"""

TEXTS["typology_layering_shell_companies.md"] = """# Typology: Layering Through Shell Companies

Layering is the stage of money laundering in which illicit funds are moved through a chain of accounts and companies to obscure their origin. Criminals favour shell companies registered in low-tax or secrecy jurisdictions such as Cyprus, the British Virgin Islands, Panama or the Seychelles, because ownership information is hard to obtain.

## How it works
Funds are wired from an operating account to a company with no real business, then onward to a second and third company in different jurisdictions. Each hop is justified with an invoice for consulting, management or logistics services. Nominee directors hide the real beneficial owner. The final company may return the money to the origin as a loan repayment or investment, completing a round trip.

## Red flags
- Companies with no staff, website or trading history receiving large payments.
- Nominee directors and shared registered addresses.
- Rapid movement of funds: money leaves within days of arriving.
- Payments for vague services with no supporting contracts.
- Circular flows where money returns to its source after passing through two or more entities.

## Recommended action
Map the ownership and the transaction chain, identify the beneficial owner, request contracts and invoices, apply enhanced due diligence and consider a SAR.
"""

TEXTS["typology_trade_based_ml.md"] = """# Typology: Trade-Based Money Laundering

Trade-based money laundering (TBML) disguises the movement of value as international trade. The most common technique is invoice manipulation: over-invoicing goods so that the importer sends more money than the goods are worth, or under-invoicing so that value is transferred to the exporter off the books.

## Red flags
- Invoiced price far above or below market price for the goods.
- Goods described vaguely or shipped through unrelated transit countries.
- Payment made by a third party with no connection to the contract.
- The same shipment financed repeatedly (phantom shipments, multiple invoicing).
- Trade routes that make no economic sense, such as textiles shipped via a free-trade zone with no processing.

## Recommended action
Compare invoice values with commodity benchmarks, review shipping documents and bills of lading, and verify that the counterparties are genuine trading businesses. Escalate unexplained price gaps.
"""

TEXTS["typology_mule_accounts.md"] = """# Typology: Money Mule Accounts

A money mule receives criminal proceeds into a personal account and passes them on, usually for a small fee. Mules are often recruited through fake job adverts or romance scams and may not realise they are laundering money.

## Red flags
- Fan-in: many unrelated accounts send funds into one collection account within a few days.
- Rapid movement of funds: money received is sent onward within hours, leaving a near-zero balance.
- Onward transfers to cryptocurrency exchanges or high-risk jurisdictions.
- A newly opened account suddenly receiving many small credits that do not match the stated profile.
- Cash withdrawals at ATMs in different cities shortly after credits.

## Recommended action
Review the whole network, not just one account. Identify the collection account and the exit route, restrict activity where policy allows, and file a SAR covering all linked accounts.
"""

TEXTS["typology_round_tripping.md"] = """# Typology: Round-Tripping

Round-tripping returns funds to their origin through a chain of intermediaries so that illicit money appears to be legitimate foreign investment, a loan or trade income. The loop may involve three to five entities across several countries.

## Red flags
- Money leaves an account and comes back within weeks, from a different counterparty, as a loan repayment or investment.
- The amount returned is close to the amount sent after deducting a small fee.
- Counterparties are linked by common directors or addresses.

## Recommended action
Trace the full loop with a transaction graph, document each hop and the stated justification, and compare the stated purpose with the customer's expected activity.
"""

TEXTS["sar_FC-1042.md"] = """# SAR Narrative - Case FC-1042

## Subject information
The subject is Meridian Holdings Ltd, a company registered in Cyprus that holds account ACC-10417 at Harborview Bank. The director is Marek Lindqvist, a Latvian national. The account was opened in November 2024 for stated purpose of consulting services.

## Reason for suspicion
Between 3 February 2025 and 6 February 2025, account ACC-10417 sent six wire transfers to Kestrel Imports Ltd (account ACC-20533, Cyprus) totalling USD 57,050, each between USD 9,100 and USD 9,900. Each amount was just under the USD 10,000 reporting threshold, which is consistent with structuring. The payment reference on every wire was "consulting services". The customer had previously stated that its monthly outgoing volume would not exceed USD 15,000.

On 10 February 2025 Kestrel Imports Ltd moved USD 55,500 to Northgate Consulting Ltd (account ACC-30611, British Virgin Islands). On 14 February 2025 Northgate Consulting Ltd sent USD 52,300 to Aurora Trading LLC (account ACC-40722, United Arab Emirates). On 20 February 2025 Aurora Trading LLC returned USD 49,800 to Meridian Holdings Ltd as a "loan repayment". The funds therefore travelled in a loop from ACC-10417 through ACC-20533, ACC-30611 and ACC-40722 and back to ACC-10417 within seventeen days.

## Red flags observed
Structuring below the reporting threshold, layering through shell companies in Cyprus, the British Virgin Islands and the UAE, nominee director arrangements at Kestrel Imports Ltd, rapid movement of funds, and a circular flow typical of round-tripping. No commercial contracts were provided when requested.

## Total suspicious value
USD 57,050 in sub-threshold wires from ACC-10417, followed by onward transfers of USD 55,500 and USD 52,300 and a USD 49,800 return payment to the origin account.
"""

TEXTS["case_notes_FC-1042.md"] = """# Analyst Case Notes - FC-1042

## 2025-02-07 Alert triage
Alert generated on ACC-10417 for six outgoing wires within four days (3 to 6 February), all below USD 10,000. Analyst reviewed the customer file for Meridian Holdings Ltd. Expected activity does not support this volume. Escalated to full investigation.

## 2025-02-12 Ownership review
Registry search shows Kestrel Imports Ltd is directed by Nadia Okafor, who appears to be a nominee director for several Cypriot companies sharing one registered address. Marek Lindqvist is the director of Meridian Holdings Ltd. No link between the two companies was declared at onboarding.

## 2025-02-21 Transaction tracing
Traced the funds: ACC-10417 to ACC-20533 to ACC-30611 to ACC-40722 and back to ACC-10417. The return payment of USD 49,800 was described as a loan repayment, but no loan agreement exists in the file. Pattern matches the round-tripping and layering typologies. Requested contracts from the customer; none received after two reminders.

## 2025-02-24 Decision
Case FC-1042 recommended for SAR filing. Escalated to the MLRO because the case involves complex ownership across three jurisdictions. Enhanced monitoring placed on ACC-10417.
"""

TEXTS["sar_FC-1077.md"] = """# SAR Narrative - Case FC-1077

## Subject information
The collection account ACC-50101 is held by Elena Voss, a German resident, who opened the account in March 2025 as a personal current account.

## Reason for suspicion
Between 8 April 2025 and 10 April 2025 account ACC-50101 received 8 inbound transfers from eight unrelated personal accounts (ACC-51001 to ACC-51008), each between USD 1,200 and USD 2,900. Within hours of the last credit, on 11 April 2025, USD 17,500 was sent to ACC-50900, an account at a cryptocurrency exchange in Turkey. The balance of ACC-50101 fell to near zero. This fan-in followed by rapid movement of funds is characteristic of a money mule network.

## Red flags observed
Fan-in from many accounts, newly opened collection account, onward transfer to a crypto exchange in a high-risk jurisdiction, ATM withdrawals in three cities on 9 April 2025, and no link between the senders and the account holder. Several senders reported being recruited through an online job advert.

## Total suspicious value
USD 17,500 moved onward; USD 17,950 received in total.
"""

TEXTS["case_notes_FC-1099.md"] = """# Analyst Case Notes - FC-1099

## 2025-05-02 Sanctions alert
Real-time screening generated an alert on a payment from Silverline Textiles GmbH (ACC-60208) to a supplier in Turkey. The name of the director, Tomas Brandt, resembles an entry on the EU consolidated list.

## 2025-05-02 Comparison of identifiers
The list entry has a different date of birth, a different nationality and a different address. Only the name is similar. Only one identifier agrees, so under the sanctions screening procedure this is not a true match. The company is a long-standing textile exporter with consistent trade documents and invoice values in line with market prices.

## 2025-05-03 Disposition
Alert closed as a false positive after second-analyst review. Reasoning recorded. No SAR required. Screening of Silverline Textiles GmbH continues unchanged on every list update.
"""

PARTIES = [
    {"name": "Marek Lindqvist", "type": "PERSON", "country": "Latvia", "director_of": ["Meridian Holdings Ltd"], "owns_accounts": [], "subject_of": ["FC-1042"]},
    {"name": "Meridian Holdings Ltd", "type": "ORG", "country": "Cyprus", "owns_accounts": ["ACC-10417"], "subject_of": ["FC-1042"], "notes": "Consulting company; stated monthly volume under USD 15,000."},
    {"name": "Kestrel Imports Ltd", "type": "ORG", "country": "Cyprus", "owns_accounts": ["ACC-20533"], "subject_of": ["FC-1042"], "notes": "Shared registered address with several other Cypriot companies."},
    {"name": "Nadia Okafor", "type": "PERSON", "country": "Cyprus", "director_of": ["Kestrel Imports Ltd"], "subject_of": ["FC-1042"], "notes": "Appears to act as nominee director."},
    {"name": "Northgate Consulting Ltd", "type": "ORG", "country": "British Virgin Islands", "owns_accounts": ["ACC-30611"], "subject_of": ["FC-1042"]},
    {"name": "Aurora Trading LLC", "type": "ORG", "country": "United Arab Emirates", "owns_accounts": ["ACC-40722"], "subject_of": ["FC-1042"]},
    {"name": "Elena Voss", "type": "PERSON", "country": "Germany", "owns_accounts": ["ACC-50101"], "subject_of": ["FC-1077"], "notes": "Holder of the mule collection account."},
    {"name": "Silverline Textiles GmbH", "type": "ORG", "country": "Germany", "owns_accounts": ["ACC-60208"], "subject_of": ["FC-1099"]},
    {"name": "Tomas Brandt", "type": "PERSON", "country": "Germany", "director_of": ["Silverline Textiles GmbH"], "subject_of": ["FC-1099"]},
]
CASES = [
    {"case_id": "FC-1042", "title": "Layering and structuring through Cyprus, BVI and UAE shell companies", "status": "SAR recommended", "opened": "2025-02-07",
     "typologies": ["structuring", "layering", "round-tripping", "shell company"], "accounts": ["ACC-10417", "ACC-20533", "ACC-30611", "ACC-40722"],
     "subjects": [{"name": "Meridian Holdings Ltd", "type": "ORG", "country": "Cyprus", "role": "primary subject"}, {"name": "Marek Lindqvist", "type": "PERSON", "country": "Latvia", "role": "director"}],
     "summary": "Six sub-threshold wires from ACC-10417 followed by a loop of funds through three offshore companies returning to the origin account."},
    {"case_id": "FC-1077", "title": "Money mule network with fan-in and crypto exit", "status": "SAR filed", "opened": "2025-04-11",
     "typologies": ["money mule", "fan-in", "rapid movement of funds"], "accounts": ["ACC-50101", "ACC-50900"] + [f"ACC-510{i:02d}" for i in range(1, 9)],
     "subjects": [{"name": "Elena Voss", "type": "PERSON", "country": "Germany", "role": "collection account holder"}],
     "summary": "Eight accounts paid a newly opened account, which moved USD 17,500 to a crypto exchange within a day."},
    {"case_id": "FC-1099", "title": "Sanctions screening alert - false positive", "status": "closed", "opened": "2025-05-02",
     "typologies": ["false positive"], "accounts": ["ACC-60208"],
     "subjects": [{"name": "Silverline Textiles GmbH", "type": "ORG", "country": "Germany", "role": "customer"}, {"name": "Tomas Brandt", "type": "PERSON", "country": "Germany", "role": "director"}],
     "summary": "Name similarity to an EU list entry; other identifiers differ; closed as false positive."},
]


def make_transactions() -> list[dict]:
    rows: list[dict] = []

    def tx(d: str, a: str, b: str, amt: float, country: str, channel: str, desc: str, case: str = "") -> None:
        rows.append({"tx_id": f"TX{len(rows) + 1:05d}", "date": d, "from_account": a, "to_account": b, "amount": f"{amt:.2f}",
                     "currency": "USD", "country": country, "channel": channel, "description": desc, "case_id": case})

    # FC-1042
    for i, amt in enumerate([9400, 9600, 9100, 9800, 9250, 9900]):
        tx(f"2025-02-0{3 + (0, 0, 1, 2, 2, 3)[i]}", "ACC-10417", "ACC-20533", amt, "Cyprus", "wire", "consulting services", "FC-1042")
    tx("2025-02-10", "ACC-20533", "ACC-30611", 55500, "British Virgin Islands", "wire", "management fee", "FC-1042")
    tx("2025-02-14", "ACC-30611", "ACC-40722", 52300, "United Arab Emirates", "wire", "logistics services", "FC-1042")
    tx("2025-02-20", "ACC-40722", "ACC-10417", 49800, "Cyprus", "wire", "loan repayment", "FC-1042")
    # FC-1077
    for i, amt in enumerate([2900, 1200, 2400, 2100, 2600, 1800, 2250, 2700]):
        tx(f"2025-04-{8 + i // 3:02d}", f"ACC-510{i + 1:02d}", "ACC-50101", amt, "Germany", "mobile transfer", "payment", "FC-1077")
    tx("2025-04-11", "ACC-50101", "ACC-50900", 17500, "Turkey", "crypto exchange", "crypto purchase", "FC-1077")
    # FC-1099
    for d, amt, desc in [("2025-04-20", 18200, "cotton fabric invoice 8841"), ("2025-05-02", 21400, "cotton fabric invoice 8903"), ("2025-05-20", 19750, "cotton fabric invoice 8960")]:
        tx(d, "ACC-60208", "ACC-60300", amt, "Turkey", "wire", desc, "FC-1099" if d == "2025-05-02" else "")
    # noise
    accounts = [f"ACC-7{n:04d}" for n in range(1, 31)]
    start = date(2025, 1, 5)
    for _ in range(250):
        a, b = random.sample(accounts, 2)
        d = start + timedelta(days=random.randint(0, 140))
        tx(d.isoformat(), a, b, round(random.uniform(40, 4200), 2), "United States", random.choice(["wire", "ach", "card", "mobile transfer"]),
           random.choice(["rent", "payroll", "invoice payment", "groceries", "utilities", "refund"]))
    rows.sort(key=lambda r: r["date"])
    for i, r in enumerate(rows, 1):
        r["tx_id"] = f"TX{i:05d}"
    return rows


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_images(txs: list[dict]) -> None:
    img_dir = RAW / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # 1. outgoing volume bar chart for ACC-10417
    days = [date(2025, 1, 27) + timedelta(days=i) for i in range(21)]
    vol = {d.isoformat(): 0.0 for d in days}
    for r in txs:
        if r["from_account"] == "ACC-10417" and r["date"] in vol:
            vol[r["date"]] += float(r["amount"])
    im = Image.new("RGB", (900, 420), "white")
    dr = ImageDraw.Draw(im)
    dr.text((20, 12), "ACC-10417 daily outgoing wire volume (USD)", fill="black", font=_font(20))
    mx = max(vol.values()) or 1
    for i, (d, v) in enumerate(vol.items()):
        h = int(300 * v / mx)
        x = 40 + i * 40
        dr.rectangle([x, 360 - h, x + 28, 360], fill=(200, 60, 60) if v > 0 else (200, 200, 200))
        dr.text((x, 366), d[8:], fill="black", font=_font(12))
        if v > 0:
            dr.text((x - 4, 340 - h), f"{v / 1000:.1f}k", fill="black", font=_font(12))
    dr.line([(30, 360), (880, 360)], fill="black")
    im.save(img_dir / "txn_volume_ACC-10417.png")
    (img_dir / "txn_volume_ACC-10417.json").write_text(json.dumps({
        "title": "Daily outgoing wire volume chart for account ACC-10417", "case_id": "FC-1042", "date": "2025-02-07",
        "description": "Bar chart showing a sudden spike in outgoing wire transfers from ACC-10417 between 3 and 6 February 2025, each bar just under USD 10,000, consistent with structuring."}))
    # 2. ownership diagram
    im = Image.new("RGB", (900, 360), "white")
    dr = ImageDraw.Draw(im)
    boxes = [("Marek Lindqvist\n(director)", 20, 20), ("Meridian Holdings Ltd\nCyprus ACC-10417", 20, 160), ("Kestrel Imports Ltd\nCyprus ACC-20533", 250, 160),
             ("Northgate Consulting Ltd\nBVI ACC-30611", 480, 160), ("Aurora Trading LLC\nUAE ACC-40722", 700, 160), ("Nadia Okafor\n(nominee director)", 250, 20)]
    for text, x, y in boxes:
        dr.rectangle([x, y, x + 190, y + 70], outline="black", width=2)
        dr.multiline_text((x + 8, y + 12), text, fill="black", font=_font(14))
    for x0, x1 in [(210, 250), (440, 480), (670, 700)]:
        dr.line([(x0, 195), (x1, 195)], fill=(200, 60, 60), width=3)
    dr.line([(115, 90), (115, 160)], fill="black", width=2)
    dr.line([(345, 90), (345, 160)], fill="black", width=2)
    dr.line([(795, 230), (795, 300), (115, 300), (115, 230)], fill=(200, 60, 60), width=3)
    dr.text((300, 310), "Funds return to Meridian as 'loan repayment'", fill="black", font=_font(14))
    im.save(img_dir / "ownership_FC-1042.png")
    (img_dir / "ownership_FC-1042.json").write_text(json.dumps({
        "title": "Ownership and fund-flow diagram for case FC-1042", "case_id": "FC-1042", "date": "2025-02-21",
        "description": "Diagram of the shell companies in Cyprus, the British Virgin Islands and the UAE with their directors, showing the circular flow of funds returning to Meridian Holdings Ltd."}))
    # 3. mule fan-in
    im = Image.new("RGB", (800, 380), "white")
    dr = ImageDraw.Draw(im)
    dr.rectangle([560, 150, 760, 220], outline="black", width=2)
    dr.multiline_text((572, 162), "ACC-50101\nElena Voss (collection)", fill="black", font=_font(15))
    for i in range(8):
        y = 20 + i * 44
        dr.rectangle([20, y, 160, y + 32], outline="black")
        dr.text((30, y + 8), f"ACC-510{i + 1:02d}", fill="black", font=_font(14))
        dr.line([(160, y + 16), (560, 185)], fill=(90, 90, 200), width=2)
    dr.text((420, 345), "8 senders -> 1 account in 3 days, then USD 17.5k to crypto exchange", fill="black", font=_font(14))
    im.save(img_dir / "mule_fan_in_FC-1077.png")
    (img_dir / "mule_fan_in_FC-1077.json").write_text(json.dumps({
        "title": "Money mule fan-in network for case FC-1077", "case_id": "FC-1077", "date": "2025-04-11",
        "description": "Network diagram of eight personal accounts sending funds into collection account ACC-50101, which forwarded USD 17,500 to a cryptocurrency exchange."}))


def E(sources, *phrases):
    """One required piece of evidence: a chunk from ANY of `sources` that contains ANY of `phrases`
    (no phrases = file-level, used for images)."""
    return {"sources": [sources] if isinstance(sources, str) else list(sources), "phrases": list(phrases)}


def Q(category, question, *evidence, ref=None):
    return {"category": category, "question": question, "evidence": list(evidence), "reference_answer": ref}


TYP = "typology_{}.md"
GOLD = [
    # ---- concept: paraphrased, little vocabulary overlap with the documents (where HyDE should help)
    Q("concept", "How do criminals hide illicit money by passing it through several companies in low-tax countries?",
      E(TYP.format("layering_shell_companies"), "shell companies", "secrecy jurisdictions"),
      ref="Layering moves funds through a chain of shell companies in secrecy jurisdictions such as Cyprus or the British Virgin Islands to obscure their origin, using vague invoices and nominee directors."),
    Q("concept", "What are the warning signs of breaking up cash into small amounts to avoid reporting?", E(TYP.format("structuring"), "just under", "multiple branches")),
    Q("concept", "How can inflated invoices be used to move value across borders?", E(TYP.format("trade_based_ml"), "over-invoicing")),
    Q("concept", "What happens when money leaves an account almost immediately after it arrives?", E(TYP.format("mule_accounts"), "Rapid movement of funds")),
    Q("concept", "Why would funds come back to where they started after passing through a series of intermediaries?", E(TYP.format("round_tripping"), "returns funds to their origin")),
    Q("concept", "How do fraudsters recruit ordinary people to move money for them?", E(TYP.format("mule_accounts"), "fake job adverts")),
    Q("concept", "What makes a company look suspicious when nobody seems to actually run it?", E(["procedure_kyc_edd.md", TYP.format("layering_shell_companies")], "nominee directors")),
    # ---- procedure: what to do / policy lookups
    Q("procedure", "When must a suspicious activity report be filed after detection?", E("policy_aml_program.md", "30 calendar days"),
      ref="A SAR must be filed with FinCEN within 30 calendar days of initial detection, or 60 days if no suspect can be identified."),
    Q("procedure", "How should an analyst handle a possible sanctions name match that turns out to be a different person?",
      E("procedure_sanctions_screening.md", "false positive"), E("case_notes_FC-1099.md", "false positive")),
    Q("procedure", "What enhanced checks apply to politically connected customers?", E("procedure_kyc_edd.md", "senior management approval", "source of wealth")),
    Q("procedure", "Who must review cases involving possible sanctions exposure or very large suspicious value?", E("policy_aml_program.md", "Head of Financial Crimes")),
    Q("procedure", "How long must we keep AML records?", E("policy_aml_program.md", "five years")),
    Q("procedure", "What are the steps when a payment really does match a sanctions list?", E("procedure_sanctions_screening.md", "blocked or rejected", "Blocked property")),
    Q("procedure", "At what ownership percentage must beneficial owners be identified?", E("procedure_kyc_edd.md", "25 percent")),
    Q("procedure", "Is it allowed to tell a customer that we filed a report on them?", E("policy_aml_program.md", "never tell a customer")),
    Q("procedure", "What is the deadline if no suspect can be identified?", E("policy_aml_program.md", "60 days")),
    # ---- fact / entity lookups
    Q("fact", "Why did the bank flag Meridian Holdings Ltd?", E("sar_FC-1042.md", "structuring", "USD 10,000"),
      ref="Meridian Holdings Ltd sent six wires just under USD 10,000 to Kestrel Imports Ltd, and funds then looped through Cyprus, BVI and UAE companies back to its account, indicating structuring, layering and round-tripping."),
    Q("fact", "What did the analyst conclude about Silverline Textiles GmbH?", E("case_notes_FC-1099.md", "false positive"),
      ref="The sanctions alert was a false positive because only the name was similar; it was closed after second-analyst review and no SAR is required."),
    Q("entity", "Who is the nominee director of Kestrel Imports Ltd?", E(["case_notes_FC-1042.md", "cases.json"], "Nadia Okafor")),
    Q("entity", "Who holds account ACC-50101?", E(["cases.json", "sar_FC-1077.md"], "Elena Voss")),
    Q("entity", "Which country is Aurora Trading LLC based in?", E(["cases.json", "sar_FC-1042.md"], "United Arab Emirates", "UAE")),
    Q("entity", "Who directs Meridian Holdings Ltd?", E(["cases.json", "sar_FC-1042.md"], "Marek Lindqvist")),
    Q("entity", "What typologies were identified for case FC-1077?", E("cases.json", "money mule")),
    # ---- identifiers (lexical, mixed case)
    Q("identifier", "show me ACC-10417", E(["sar_FC-1042.md", "transactions.csv"], "ACC-10417")),
    Q("identifier", "what is acc-20533?", E(["sar_FC-1042.md", "cases.json", "transactions.csv"], "ACC-20533")),
    Q("identifier", "FC-1077", E(["sar_FC-1077.md", "cases.json"], "FC-1077")),
    Q("identifier", "Show everything about case FC-1099", E("case_notes_FC-1099.md", "FC-1099"), E("cases.json", "FC-1099")),
    # ---- numeric
    Q("numeric", "Which transfer sent USD 49,800 back to the origin account?", E(["sar_FC-1042.md", "transactions.csv"], "49,800")),
    Q("numeric", "How much did ACC-50101 forward to the crypto exchange?", E("sar_FC-1077.md", "17,500")),
    Q("numeric", "How many accounts paid the collection account in the mule case?", E("sar_FC-1077.md", "8 inbound transfers", "eight unrelated")),
    # ---- multi-hop: needs two pieces of evidence (where the graph should help)
    Q("multihop", "Which accounts form the loop that returned money to Meridian Holdings?", E("sar_FC-1042.md", "ACC-40722"), E("case_notes_FC-1042.md", "ACC-40722"),
      ref="The loop runs from ACC-10417 to ACC-20533 to ACC-30611 to ACC-40722 and back to ACC-10417."),
    Q("multihop", "Who is linked to the company that received the six sub-threshold wires?", E("sar_FC-1042.md", "six wire transfers"), E(["case_notes_FC-1042.md", "cases.json"], "Nadia Okafor")),
    Q("multihop", "Which BVI company received money from the Cypriot importer, and what was it paid for?", E("sar_FC-1042.md", "Northgate Consulting Ltd")),
    # ---- images
    Q("image", "Which chart shows the sudden spike in outgoing wires for ACC-10417?", E("images/txn_volume_ACC-10417.png")),
    Q("image", "Is there a diagram of who owns the accounts in the Cyprus case?", E("images/ownership_FC-1042.png")),
    Q("image", "Show the picture of accounts feeding the mule collection account", E("images/mule_fan_in_FC-1077.png")),
]


# A HOLD-OUT set: written after the tuning set had been analysed and never used to choose parameters. It exists only to
# confirm (or refute) changes the triage agent suggests, so a "win" is not just overfitting to the questions it was found on.
HOLDOUT = [
    Q("concept", "Which red flags suggest a shell company is being used to bury where the money came from?", E(TYP.format("layering_shell_companies"), "no staff", "nominee directors")),
    Q("concept", "What do investigators look for when many small payments land in one fresh account and leave quickly?", E(TYP.format("mule_accounts"), "newly opened account")),
    Q("concept", "How can you tell a customer is adjusting transaction sizes after being told about the reporting rules?", E(TYP.format("structuring"), "change the amount")),
    Q("procedure", "How often must continuing suspicious activity be reviewed again?", E("policy_aml_program.md", "every 90 days")),
    Q("procedure", "Who has to approve taking on a high-risk customer such as a politically exposed person?", E("procedure_kyc_edd.md", "senior management approval")),
    Q("procedure", "How quickly must a sanctions alert be dispositioned?", E("procedure_sanctions_screening.md", "same business day")),
    Q("procedure", "What must line up before a sanctions hit counts as a true match?", E("procedure_sanctions_screening.md", "two independent identifiers")),
    Q("entity", "Which company did Marek Lindqvist direct?", E(["cases.json", "sar_FC-1042.md"], "director of Meridian Holdings", "The director is Marek Lindqvist")),
    Q("entity", "Where is Northgate Consulting Ltd registered?", E(["cases.json", "sar_FC-1042.md"], "British Virgin Islands")),
    Q("numeric", "How large was the payment from Northgate to Aurora Trading?", E(["sar_FC-1042.md", "transactions.csv"], "52,300")),
    Q("numeric", "How many days did the loop take to close in the Cyprus case?", E("sar_FC-1042.md", "seventeen days")),
    Q("identifier", "ACC-40722", E(["sar_FC-1042.md", "cases.json", "transactions.csv"], "ACC-40722")),
    Q("multihop", "Which director sits behind the company that received the structured wires in the Cyprus case?", E("sar_FC-1042.md", "Kestrel Imports Ltd"), E(["case_notes_FC-1042.md", "cases.json"], "Nadia Okafor")),
    Q("multihop", "Which company paid the money back to the original sender, and how was the payment described?", E("sar_FC-1042.md", "Aurora Trading LLC returned")),
    Q("fact", "Why was the sanctions alert on Silverline closed?", E("case_notes_FC-1099.md", "Only the name is similar")),
    Q("image", "Is there a visual of the transfers between the shell companies?", E("images/ownership_FC-1042.png")),
    Q("image", "Show me a chart of daily wire volumes", E("images/txn_volume_ACC-10417.png")),
]


def _gold_json(items, prefix):
    return [{"id": f"{prefix}{i + 1:02d}", "question": g["question"], "category": g["category"],
             "abstract": g["category"] in ("concept", "procedure"), "evidence": g["evidence"],
             "relevant_sources": sorted({src for e in g["evidence"] for src in e["sources"]}),
             "reference_answer": g["reference_answer"]} for i, g in enumerate(items)]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, text in TEXTS.items():
        (RAW / name).write_text(text, encoding="utf-8")
    txs = make_transactions()
    with (RAW / "transactions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(txs[0]))
        w.writeheader()
        w.writerows(txs)
    (RAW / "cases.json").write_text(json.dumps({"cases": CASES, "parties": PARTIES}, indent=1), encoding="utf-8")
    make_images(txs)
    (ROOT / "gold.json").write_text(json.dumps(_gold_json(GOLD, "q"), indent=1))
    (ROOT / "gold_holdout.json").write_text(json.dumps(_gold_json(HOLDOUT, "h"), indent=1))
    print(f"wrote {len(TEXTS)} text docs, {len(txs)} transactions, 3 images, cases.json, gold.json ({len(GOLD)} questions), gold_holdout.json ({len(HOLDOUT)}) to {RAW.parent}")


if __name__ == "__main__":
    main()
