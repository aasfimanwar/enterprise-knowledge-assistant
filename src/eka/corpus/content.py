"""Topic definitions for the synthetic Fernhill Systems corpus.

Every fact is a *slot*: a value drawn from a seeded generator and stated in several documents
(policy, FAQ, announcement, slides, quick reference). Slots carry the question and answer that the
evaluation set is built from, so a planted fact always has known supporting documents.

Everything here is fictional. Names, numbers and organisations are invented.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

Gen = tuple[Any, ...]

# ("int", lo, hi, unit) | ("money", lo, hi, step) | ("choice", [values]) | ("fixed", value)


def draw(gen: Gen, rng: random.Random) -> str:
    kind = gen[0]
    if kind == "int":
        _, lo, hi, unit = gen
        return f"{rng.randint(lo, hi)}{unit}"
    if kind == "money":
        _, lo, hi, step = gen
        return f"£{rng.randrange(lo, hi + 1, step):,}"
    if kind == "choice":
        return str(rng.choice(gen[1]))
    if kind == "fixed":
        return str(gen[1])
    raise ValueError(f"unknown generator {kind!r}")


def draw_different(gen: Gen, rng: random.Random, current: str) -> str:
    """A value that differs from ``current`` where the generator allows it (fixed ones cannot)."""
    if gen[0] == "fixed":
        return current
    for _ in range(50):
        value = draw(gen, rng)
        if value != current:
            return value
    return current


@dataclass(frozen=True)
class Slot:
    key: str
    gen: Gen
    sentence: str
    question: str
    answer: str
    section: str


@dataclass(frozen=True)
class TableSpec:
    heading: str
    header: tuple[str, str]
    rows: tuple[tuple[str, Gen], ...]
    question: str
    answer: str


@dataclass(frozen=True)
class Topic:
    key: str
    dept: str
    title: str
    owner: str
    audience: str  # "all" (staff and contractors), "staff", or "dept"
    intro: str
    slots: tuple[Slot, ...]
    table: TableSpec | None = None
    closing: str = ""


DEPARTMENTS = ("hr", "it", "finance", "legal", "operations")

# Fixed role holders. Several questions need this directory plus a policy (multi-hop).
DIRECTORY = {
    "Chief Executive Officer": "Helen Ashworth",
    "Finance Director": "Marcus Webb",
    "Head of IT": "Priya Nair",
    "Head of People": "Daniel Okafor",
    "HR Business Partner": "Lena Fischer",
    "Data Protection Officer": "Ingrid Solheim",
    "General Counsel": "Sofia Marin",
    "Head of Facilities": "Tom Bridger",
    "Information Security Manager": "Kwame Mensah",
}

S = Slot

TOPICS: tuple[Topic, ...] = (
    # ------------------------------------------------------------------ HR
    Topic(
        "annual-leave",
        "hr",
        "Annual Leave Policy",
        "People Team",
        "staff",
        "This policy explains how annual leave is earned, booked and carried over for UK-based employees of Fernhill Systems Ltd.",
        (
            S(
                "leave_days",
                ("int", 25, 30, " days"),
                "Full-time UK employees receive {v} of paid annual leave each leave year, in addition to public holidays.",
                "How many days of paid annual leave do full-time UK employees receive?",
                "{v} per leave year, plus public holidays.",
                "Entitlement",
            ),
            S(
                "carry_over_cap",
                ("int", 3, 8, " days"),
                "Employees may carry over up to {v} of unused leave into the next leave year.",
                "How many days of unused annual leave can be carried over?",
                "Up to {v}.",
                "Carry-over",
            ),
            S(
                "carry_over_deadline",
                ("choice", ["31 March", "30 April", "31 May"]),
                "Carried-over leave must be taken by {v} or it is forfeited.",
                "By when must carried-over annual leave be used?",
                "By {v}.",
                "Carry-over",
            ),
            S(
                "long_leave_notice",
                ("int", 14, 28, " days"),
                "Leave of more than five consecutive working days must be requested at least {v} in advance.",
                "How much notice is required for leave of more than five consecutive working days?",
                "At least {v}.",
                "Booking leave",
            ),
            S(
                "approval_sla",
                ("int", 2, 5, " working days"),
                "Line managers will approve or decline a leave request within {v}.",
                "How quickly will a manager respond to a leave request?",
                "Within {v}.",
                "Booking leave",
            ),
        ),
        closing="Exceptions to the carry-over rules are decided by the HR Business Partner.",
    ),
    Topic(
        "parental-leave",
        "hr",
        "Parental Leave Policy",
        "People Team",
        "staff",
        "This policy sets out maternity, paternity and shared parental leave for UK-based employees.",
        (
            S(
                "maternity_full_pay",
                ("int", 12, 26, " weeks"),
                "Employees taking maternity leave receive full pay for the first {v}.",
                "For how many weeks is maternity leave paid at full salary?",
                "{v}.",
                "Maternity leave",
            ),
            S(
                "paternity_weeks",
                ("int", 2, 6, " weeks"),
                "Partners are entitled to {v} of paternity leave on full pay.",
                "How many weeks of paternity leave on full pay do partners get?",
                "{v}.",
                "Paternity leave",
            ),
            S(
                "shared_notice",
                ("int", 8, 12, " weeks"),
                "Shared parental leave must be requested at least {v} before the intended start date.",
                "How much notice is needed to request shared parental leave?",
                "At least {v}.",
                "Shared parental leave",
            ),
            S(
                "kit_days",
                ("int", 5, 10, " days"),
                "Employees on leave may work up to {v} in total without ending their leave (keeping-in-touch days).",
                "How many keeping-in-touch days can an employee on parental leave work?",
                "Up to {v}.",
                "Keeping in touch",
            ),
            S(
                "phased_return",
                ("int", 4, 8, " weeks"),
                "A phased return to work of up to {v} can be agreed with the line manager.",
                "How long can a phased return to work last?",
                "Up to {v}.",
                "Returning to work",
            ),
        ),
    ),
    Topic(
        "remote-working",
        "hr",
        "Remote and Hybrid Working Policy",
        "People Team",
        "staff",
        "This policy describes hybrid working expectations, equipment support and working abroad.",
        (
            S(
                "office_days",
                ("choice", ["two", "three"]),
                "Hybrid employees are expected to work from a Fernhill office {v} days each week.",
                "How many days per week are hybrid employees expected to be in the office?",
                "{v} days a week.",
                "Hybrid working",
            ),
            S(
                "core_hours",
                ("choice", ["10:00 to 15:00", "10:30 to 15:30", "09:30 to 14:30"]),
                "Core collaboration hours are {v} on working days, and meetings should be scheduled inside them.",
                "What are the core collaboration hours?",
                "{v}.",
                "Hybrid working",
            ),
            S(
                "home_allowance",
                ("money", 150, 400, 50),
                "A one-off home-office equipment allowance of {v} is available to each hybrid employee.",
                "How much is the one-off home-office equipment allowance?",
                "{v}.",
                "Equipment",
            ),
            S(
                "abroad_weeks",
                ("int", 2, 8, " weeks"),
                "Employees may work remotely from another country for up to {v} in any calendar year, with prior approval.",
                "For how long can employees work remotely from abroad each year?",
                "Up to {v} per calendar year, with approval.",
                "Working abroad",
            ),
            S(
                "abroad_notice",
                ("int", 4, 8, " weeks"),
                "Requests to work abroad must be submitted at least {v} before travel.",
                "How much notice is needed to request working from abroad?",
                "At least {v}.",
                "Working abroad",
            ),
        ),
    ),
    Topic(
        "probation",
        "hr",
        "Probation Period Policy",
        "People Team",
        "staff",
        "This policy explains how probation works for new employees.",
        (
            S(
                "probation_length",
                ("int", 3, 6, " months"),
                "New employees serve a probation period of {v}.",
                "How long is the probation period for new employees?",
                "{v}.",
                "Length",
            ),
            S(
                "probation_notice",
                ("choice", ["one week", "two weeks"]),
                "During probation either side may end employment with {v} of notice.",
                "What notice applies during probation?",
                "{v}.",
                "Notice",
            ),
            S(
                "review_points",
                ("choice", ["two formal reviews", "three formal reviews", "four formal reviews"]),
                "Managers hold {v} during probation, the first at the end of week four.",
                "How many formal reviews are held during probation?",
                "{v}.",
                "Reviews",
            ),
            S(
                "extension_max",
                ("int", 1, 3, " months"),
                "Probation may be extended once, by up to {v}, if performance expectations are not yet met.",
                "By how long can probation be extended?",
                "Up to {v}.",
                "Extensions",
            ),
        ),
    ),
    # ------------------------------------------------------------------ IT
    Topic(
        "password-policy",
        "it",
        "Password and Authentication Policy",
        "IT Service Desk",
        "all",
        "This policy sets the minimum standards for passwords and sign-in on Fernhill systems.",
        (
            S(
                "min_length",
                ("int", 12, 16, " characters"),
                "Passwords must be at least {v} long.",
                "What is the minimum password length?",
                "At least {v}.",
                "Passwords",
            ),
            S(
                "rotation",
                ("choice", ["90 days", "180 days", "365 days"]),
                "Passwords for standard accounts must be changed every {v}.",
                "How often must standard account passwords be changed?",
                "Every {v}.",
                "Passwords",
            ),
            S(
                "mfa_method",
                ("choice", ["an authenticator app", "a hardware security key"]),
                "Multi-factor authentication is mandatory and must use {v}; SMS codes are not accepted.",
                "Which multi-factor authentication method is required?",
                "{v}.",
                "Multi-factor authentication",
            ),
            S(
                "lockout_attempts",
                ("int", 3, 6, " failed attempts"),
                "Accounts are locked after {v} and must be reset through the Service Desk.",
                "After how many failed sign-in attempts is an account locked?",
                "After {v}.",
                "Lockout",
            ),
            S(
                "password_manager",
                ("choice", ["Keeper", "1Password", "Bitwarden"]),
                "Employees should store passwords in the approved password manager, {v}.",
                "Which password manager is approved for company use?",
                "{v}.",
                "Password managers",
            ),
        ),
    ),
    Topic(
        "vpn-access",
        "it",
        "Remote Access and VPN Standard",
        "IT Service Desk",
        "all",
        "This standard explains how employees and contractors connect to internal systems from outside the office.",
        (
            S(
                "vpn_client",
                ("choice", ["FernLink", "SecureBridge", "NorthGate"]),
                "Remote access to internal systems uses the {v} VPN client.",
                "Which VPN client is used for remote access?",
                "{v}.",
                "Client",
            ),
            S(
                "max_devices",
                ("int", 2, 4, " devices"),
                "Each employee may register up to {v} for VPN access.",
                "How many devices can each employee register for VPN access?",
                "Up to {v}.",
                "Devices",
            ),
            S(
                "session_timeout",
                ("int", 8, 12, " hours"),
                "VPN sessions disconnect automatically after {v} and require a fresh sign-in.",
                "After how long does a VPN session time out?",
                "After {v}.",
                "Sessions",
            ),
            S(
                "split_tunnel",
                ("fixed", "disabled"),
                "Split tunnelling is {v}: all traffic from a connected device is routed through the company network.",
                "Is split tunnelling allowed on the VPN?",
                "No, split tunnelling is {v}.",
                "Sessions",
            ),
            S(
                "vpn_approval",
                ("int", 1, 3, " working days"),
                "New VPN access requests are approved within {v}.",
                "How quickly are new VPN access requests approved?",
                "Within {v}.",
                "Requests",
            ),
        ),
    ),
    Topic(
        "laptop-refresh",
        "it",
        "Laptop Refresh and Replacement Standard",
        "IT Service Desk",
        "staff",
        "This standard covers how company laptops are replaced, loaned and reported lost.",
        (
            S(
                "refresh_cycle",
                ("int", 3, 4, " years"),
                "Company laptops are replaced on a cycle of {v}.",
                "How often are company laptops replaced?",
                "Every {v}.",
                "Refresh cycle",
            ),
            S(
                "loan_days",
                ("int", 5, 10, " working days"),
                "A loan laptop can be issued for up to {v} while a device is repaired.",
                "How long can an employee keep a loan laptop during a repair?",
                "Up to {v}.",
                "Loan devices",
            ),
            S(
                "replace_sla",
                ("int", 3, 7, " working days"),
                "Replacement requests for damaged or lost laptops are fulfilled within {v}.",
                "How quickly are replacement laptops for damaged or lost devices fulfilled?",
                "Within {v}.",
                "Replacements",
            ),
            S(
                "standard_ram",
                ("choice", ["16 GB", "32 GB"]),
                "The standard engineering laptop specification includes {v} of memory.",
                "How much memory is in the standard engineering laptop?",
                "{v}.",
                "Specification",
            ),
            S(
                "lost_report",
                ("int", 2, 6, " hours"),
                "Lost or stolen devices must be reported to the Service Desk within {v}.",
                "How quickly must a lost or stolen laptop be reported?",
                "Within {v}.",
                "Lost devices",
            ),
        ),
    ),
    Topic(
        "incident-reporting",
        "it",
        "Security Incident Reporting Procedure",
        "Information Security",
        "all",
        "This procedure explains how to report and respond to suspected security incidents.",
        (
            S(
                "report_window",
                ("int", 1, 4, " hours"),
                "Suspected security incidents must be reported within {v} of discovery.",
                "How quickly must a suspected security incident be reported?",
                "Within {v}.",
                "Reporting",
            ),
            S(
                "hotline_ext",
                ("choice", ["ext. 4400", "ext. 4455", "ext. 4470"]),
                "Report incidents by phoning the security hotline on {v} or emailing security@fernhill.example.",
                "What is the security incident hotline extension?",
                "{v}.",
                "Reporting",
            ),
            S(
                "sev1_response",
                ("int", 15, 30, " minutes"),
                "Severity 1 incidents receive a first response within {v}.",
                "How quickly do severity 1 incidents get a first response?",
                "Within {v}.",
                "Response",
            ),
            S(
                "review_window",
                ("int", 5, 10, " working days"),
                "A post-incident review is held within {v} of an incident being closed.",
                "How soon after closure is a post-incident review held?",
                "Within {v}.",
                "Review",
            ),
            S(
                "notify_role",
                ("fixed", "the Information Security Manager"),
                "All confirmed incidents are escalated to {v}.",
                "Who is notified of confirmed security incidents?",
                "{v}.",
                "Response",
            ),
        ),
    ),
    # ------------------------------------------------------------------ Finance
    Topic(
        "expense-claims",
        "finance",
        "Expense Claims Policy",
        "Finance Team",
        "staff",
        "This policy explains what employees can claim, how to claim it and when they will be paid.",
        (
            S(
                "claim_deadline",
                ("int", 30, 60, " days"),
                "Expense claims must be submitted within {v} of the spend date.",
                "How soon after spending must an expense claim be submitted?",
                "Within {v}.",
                "Submitting claims",
            ),
            S(
                "receipt_threshold",
                ("money", 10, 25, 5),
                "Receipts are required for any single item above {v}.",
                "Above what amount is a receipt required for an expense?",
                "Any single item above {v}.",
                "Receipts",
            ),
            S(
                "mileage_rate",
                ("int", 40, 55, "p per mile"),
                "Business mileage in a personal car is reimbursed at {v}.",
                "What is the mileage reimbursement rate?",
                "{v}.",
                "Mileage",
            ),
            S(
                "payout_time",
                ("int", 7, 14, " working days"),
                "Approved claims are paid within {v}.",
                "How long do approved expense claims take to be paid?",
                "Within {v}.",
                "Payment",
            ),
        ),
        table=TableSpec(
            "Daily meal limits",
            ("Meal", "Limit per person"),
            (
                ("Breakfast", ("money", 6, 12, 1)),
                ("Lunch", ("money", 10, 18, 1)),
                ("Dinner", ("money", 20, 35, 1)),
            ),
            "What is the daily {label} expense limit?",
            "{v} per person.",
        ),
    ),
    Topic(
        "travel-booking",
        "finance",
        "Business Travel Policy",
        "Finance Team",
        "staff",
        "This policy covers how business travel and accommodation are booked and what is covered.",
        (
            S(
                "advance_booking",
                ("int", 14, 21, " days"),
                "Train and flight tickets should be booked at least {v} before travel where possible.",
                "How far in advance should business travel be booked?",
                "At least {v}.",
                "Booking",
            ),
            S(
                "rail_class",
                (
                    "choice",
                    [
                        "standard class on all journeys",
                        "standard class, with first class only for journeys over three hours",
                    ],
                ),
                "Rail travel is booked in {v}.",
                "Which rail class may be booked for business travel?",
                "{v}.",
                "Booking",
            ),
            S(
                "hotel_cap_london",
                ("money", 150, 220, 10),
                "The nightly hotel cap in London is {v} including VAT.",
                "What is the nightly hotel cap in London?",
                "{v} including VAT.",
                "Accommodation",
            ),
            S(
                "hotel_cap_other",
                ("money", 100, 150, 10),
                "The nightly hotel cap elsewhere in the UK is {v} including VAT.",
                "What is the nightly hotel cap outside London?",
                "{v} including VAT.",
                "Accommodation",
            ),
            S(
                "flight_class",
                (
                    "choice",
                    [
                        "economy class for flights under six hours",
                        "economy class for flights under five hours",
                    ],
                ),
                "Flights are booked in {v}, and premium cabins need Finance Director approval.",
                "In which class are business flights booked?",
                "{v}.",
                "Flights",
            ),
        ),
    ),
    Topic(
        "purchase-approvals",
        "finance",
        "Purchasing and Approvals Policy",
        "Finance Team",
        "staff",
        "This policy sets approval levels and controls for purchases made on behalf of Fernhill.",
        (
            S(
                "quotes_threshold",
                ("money", 5000, 10000, 1000),
                "Three competitive quotes are required for any purchase above {v}.",
                "Above what value are three competitive quotes required?",
                "Any purchase above {v}.",
                "Quotes",
            ),
            S(
                "po_threshold",
                ("money", 250, 1000, 250),
                "A purchase order must be raised before any purchase above {v}.",
                "Above what value must a purchase order be raised first?",
                "Any purchase above {v}.",
                "Purchase orders",
            ),
            S(
                "supplier_onboarding",
                ("int", 5, 10, " working days"),
                "New supplier onboarding takes up to {v}.",
                "How long does new supplier onboarding take?",
                "Up to {v}.",
                "Suppliers",
            ),
        ),
        # The approval table is built in generate.py so its row labels follow the drawn thresholds.
    ),
    Topic(
        "payment-terms",
        "finance",
        "Supplier Payment Terms Standard",
        "Accounts Payable",
        "dept",
        "This standard is for the Finance team and describes how supplier invoices are paid.",
        (
            S(
                "supplier_terms",
                ("choice", ["30 days", "45 days", "60 days"]),
                "Standard supplier payment terms are {v} from the invoice date.",
                "What are the standard supplier payment terms?",
                "{v} from the invoice date.",
                "Terms",
            ),
            S(
                "early_discount",
                ("choice", ["1.5%", "2%", "2.5%"]),
                "A prompt-payment discount of {v} is taken when suppliers are paid within ten days.",
                "What prompt-payment discount applies for payment within ten days?",
                "{v}.",
                "Discounts",
            ),
            S(
                "dispute_window",
                ("int", 5, 15, " working days"),
                "Invoice disputes must be raised with the supplier within {v} of receipt.",
                "How long do we have to raise an invoice dispute with a supplier?",
                "Within {v} of receipt.",
                "Disputes",
            ),
            S(
                "payment_run",
                ("choice", ["Thursday", "Friday"]),
                "The weekly supplier payment run happens every {v}.",
                "On which day is the weekly supplier payment run?",
                "{v}.",
                "Payment runs",
            ),
        ),
    ),
    # ------------------------------------------------------------------ Legal
    Topic(
        "data-retention",
        "legal",
        "Records Retention Policy",
        "Legal Team",
        "staff",
        "This policy sets how long records are kept and how they are destroyed.",
        (
            S(
                "review_frequency",
                ("choice", ["every six months", "annually"]),
                "Retention schedules are reviewed {v} by the Legal team.",
                "How often are retention schedules reviewed?",
                "{v}.",
                "Governance",
            ),
            S(
                "legal_hold_notice",
                ("int", 1, 3, " working days"),
                "Records subject to a legal hold must be frozen within {v} of notice.",
                "How quickly must records under a legal hold be frozen?",
                "Within {v}.",
                "Legal holds",
            ),
            S(
                "destruction_cert",
                ("fixed", "a certificate of destruction"),
                "Secure destruction of records is evidenced by {v}.",
                "What evidences the secure destruction of records?",
                "{v}.",
                "Destruction",
            ),
        ),
        table=TableSpec(
            "Retention periods",
            ("Record type", "Retention period"),
            (
                ("Employment records", ("int", 6, 7, " years after leaving")),
                ("Finance records", ("int", 6, 8, " years")),
                ("Customer contracts", ("int", 6, 10, " years after expiry")),
                ("CCTV footage", ("int", 20, 45, " days")),
                ("Unsuccessful job applications", ("int", 6, 12, " months")),
            ),
            "How long are {label} kept?",
            "{v}.",
        ),
    ),
    Topic(
        "contract-signing",
        "legal",
        "Contract Signing Authority",
        "Legal Team",
        "dept",
        "This document is for the Legal team and executives and sets who may sign contracts.",
        (
            S(
                "legal_review_threshold",
                ("money", 10000, 25000, 5000),
                "Contracts above {v} must be reviewed by Legal before signature.",
                "Above what value must Legal review a contract before signature?",
                "Any contract above {v}.",
                "Review",
            ),
            S(
                "head_dept_limit",
                ("money", 20000, 50000, 10000),
                "Heads of Department may sign contracts up to {v}.",
                "What is the contract signing limit for Heads of Department?",
                "Up to {v}.",
                "Authority",
            ),
            S(
                "fd_limit",
                ("money", 100000, 250000, 50000),
                "The Finance Director may sign contracts up to {v}, and anything above that requires the Chief Executive Officer.",
                "What is the Finance Director's contract signing limit?",
                "Up to {v}.",
                "Authority",
            ),
            S(
                "storage_system",
                ("choice", ["ContractHub", "SignVault"]),
                "Executed contracts are stored in {v} within five working days.",
                "Where are executed contracts stored?",
                "In {v}.",
                "Storage",
            ),
        ),
    ),
    Topic(
        "nda-policy",
        "legal",
        "Non-Disclosure Agreement Policy",
        "Legal Team",
        "staff",
        "This policy explains when an NDA is needed and which template to use.",
        (
            S(
                "nda_term",
                ("int", 2, 5, " years"),
                "Standard non-disclosure agreements run for {v} from signature.",
                "How long does a standard NDA last?",
                "{v} from signature.",
                "Terms",
            ),
            S(
                "nda_default",
                ("choice", ["mutual", "one-way"]),
                "Our default NDA template is {v}.",
                "Is the default NDA template mutual or one-way?",
                "{v}.",
                "Templates",
            ),
            S(
                "nda_turnaround",
                ("int", 2, 5, " working days"),
                "Legal returns reviewed NDAs within {v}.",
                "How quickly does Legal turn around NDA reviews?",
                "Within {v}.",
                "Review",
            ),
            S(
                "nda_template_id",
                ("choice", ["TPL-NDA-07", "TPL-NDA-11", "TPL-NDA-14"]),
                "The approved template reference is {v}.",
                "What is the approved NDA template reference?",
                "{v}.",
                "Templates",
            ),
        ),
    ),
    Topic(
        "gdpr-requests",
        "legal",
        "Data Subject Requests and Breach Procedure",
        "Legal Team",
        "staff",
        "This procedure explains how to handle data subject requests and personal data breaches.",
        (
            S(
                "sar_deadline",
                ("fixed", "one calendar month"),
                "Subject access requests must be answered within {v} of receipt.",
                "How long do we have to answer a subject access request?",
                "Within {v} of receipt.",
                "Subject access requests",
            ),
            S(
                "sar_extension",
                ("fixed", "a further two months"),
                "Complex requests may be extended by {v}, with the requester informed.",
                "By how long can a complex subject access request be extended?",
                "By {v}.",
                "Subject access requests",
            ),
            S(
                "breach_internal",
                ("int", 12, 24, " hours"),
                "Suspected personal data breaches must be reported internally within {v}.",
                "How quickly must a suspected personal data breach be reported internally?",
                "Within {v}.",
                "Breaches",
            ),
            S(
                "ico_notify",
                ("fixed", "72 hours"),
                "Reportable breaches are notified to the ICO within {v} of the company becoming aware.",
                "Within what time are reportable breaches notified to the ICO?",
                "Within {v}.",
                "Breaches",
            ),
            S(
                "dpo_contact",
                ("fixed", "dpo@fernhill.example"),
                "Requests are sent to the Data Protection Officer at {v}.",
                "What is the Data Protection Officer's email address?",
                "{v}.",
                "Contact",
            ),
        ),
    ),
    # ------------------------------------------------------------------ Operations
    Topic(
        "office-access",
        "operations",
        "Office Access and Badges Standard",
        "Facilities",
        "all",
        "This standard explains building hours, badges and after-hours access.",
        (
            S(
                "badge_hours",
                ("choice", ["07:00 to 20:00", "06:30 to 19:30", "07:30 to 20:30"]),
                "Staff badges open the main entrance between {v} on weekdays.",
                "When do staff badges open the main entrance on weekdays?",
                "Between {v}.",
                "Building hours",
            ),
            S(
                "temp_badge_days",
                ("int", 1, 5, " days"),
                "Temporary badges are valid for up to {v}.",
                "How long is a temporary badge valid?",
                "Up to {v}.",
                "Badges",
            ),
            S(
                "lost_badge_fee",
                ("money", 5, 20, 5),
                "Replacing a lost badge costs {v}.",
                "How much does it cost to replace a lost badge?",
                "{v}.",
                "Badges",
            ),
            S(
                "afterhours_approver",
                ("fixed", "the Head of Facilities"),
                "After-hours access must be approved by {v}.",
                "Who approves after-hours building access?",
                "{v}.",
                "After hours",
            ),
        ),
    ),
    Topic(
        "visitor-policy",
        "operations",
        "Visitor Management Policy",
        "Facilities",
        "all",
        "This policy covers how visitors are registered, badged and escorted.",
        (
            S(
                "prereg_hours",
                ("int", 24, 48, " hours"),
                "Visitors must be registered at least {v} before arrival.",
                "How far in advance must visitors be registered?",
                "At least {v}.",
                "Registration",
            ),
            S(
                "visitor_id",
                ("choice", ["photo ID", "a passport or driving licence"]),
                "Visitors must show {v} at reception.",
                "What ID must visitors show at reception?",
                "{v}.",
                "Arrival",
            ),
            S(
                "max_visit_days",
                ("int", 3, 10, " days"),
                "A visitor pass can be issued for up to {v}, and longer visits need a contractor badge.",
                "For how long can a visitor pass be issued?",
                "Up to {v}.",
                "Passes",
            ),
            S(
                "visitor_spaces",
                ("int", 4, 12, " spaces"),
                "There are {v} reserved for visitor parking.",
                "How many visitor parking spaces are there?",
                "{v}.",
                "Parking",
            ),
        ),
    ),
    Topic(
        "facilities-booking",
        "operations",
        "Rooms, Desks and Catering Booking Guide",
        "Facilities",
        "staff",
        "This guide explains how to book meeting rooms, hot desks and catering.",
        (
            S(
                "room_horizon",
                ("int", 30, 60, " days"),
                "Meeting rooms can be booked up to {v} ahead.",
                "How far ahead can meeting rooms be booked?",
                "Up to {v} ahead.",
                "Rooms",
            ),
            S(
                "noshow_release",
                ("int", 10, 15, " minutes"),
                "A booking is released if nobody checks in within {v} of the start time.",
                "After how long is an unattended room booking released?",
                "After {v}.",
                "Rooms",
            ),
            S(
                "recurring_max",
                ("int", 4, 12, " weeks"),
                "Recurring bookings can run for up to {v} before they must be renewed.",
                "How long can a recurring room booking run?",
                "Up to {v}.",
                "Rooms",
            ),
            S(
                "catering_lead",
                ("int", 2, 5, " working days"),
                "Catering orders must be placed at least {v} before the event.",
                "How much notice is needed for a catering order?",
                "At least {v}.",
                "Catering",
            ),
            S(
                "hotdesk_max",
                ("int", 3, 5, " days"),
                "Hot desks can be booked for up to {v} in a row.",
                "How many days in a row can a hot desk be booked?",
                "Up to {v}.",
                "Hot desks",
            ),
        ),
    ),
    Topic(
        "health-safety",
        "operations",
        "Health and Safety Arrangements",
        "Facilities",
        "all",
        "This document summarises first aid, fire safety and accident reporting on Fernhill sites.",
        (
            S(
                "firstaider_ratio",
                ("int", 30, 50, " employees"),
                "There is at least one trained first aider for every {v} on site.",
                "What is the ratio of first aiders to employees?",
                "At least one for every {v}.",
                "First aid",
            ),
            S(
                "fire_drill",
                ("choice", ["six months", "twelve months"]),
                "Fire evacuation drills are held every {v}.",
                "How often are fire drills held?",
                "Every {v}.",
                "Fire safety",
            ),
            S(
                "accident_report",
                ("int", 12, 24, " hours"),
                "Accidents and near misses must be reported within {v}.",
                "How quickly must accidents and near misses be reported?",
                "Within {v}.",
                "Accidents",
            ),
            S(
                "dse_interval",
                ("choice", ["12 months", "24 months"]),
                "Display screen equipment assessments are repeated every {v}.",
                "How often are workstation assessments repeated?",
                "Every {v}.",
                "Workstations",
            ),
            S(
                "assembly_point",
                ("choice", ["Car Park B", "the Front Lawn", "the Courtyard"]),
                "The evacuation assembly point is {v}.",
                "Where is the evacuation assembly point?",
                "{v}.",
                "Fire safety",
            ),
        ),
    ),
)

#: Topics that also get an older, superseded version of the policy document.
OLD_VERSION_TOPICS = (
    "annual-leave",
    "remote-working",
    "password-policy",
    "laptop-refresh",
    "expense-claims",
    "purchase-approvals",
    "data-retention",
    "health-safety",
)
#: Of those, the old version says so in its text. The others are only marked in metadata.
OLD_VERSION_LABELLED = ("annual-leave", "password-policy", "expense-claims", "data-retention")

#: Policy documents copied (with a trivial edit) into another department's team-share.
NEAR_DUPLICATES = (
    ("parental-leave", "operations"),
    ("vpn-access", "finance"),
    ("travel-booking", "hr"),
    ("nda-policy", "it"),
    ("office-access", "legal"),
    ("visitor-policy", "finance"),
    ("facilities-booking", "it"),
    ("incident-reporting", "legal"),
)

#: Topics that exist as a UK document and a US variant (region ambiguity).
REGION_TOPICS = ("annual-leave", "parental-leave", "remote-working")

POLICY_FORMATS = ("docx", "pdf", "md", "html")

PROJECT_NAMES = (
    "Larch",
    "Juniper",
    "Sorrel",
    "Bramble",
    "Alder",
    "Hazel",
    "Rowan",
    "Teasel",
    "Yarrow",
    "Fennel",
)
FIRST_NAMES = (
    "Amira",
    "Ben",
    "Chloe",
    "Dev",
    "Elena",
    "Femi",
    "Grace",
    "Hamid",
    "Isla",
    "Jonas",
    "Kofi",
    "Leah",
    "Mateo",
    "Nora",
    "Omar",
    "Priya",
    "Quinn",
    "Ravi",
    "Sana",
    "Theo",
)
NOISE_ITEMS = (
    "Reviewed the backlog for Project {project}; the next milestone is {date}.",
    "{name} will own the follow-up on the {project} supplier questions.",
    "Agreed to move the monthly check-in to {date}.",
    "The team room on level 2 holds {n} people, so larger sessions move to the atrium.",
    "{name} shared the draft plan for Project {project} and asked for comments by {date}.",
    "Reminder: the quarterly all-hands is on {date}; slides are due the week before.",
    "Open question from {name}: do we need a separate sign-off for the {project} pilot?",
    "Lunch-and-learn on {date} covers lessons learned from Project {project}.",
    "The {project} workshop is booked for {date}; {n} people have confirmed.",
    "Parked: renaming the shared mailbox until after Project {project} wraps up.",
)

#: Neutral filler sentences for the long handbooks. They state no policy values on purpose.
BACKGROUND = (
    "We review this policy every year with input from employees and managers.",
    "The aim is to keep the rules fair, consistent and easy to follow.",
    "Where a rule has exceptions, the exception process is described in the section it affects.",
    "Managers are responsible for applying the policy consistently within their teams.",
    "If something here is unclear, ask the owning team before acting on your own reading.",
    "Changes to this policy are announced by email and recorded in the document history.",
    "This guidance applies equally to permanent employees and, where stated, to contractors.",
    "The policy is written in plain language so that it can be applied without specialist knowledge.",
    "Colleagues who notice a problem with the policy are encouraged to tell the owning team.",
    "Local arrangements agreed before this version took effect remain valid until they are reviewed.",
    "Records created under this policy are kept in line with the records retention schedule.",
    "Training on the main points is available through the learning portal.",
    "Feedback from the last review helped shape the current wording.",
    "Teams may add detail for their own work, as long as it does not conflict with this policy.",
)
