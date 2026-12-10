import random

import pytest

from savi import pii_ids as P
from savi.pii_ids import find_ids


def hits(text, entities=None):
    return [(e, text[s:end]) for e, s, end in find_ids(text, entities)]


def _aadhaar_example():
    # Built from the check rule, not a real person's number.
    for n in range(234123412340, 234123412350):
        if P.aadhaar_valid(str(n)):
            return str(n)


AADHAAR = _aadhaar_example()


def _verhoeff_complete(body):
    return next(body + d for d in "0123456789" if P.verhoeff_valid(body + d))


def _medicare_complete(first8, issue="1"):
    check = sum(int(c) * w for c, w in zip(first8, (1, 3, 7, 9, 1, 3, 7, 9))) % 10
    return first8 + str(check) + issue


# --- check digits -----------------------------------------------------------

def test_abn_official_example_and_one_digit_change():
    assert P.abn_valid("51824753556")  # the ABR's worked example
    assert not P.abn_valid("51824753557")
    assert not P.abn_valid("01824753556")


def test_acn_tfn_medicare_examples():
    assert P.acn_valid("004085616")
    assert P.acn_valid("000000180")  # check digit 0, the case a missing "% 10" gets wrong
    assert not P.acn_valid("004085617")
    assert P.tfn_valid("123456782")
    assert not P.tfn_valid("123456783")
    assert P.medicare_valid("2123456701")
    assert P.medicare_valid("21234567011")  # with individual reference number
    assert not P.medicare_valid("2123456711")
    for first in "01789":  # check digit right, first digit outside 2-6
        assert not P.medicare_valid(_medicare_complete(first + "1234567"))
    assert P.medicare_valid(_medicare_complete("61234567"))


def test_aadhaar_rules():
    assert P.aadhaar_valid(AADHAAR)
    assert not P.aadhaar_valid(AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10))
    for first in "01":  # Verhoeff passes, but Aadhaar never starts 0 or 1
        n = _verhoeff_complete(first + AADHAAR[1:11])
        assert P.verhoeff_valid(n) and not P.aadhaar_valid(n)


def test_verhoeff_catches_every_single_digit_change_and_adjacent_swap():
    for i in range(12):
        for d in "0123456789":
            if d != AADHAAR[i]:
                assert not P.verhoeff_valid(AADHAAR[:i] + d + AADHAAR[i + 1:])
    for i in range(11):
        if AADHAAR[i] != AADHAAR[i + 1]:
            swapped = AADHAAR[:i] + AADHAAR[i + 1] + AADHAAR[i] + AADHAAR[i + 2:]
            assert not P.verhoeff_valid(swapped)


def test_pan_structure():
    assert P.pan_valid("ABCPE1234F")
    assert not P.pan_valid("ABCXE1234F")  # X is not a holder type
    assert not P.pan_valid("ABCPE0000F")  # serial 0000 is never issued


# --- detection: what is flagged ---------------------------------------------

@pytest.mark.parametrize("text,entity,span", [
    ("Supplier ABN 51 824 753 556 on file", "AU_ABN", "51 824 753 556"),
    ("51 824 753 556", "AU_ABN", "51 824 753 556"),
    ("Medicare card 2123 45670 1", "AU_MEDICARE", "2123 45670 1"),
    ("card 2123 45670 1 1 please", "AU_MEDICARE", "2123 45670 1 1"),
    (f"ID {AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}", "IN_AADHAAR", f"{AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}"),
    (f"ID {AADHAAR[:4]}-{AADHAAR[4:8]}-{AADHAAR[8:]}", "IN_AADHAAR", f"{AADHAAR[:4]}-{AADHAAR[4:8]}-{AADHAAR[8:]}"),
    ("My TFN is 123 456 782", "AU_TFN", "123 456 782"),
    ('{"tfn_number": "123456782"}', "AU_TFN", "123456782"),
    ("taxFileNumber=123456782", "AU_TFN", "123456782"),
    ("ACN 004 085 616", "AU_ACN", "004 085 616"),
    ("abn: 51824753556", "AU_ABN", "51824753556"),
    ("medicare no 2123456701", "AU_MEDICARE", "2123456701"),
    (f"aadhaar {AADHAAR}", "IN_AADHAAR", AADHAAR),
    ("PAN is ABCPE1234F", "IN_PAN", "ABCPE1234F"),
    ("holder ABCPE1234F", "IN_PAN", "ABCPE1234F"),
    ("my pan abcpe1234f", "IN_PAN", "abcpe1234f"),
    ("UPI ravi.k@okhdfcbank please", "IN_UPI_ID", "ravi.k@okhdfcbank"),
    ("send to 9876543210@ybl", "IN_UPI_ID", "9876543210@ybl"),
    ("pay 919876543210@paytm", "IN_UPI_ID", "919876543210@paytm"),
])
def test_flags_real_shapes(text, entity, span):
    assert (entity, span) in hits(text)


def test_each_span_reported_once():
    found = hits("TFN 123 456 782")
    assert len(found) == 1


def test_entities_filter():
    assert hits("ABN 51 824 753 556", ["IN_PAN"]) == []
    assert hits("ABN 51 824 753 556", ["AU_ABN"]) == [("AU_ABN", "51 824 753 556")]


# --- detection: what is not flagged -----------------------------------------

# Everyday strings found in prompts and logs. None of them is an identifier.
NOT_IDS = [
    "AWS account 123456789012 billing",
    "account 234123412346 cost report",                # 12 digits, passes Verhoeff, no naming word
    "Order 123456782 shipped",                         # 9 digits, passes the TFN check, no naming word
    "Invoice 004085616 paid",                          # 9 digits, passes the ACN check
    "ref 51824753556",                                 # 11 digits, passes the ABN check
    "batch 2123456701 done",                           # 10 digits, passes the Medicare check
    "job ids 123 456 782 queued",                      # 3-3-3 shape, no naming word
    "Card 4111 1111 1111 1111",                        # card number, not Aadhaar
    "Call me on 0412 345 678",
    "Ring 98765 43210 for the order",
    "Mobile +61 412 345 678",
    "timestamp 1733822400000",
    "2026-12-10T09:30:00Z",
    "price 12345.678901",
    "version 2123 45670 1.2",                          # Medicare shape, but runs into a decimal
    "sha 3f2c9a1e4b7d8c6a5f0e1d2c3b4a59687f6e5d4c",
    "uuid 123e4567-e89b-12d3-a456-426614174000",
    "ISBN 978-0-306-40615-7",
    "IP 192.168.100.200",
    "SKU ABCDE12345",                                  # 5 letters 5 digits, not PAN
    "model GPT4O2024-08-06",
    "abcpe1234f",                                      # lower-case PAN shape, no naming word
    "ABCXE1234F",                                      # 4th letter is not a holder type
    "Email ravi.k@example.com",
    "Email ravi.k@example.co.in",
    "Email ravi@okhdfcbank.com",                       # a handle followed by a domain is e-mail
    "UPI receipts go to ravi@okhdfcbank.com",          # e-mail, even with a UPI word nearby
    "contact 9876543210@example.com",                  # mobile-number e-mail, not UPI
    f"Card {AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]} 4321",  # first 12 of 16 pass Verhoeff
    f"ids 4321 {AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}",
    "git@github.com:org/repo.git",
    "connect postgres@db",
    "user@localhost",
    "ping @ravi in the channel",
    "TFN 123 456 783",                                 # naming word, but the check digit fails
    "ABN 51 824 753 557",
]


@pytest.mark.parametrize("text", NOT_IDS)
def test_no_false_positive(text):
    assert hits(text) == []


def test_naming_word_must_stand_alone():
    assert hits("pancake 123 abcpe1234f") == []
    assert hits("tfnx 123456782") == []


def test_naming_word_too_far_away_does_not_count():
    # The whole word has to fit inside the window.
    assert hits("TFN" + " " * (P.CONTEXT_WINDOW - 2) + "123456782") == []
    assert hits("TFN" + " " * (P.CONTEXT_WINDOW - 3) + "123456782") == [("AU_TFN", "123456782")]


def test_random_digit_runs_without_a_naming_word_are_never_flagged():
    # Bare digit runs need a naming word, whatever their check digit. 10,000 per length, fixed seed.
    rng = random.Random(20261210)
    for length in (9, 10, 11, 12):
        for _ in range(10_000):
            n = "".join(rng.choice("0123456789") for _ in range(length))
            assert hits(f"value {n} recorded") == []


def test_random_digit_runs_with_a_naming_word_match_the_check_digit_rate():
    # With "tfn" nearby, about 1 in 11 random 9-digit numbers pass, as the mod-11 check implies.
    rng = random.Random(20261210)
    n_trials = 20_000
    flagged = sum(
        bool(hits(f"tfn {''.join(rng.choice('0123456789') for _ in range(9))}"))
        for _ in range(n_trials)
    )
    assert 0.08 < flagged / n_trials < 0.10
