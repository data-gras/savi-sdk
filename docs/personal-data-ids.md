# Australian and Indian ID numbers

[Back to the README](https://github.com/data-gras/savi-sdk#readme)

With the `pii` add-on, savi-sdk flags these identifiers in prompts and replaces them with `<REDACTED>` in what it sends to SAVI. The prompt sent to your model provider is not changed.

| Entity | What it is | Check used | Confidence |
|---|---|---|---|
| `AU_ABN` | Australian Business Number, 11 digits | ABR check: subtract 1 from the first digit, weight, divisible by 89 | checksum-verified |
| `AU_ACN` | Australian Company Number, 9 digits | weights 8 to 1, complement check digit | checksum-verified |
| `AU_TFN` | Tax File Number, 9 digits | weights 1,4,3,7,5,8,6,9,10, divisible by 11 | checksum-verified |
| `AU_MEDICARE` | Medicare card number, 10 digits (an 11th, the individual reference number, is allowed) | first digit 2 to 6; 9th digit is the weighted sum of the first 8 mod 10 | checksum-verified |
| `IN_AADHAAR` | Aadhaar, 12 digits | never starts with 0 or 1; Verhoeff check digit | checksum-verified |
| `IN_PAN` | Permanent Account Number, `AAAAA9999A` | structure only, see below | structure-only |
| `IN_UPI_ID` | UPI ID, `name@handle` | structure only, see below | context-required |

All seven are on by default, along with the generic types (names, e-mail addresses, phone numbers, card numbers and others). Install with `pip install "savi-sdk[pii]"` and `python -m spacy download en_core_web_lg`.

A check digit tells you a number could be a real ID. It cannot tell you the number was issued to anyone. `checksum-verified` means the check digit passed; `structure-only` means the shape is right but there is no check digit to test; `context-required` means the shape alone is too common, so a naming word or a mobile number is also needed (see below).

`tests/test_pii.py` reads the entity column of this table and fails if any entity is missing from the defaults or is not produced by the recognizers savi-sdk loads.

## When a number is flagged

A number is flagged only when it is written the way the ID is issued and its check digit passes. Some shapes are common in ordinary data, so those also need a naming word within 40 characters, before or after:

| Written as | Flagged without a naming word? | Naming words |
|---|---|---|
| ABN `51 824 753 556` | yes | |
| Medicare `2123 45670 1` | yes | |
| Aadhaar `2341 2341 2346` or with hyphens | yes | |
| PAN in capitals, `ABCPE1234F` | yes | |
| `123 456 782`: TFN and ACN share this shape | no | TFN: `tfn`, `tax file`. ACN: `acn`, `company number` |
| Any ID as a bare run of digits, such as `123456782` | no | ABN: `abn`, `business number`. Medicare: `medicare`. Aadhaar: `aadhaar`, `aadhar`, `uidai`. Plus the TFN and ACN words |
| PAN in lower case | no | `pan`, `permanent account` |
| UPI ID | only when the part before `@` is a 10-digit Indian mobile number | `upi`, `vpa`, `gpay`, `google pay`, `phonepe`, `paytm`, `bhim` |

Naming words are matched without regard to case, including inside keys such as `tfn_number` or `taxFileNumber`. A short word must stand alone, so `pancake` does not count as `pan`.

Without these rules, ordinary numbers would be flagged often. Of 200,000 random 9-digit numbers, 9.24% pass the TFN check and 10.17% pass the ACN check. Of 200,000 random 12-digit numbers, 8.01% pass the Aadhaar check, and AWS account IDs are 12 digits.

Other rules:

- A number is not flagged when it touches more digits, letters or a decimal point. The first 12 digits of a 16-digit card number are not read as an Aadhaar number, and `2123 45670 1.2` is not a Medicare number.
- An address with a domain after the handle, such as `ravi@okhdfcbank.com`, is an e-mail address, not a UPI ID.
- Each identifier counts once. A phone number or date found inside a Medicare or Aadhaar number is dropped, so the report does not count one ID as three kinds of personal data.

## What is not covered

- Older 8-digit TFNs.
- Aadhaar Virtual IDs (16 digits).
- A PAN's last letter is a check character, but its method is not published, so savi-sdk checks only the structure: five letters, four digits, a letter. The fourth letter is the holder type: A, B, C, F, G, H, J, L, P or T, plus K, which python-stdnum also accepts (it describes K as "Krish (Trust Krish)"). savi-sdk keeps K because missing a real PAN costs more than the extra strings it lets through. Serial `0000` is rejected.
- UPI IDs whose local part is not a mobile number, unless a naming word is nearby. NPCI's list of handles could not be read from its website, so savi-sdk does not use a handle list.
- Indian GSTIN, passport, voter ID and vehicle registration numbers.
- Other countries' ID numbers. Presidio ships recognizers for some of them, but most are switched off. If you name one in `pii_entities` and it is not loaded, savi-sdk logs a warning that names it.

## Why savi-sdk has its own recognizer

In Presidio 2.2.366 the Australian and Indian recognizers are switched off by default. savi-sdk 0.21.0 listed `AU_ABN`, `AU_ACN`, `AU_TFN` and `AU_MEDICARE` as defaults but did not switch them on, so with that Presidio release none of them was detected, and a Medicare number was reported as a phone number and a date.

savi-sdk now removes any Presidio recognizer for these seven names and registers its own, so a later Presidio release cannot change what is detected.

## How the figures were measured

**Check digits.** `scripts/check_ids_against_stdnum.py` compares savi-sdk's checks with [python-stdnum](https://arthurdejong.org/python-stdnum/) 2.2 on 200,000 random numbers per type, with a fixed seed:

| Type | Random values that pass | Disagreements with python-stdnum |
|---|---|---|
| ABN, 11 digits | 1.06% | 23, all starting `10` (below) |
| ACN, 9 digits | 10.17% | 0 |
| TFN, 9 digits | 9.24% | 0 |
| Aadhaar, 12 digits | 8.01% | 0 |
| PAN, `AAAAA9999A` | 42.46%, a structure check, not a check digit: 11 of 26 holder letters is 42.31% | 0 (structure check) |
| Medicare, 10 digits | 4.99% | python-stdnum has no Medicare check |

The ABN difference: the ABR's published check accepts a first pair of `10`, because 10 and 99 leave the same remainder after dividing by 89. python-stdnum only accepts pairs from 11 to 99. savi-sdk follows the ABR. The 23 numbers are 0.01% of those tested.

**Ordinary data.** `tests/test_pii_ids.py` runs on every commit. It checks that:

- 36 everyday strings are never flagged, including AWS account IDs, order and invoice numbers that pass a check digit, card numbers, Australian and Indian phone numbers, timestamps, UUIDs, Git hashes, ISBNs, e-mail addresses and `git@github.com`;
- 40,000 random bare digit runs of 9, 10, 11 and 12 digits (10,000 of each, fixed seed) are never flagged without a naming word;
- with `tfn` written next to them, 8% to 10% of 20,000 random 9-digit numbers are flagged, as the mod-11 check implies;
- 19 correctly written IDs are flagged.

## Sources

- ABN check: Australian Business Register, [Format of the ABN](https://abr.business.gov.au/Help/AbnFormat). Its example is `51 824 753 556`.
- ACN: ASIC, [Australian Company Number](https://asic.gov.au/for-business/registering-a-company/steps-to-register-a-company/australian-company-numbers/australian-company-number-digit-check/), 9 digits, written `123 456 789`. Check digit method as in python-stdnum `stdnum.au.acn`.
- TFN: the ATO does not publish the check. Method as in python-stdnum `stdnum.au.tfn`.
- Medicare: Services Australia does not publish the check. Method as in Presidio's `AuMedicareRecognizer`.
- Aadhaar: 12 digits, first digit 2 to 9, Verhoeff check, as in python-stdnum `stdnum.in_.aadhaar` and Microsoft Purview's [Aadhaar definition](https://learn.microsoft.com/en-us/purview/sit-defn-india-unique-identification-number).
- PAN: Income Tax Department, [FAQs on PAN](https://www.incometaxindia.gov.in/documents/d/guest/faqs-on-permanent-account-number) (the fifth character is the first letter of the surname or name). Holder-type letters as in python-stdnum `stdnum.in_.pan`.
