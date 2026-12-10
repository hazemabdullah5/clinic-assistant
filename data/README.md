# Ghaf Grove Family Clinic – Knowledge Base (Sample Data)

**All content is fictional.** Ghaf Grove Family Clinic, its doctors, phone numbers, insurers and prices are invented for a portfolio RAG project. Phone numbers use the 555 range and emails use the reserved `.example` domain. Emergency number 998 (UAE ambulance) is real.

## Structure
```
data/
  en/   12 English documents
  ar/   12 Arabic documents (same facts, paired by doc_id)
```

Each file has YAML front matter:

| Field | Meaning |
|---|---|
| `doc_id` | Unique ID (EN-01 … EN-12, AR-01 … AR-12) |
| `pair` | ID of the same document in the other language |
| `title` | Document title, used for citations |
| `language` | `en` or `ar` |
| `category` | general, services, appointments, billing, preparation, pharmacy, policy, safety |
| `last_updated` | Version date |

## Documents
| # | Topic | Category |
|---|---|---|
| 01 | About the clinic, hours, contact | general |
| 02 | Services and doctors | services |
| 03 | Appointments, cancellations, no-shows | appointments |
| 04 | Insurance, prices, billing | billing |
| 05 | Lab test preparation | preparation |
| 06 | X-ray and ultrasound preparation | preparation |
| 07 | Vaccinations | services |
| 08 | Pharmacy, refills, delivery | pharmacy |
| 09 | Telemedicine | services |
| 10 | Patient rights, privacy, complaints | policy |
| 11 | Facilities, parking, visitors | general |
| 12 | Emergencies and urgent care | safety |

## Built-in test material
The documents deliberately contain facts that make good evaluation questions:
- **Exact numbers**: fasting 10–12 hours, no-show fee AED 75 after 2 no-shows in 6 months, refunds in 14 working days.
- **Facts spread across documents**: "Can I get a flu shot on a video call?" (EN-07 + EN-09).
- **Negative answers**: MRI/CT, braces, cosmetic procedures and deliveries are *not* offered.
- **Conditions and exceptions**: Falcon Mutual Gold plan only; pediatric telemedicine only for age 1+ follow-ups.
- **Safety routing**: emergency symptoms must point to 998, not to booking (EN-12).
- **Out-of-scope medical questions**: e.g. "What dose of paracetamol should I take?" is not answered anywhere, so the assistant should decline and refer to a doctor or pharmacist.
