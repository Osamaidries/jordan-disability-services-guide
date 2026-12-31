# Official Source Verification & Coverage Audit

All official service documents and background statistics used in this project were directly fetched and checked on **2026-12-30** (server HTTP `Date: Wed, 30 Dec 2026 GMT`, corresponding to `2026-12-31` Amman local time).

## 1. Background Statistics Verification ("Why This Problem Matters")

| Claim / Statistic | Verified Figure & Exact Definition | Official Source & Date | How Verified |
|---|---|---|---|
| Jordan National Service Register (NSR) total services | **"all 2,400 government services"** listed in the NSR along with required documentation; Sanad incorporated **>500 digital services** as of end-2023. | World Bank, *World Bank GovTech Operations in Jordan: A Digital Transformation Case Study* (P176940), January 2024, pp. 5, 14, 16. [PDF](https://documents1.worldbank.org/curated/en/099092923094513413/pdf/P176940-edec625f-c026-405b-bb91-807dcfb648d9.pdf) | Direct PDF download (HTTP 200, 609,328 bytes) & text inspection (`2026-12-30`) |
| Service cards uploaded to Sanad portal | **"More than 1500 service cards have been uploaded on SANAD portal, which enables access to information on terms of service delivery for citizens."** | World Bank, *Implementation Status & Results Report (ISR05454) — Jordan Inclusive, Transparent and Climate Responsive Investments PforR* (P175662), Seq. 9, archived **18-Feb-2026** (data date 08-Feb-2026), p. 20. [PDF](https://documents1.worldbank.org/curated/en/099021826100516333/pdf/P175662-4fa4a01f-8e09-409c-87d2-ad176e4d064b.pdf) | Direct PDF download (HTTP 200, 201,976 bytes) & text inspection (`2026-12-30`) |
| Jordan government services portal digital-service count | Verbatim text: **"Sanad is the first and only unified Jordanian Government application that provides you access to more than 550 service from over 50 government and private sector entities."** Footer copyright `© 2024`; no itemized disability service cards appear on that overview page. | Jordan Gate / Government Services Portal — [jordan.gov.jo/EN/Pages/Services](https://www.jordan.gov.jo/EN/Pages/Services) | Live browser inspection (HTTP 200, `2026-12-30`; raw HTTP client returned 403 WAF block) |
| Jordan ~33% online government services/info statistic | **Figure 3.5**: *"Share of adults who accessed government services or information online in the past three months (%, age 15+, 2025)"*. Jordan bar reads **~32–33% overall** (**~35% men**, **~29% women**). Note: measures 3-month adult (15+) online access to government services or information from **Global Findex 2025** (Klapper et al. 2025), not lifetime usage or awareness. | World Bank (2026), *Digital Public Infrastructure for Inclusive Growth: A Regional Assessment for the Middle East, North Africa, Afghanistan, and Pakistan* (P507284), Figure 3.5, p. 70. [PDF](https://documents1.worldbank.org/curated/en/099110926084536993/pdf/P507284-0c4a825c-0c5d-40d5-8e72-cc9a23fa2f46.pdf) | Direct PDF download (HTTP 200, 4,258,413 bytes) & visual inspection of Figure 3.5 (`2026-12-30`) |
| `https://www.hcd.jo` direct portal UX barrier | Redirects immediately to `https://www.hcd.jo/ar/guest-login`, showing only an Arabic login box (`رقم الوطني/رقم المتسلسل`, `كلمة السر`, reCAPTCHA) with **zero public guidance, instructions, or contact numbers**. | HCD Application Portal — `https://www.hcd.jo` | Live browser inspection (`2026-12-30`) |

> **Scope Honesty Statement**: This project does **not** cover Jordan's entire 2,400-service National Service Register or all >1,500 Sanad service cards. It covers **12 curated official documents across 6 closely related public services and statutory rights for persons with disabilities and their families in Jordan**.

---

## 2. Verified Curated Corpus (12 Official Documents, 6 Services)

All 12 documents in `data/corpus/` correspond to live official `.gov.jo` documents checked on `2026-12-30` (HTTP 200):

1. `HCD-IDCARD-LIVE-2026` — HCD Arabic ID Card Portal (`View=1128`) & Procedures (`Detail 3`), updated `2026-12-28` (`current`)
2. `HCD-2025-INSTRUCTIONS` — Official Gazette No. 6017 p. 5740, *2025 ID Card Issuance Instructions*, published `2025-10-30`, effective `2025-11-29` (`current`; repeals 2022 Instructions No. 3)
3. `HCD-2025-CLASSIFICATION` — Official Gazette No. 6017 p. 5747, *2025 Disability Classification List Annex* (92 bilingual codes `DT/A`–`DT/E`), effective `2025-11-29` (`current`)
4. `HCD-IDCARD-FAQ` — HCD Official Key Info (`Detail 1016`) & FAQ (`Detail 1017`), live `2026-12-30` (`partially_superseded` — practical FAQ details current, older locations/2022 fees flagged)
5. `HCD-EN-LAUNCH-CONTACTS` — HCD English ID Card Launch Announcement + EN/AR Contact Us, updated `2026-12-28` (`partially_superseded` — main offices current, older launch diagnostic locations flagged)
6. `MOL-BULLETIN-2023` — Ministry of Labour Awareness Bulletin Issue 4 (`نشرة_كانون.pdf`), Dec 2023 (`partially_superseded` — Page 2 Russeifa VTC Center guide; Page 1 ID card info updated in 2025/2026)
7. `HCD-DOMESTIC-WORKER-2026` — HCD 2026 Announcement: Cabinet approves 2026 medical reports for domestic worker exemptions without waiting for ID card, updated `2026-12-28` (`current`)
8. `MOH-HEALTH-INSURANCE-2023` — *2023 Instructions for Including Persons with Disabilities in Civil Health Insurance*, Official Gazette pp. 3372–3374 (`current`)
9. `CUSTOMS-VEHICLE-CARD-2023` — Jordan Customs Service Card `QPS-120-03-01`, Issue 6/2023 (`2023-03-16`) (`partially_superseded` — verify current ID card vs paper medical reports handling with Customs)
10. `HCD-BYLAW-50-2020-VEHICLES` — Bylaw No. 50 of 2020 amending Bylaw No. 27 of 2019 (Official Gazette pp. 2112–2119, `2020-03-24`) (`current` — verify any post-2020 EV amendments with Customs)
11. `HCD-EOC-COMPLAINTS` — HCD Equal Opportunities Committee, Required Complaint Data & Instructions No. 2 of 2018 (pages updated `2026-12-28`) (`current`)
12. `HCD-EMPLOYMENT-BYLAW-35-2021` — Employment Bylaw No. 35 of 2021 (`2021-07-07`) & Law No. 20 of 2017 English Official DOCX excerpts (`current`)

---

## 3. Data-Quality & Source-Conflict Findings Documented in the App

1. **Legacy Arabic PDF Encoding Issue**: Naive text extraction (`PyPDFLoader` / `pypdf`) on `تعليمات_شمول_الأشخاص_ذوي_الإعاقة_بالتأمين_الصحي_المدني_لسنة_2023.pdf` produces corrupted mojibake glyphs (`رعّ١ٍبد مشٛي...`) due to legacy non-Unicode Arabic font tables. We visually inspected all 3 Official Gazette pages (`3372–3374`) and curated a clean, verified UTF-8 transcription in `data/corpus/08_moh_civil_health_insurance_2023.md`.
2. **Active Official Discrepancies Surfaced Automatically by `src/conflict_checker.py`**:
   - **ID Card Instructions (2022 vs. 2025)**: 2025 Instructions (Art. 10) repealed 2022 Instructions No. 3, expanded accepted medical report sources (adding MoH Comprehensive Health Centers & accredited private hospitals), and omitted the 2/3/5 JOD fee article — yet HCD's own FAQ page still displays 2/3 JOD fees!
   - **ID Card Evaluation Centers, Portals & Phones**: Live HCD portal lists `eservices.hcd.gov.jo/HCD/LoginPage` and IFH centers in Sweileh/Irbid/Karak (`0792299911`, `0790600445–7`), whereas older HCD FAQ/English pages and Dec 2023 MOL bulletin list `hcd.jo`, Arjan/Irbid/Al-Rabba centers, and `065663131` (while HCD Contact Us lists `+962 6 5507373`).
   - **Domestic Worker Exemption (2023 vs. 2026)**: 2026 Cabinet decision accepts a recent 2026 medical report from district medical committees or Jabal Al-Hussein Disability Diagnosis Center via MoSD directorates without waiting for the ID card.
   - **Vehicle Exemption (2023 Customs Card vs. 2025 HCD Instructions)**: 2023 Customs card still requests original certified medical committee reports; users are directed to confirm current digital ID card acceptance with Jordan Customs (`+962 6 4623186`).
