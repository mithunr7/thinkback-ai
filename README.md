# ThinkBack AI — Class 10 Math Tutor

THE VIDEO LINK FOR THE DEMO - https://drive.google.com/file/d/15UJpwM3hRK3X_qWd5vU2r03Itg2qrTwO/view?usp=sharing

**Understand your mistakes. Learn how to solve them.**

ThinkBack AI is an interactive Class 10 mathematics tutoring and mistake-diagnosis application built on a **neuro-symbolic architecture**. A student uploads a photograph of a handwritten mathematics question and attempted solution; Gemini extracts the steps into structured expressions, the student verifies or corrects any uncertain handwriting at a confirmation gate, and a deterministic SymPy engine verifies every mathematical transition, localizes the earliest mistake, diagnoses the underlying misconception, and guides the student adaptively through progressive hints without prematurely revealing the final answer.

---

## 1. Problem Statement & Motivation

Generic LLM chatbots frequently struggle with two failure modes when helping students with mathematics homework:
1. **Unverified mathematical grading:** Pure language models can misjudge valid alternative solution steps or miss subtle algebraic slips.
2. **Premature answer-dumping:** Showing the full worked-out solution right away bypasses productive struggle and weakens conceptual retention.

ThinkBack AI addresses both problems by separating **perception & natural-language tutoring** (handled by Gemini) from **mathematical verification & pedagogical state control** (handled deterministically in Python with SymPy and a typed state machine).

---

## 2. Key Features

- **Multimodal Handwriting Extraction:** Uses `gemini-3.5-flash-lite` with `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)` to transcribe handwritten questions and ordered solution steps into strict Pydantic-validated JSON while preserving mistakes verbatim.
- **Handwriting Verification Gate:** Cross-checks every extracted expression with the local parser, highlights `medium`/`low` confidence or unparseable items, and lets students review, edit, add, or remove steps before grading.
- **Deterministic Three-Outcome Verifier:** Validates consecutive steps (`Question -> Step 1`, `Step 1 -> Step 2`, ...) using SymPy with explicit `VALID`, `INVALID`, and `UNABLE_TO_VERIFY` outcomes, pinpointing the **earliest** invalid transition.
- **Hybrid Misconception Diagnosis:** Matches common Class 10 algebra misconceptions via SymPy structural heuristics first, falling back to a schema-constrained Gemini classifier when needed.
- **4-Level Adaptive Socratic Tutor:** Escalates hints deterministically from a gentle Socratic question up to guided micro-scaffolding, guarded against premature final-answer leaks.
- **Final Substitution Verification:** Confirms solved answers (e.g., `x = 7` or `7 = x`) by substituting back into the original equation before completing the session.
- **Live Performance & API Diagnostics:** Includes an expandable **Under the Hood** panel displaying raw JSON contracts, per-stage latency breakdowns, cache hits, attempt counts, HTTP status codes, and sanitized failure categories.

---

## 3. Neuro-Symbolic Architecture

All modules communicate through typed Pydantic v2 schemas defined in [`src/schemas.py`](src/schemas.py):

| Layer | Module | Role |
| --- | --- | --- |
| **Perception** | [`src/extractor.py`](src/extractor.py) | Preprocesses uploaded images (`<= 12 MB`, max `2000 px`, EXIF auto-orient), calls `gemini-3.5-flash-lite` (`ThinkingLevel.MINIMAL`) for structured JSON extraction, cross-checks steps with `parse_math_step()`, and caches successful extractions per session. |
| **Safe Parsing** | [`src/parser.py`](src/parser.py) | Restricted tokenizer + recursive-descent math parser with strict character/variable whitelists, bounded length/depth/exponents, and safe SymPy AST construction (`Integer`, `Rational`, `Symbol`, `Add`, `Mul`, `Pow`, `Eq`). Never calls `eval()`, `exec()`, `sympify()`, or `parse_expr()`. |
| **Symbolic Verification** | [`src/verifier.py`](src/verifier.py) | Compares consecutive steps over real solution sets (`sympy.solveset(..., domain=S.Reals)`) for single-variable linear equations and `sympy.simplify(e1 - e2)` for algebraic expressions, returning `VALID`, `INVALID`, or `UNABLE_TO_VERIFY`. |
| **Misconception Diagnosis** | [`src/classifier.py`](src/classifier.py) | Runs deterministic SymPy pattern checks (`DISTRIBUTION_ERROR`, `SIGN_ERROR_TRANSPOSITION`, `BINOMIAL_IDENTITY_ERROR`, `FRACTION_OPERATION_ERROR`, `ARITHMETIC_SLIP`, `TRANSCRIPTION_ERROR`) with a structured Gemini fallback (`_classify_with_gemini`). |
| **Adaptive Tutoring** | [`src/tutor.py`](src/tutor.py) | Deterministic 4-level pedagogical state machine (`TutorSessionState`) paired with Gemini phrasing, leak detection (`_contains_answer_leak`), SymPy validation of every student mathematical reply, and deterministic offline fallbacks. |
| **Configuration & Telemetry** | [`src/config.py`](src/config.py) | Loads `.env`, manages cached `google-genai` clients with distinct extraction/text timeout & retry policies, records per-attempt durations (`CallTelemetry`), classifies failures, and redacts API keys/tokens (`sanitize_api_error`). |
| **Web UI** | [`app.py`](app.py) | Streamlit multi-screen interface (Landing, Upload, Learning Workspace, Completion, and Under-the-Hood diagnostics). |

---

## 4. End-to-End Application Workflow

1. **Landing (`Home`):** Introduces the workflow, supported prototype scope, and quick entry points to **Upload Handwritten Solution**, **Student A Demo**, or **Student B Demo**.
2. **Upload (`Upload`):** Accepts `PNG`, `JPG`, `JPEG`, or `WEBP` photos up to **12 MB** (enforced in both `app.py`/`src/extractor.py` and `.streamlit/config.toml`).
3. **Extraction & Handwriting Verification Gate:** Gemini transcribes the question and each written step without correcting mistakes. The student inspects rendered LaTeX previews, edits any uncertain expression, and clicks **Confirm & Verify Steps**.
4. **Symbolic Verification & Misconception Classification:** SymPy checks every transition from the question through the final step. If an `INVALID` transition exists, the earliest error step is localized and classified.
5. **Adaptive Tutoring Loop:** ThinkBack AI opens at Hint Level 1 (`socratic_nudge`). Each student reply is checked via `extract_math_candidate()` + `parse_math_step()` + `verify_transition()`:
   - Valid intermediate step -> `celebrate_and_advance`
   - Isolated final variable matching original equation -> `problem_completed` with substitution check
   - Unparseable/unsupported reply -> `clarify_unverified_math` (does not penalize or escalate hints)
   - Incorrect math or confusion -> increments `confused_turns` and advances hint level (`1 -> 4`)
6. **Completion:** Displays the verified final answer alongside the symbolic substitution check (`LHS = RHS`).

---

## 5. Technology Stack

- **Frontend / App Framework:** Streamlit (`streamlit>=1.38.0`)
- **Multimodal & Text LLM SDK:** Google GenAI Python SDK (`google-genai>=1.0.0`, defaulting to `gemini-3.5-flash-lite`)
- **Symbolic Math Engine:** SymPy (`sympy>=1.13.0`)
- **Data Contracts & Validation:** Pydantic v2 (`pydantic>=2.7.0`)
- **Image Processing:** Pillow (`pillow>=10.0.0`)
- **Environment Management:** `python-dotenv>=1.0.0`
- **Automated Testing:** `pytest>=8.0.0`

---

## 6. Supported Mathematics Scope

ThinkBack AI is an initial Class 10 algebra prototype and deliberately bounds what it claims to verify:

**Currently Implemented & Verified:**
- Single-variable linear equations (verified via `solveset` over $\mathbb{R}$)
- Distributive property and bracket expansion
- Algebraic polynomial simplification and basic squared-binomial identities (e.g., $(a \pm b)^2$)
- Arithmetic slips, transposition sign errors, and constant-denominator fraction operations

**Explicitly Outside Current Prototype Scope:**
- Quadratic equations and higher-degree non-identity equations ($\deg \ge 2$)
- Systems of linear equations in two variables and multi-variable equations
- Rational equations with variables in the denominator (rejected before SymPy division)
- Arithmetic Progressions (AP), geometry, trigonometry, coordinate geometry, mensuration, and statistics

Out-of-scope problems are flagged as `in_scope: false` during extraction or `UNABLE_TO_VERIFY` during symbolic checking—they are **never** guessed or falsely marked wrong.

---

## 7. Adaptive Tutoring: 4 Hint Levels & A/B Demo Comparison

ThinkBack AI enforces a deterministic 4-level hint progression:

1. **Level 1 (`socratic_nudge`):** Points to the erroneous step and asks a concise guiding question.
2. **Level 2 (`conceptual_rule_reminder`):** Explains the underlying algebraic rule (e.g., $a(b+c) = ab + ac$) and prompts the student to rewrite that step.
3. **Level 3 (`analogous_worked_example`):** Presents a simpler parallel example with different numbers illustrating the same rule.
4. **Level 4 (`guided_micro_scaffolding`):** Breaks that single line into a targeted fill-in-the-blank prompt without revealing the final value of the variable.

### Mandatory A/B Demo (`Student A` vs. `Student B`)

Both demos load the **same shared handwritten-style worksheet** ([`assets/sample_problem.png`](assets/sample_problem.png)) for `2(x - 3) + 4 = 12`, containing an intentional `DISTRIBUTION_ERROR` at Step 2 (`2x - 3 + 4 = 12`), and execute live through `parser.py`, `verifier.py`, `classifier.py`, and `tutor.py`:

- **Student A (`quick_adjuster`):** Receives the Level 1 Socratic nudge, immediately fixes Step 2 to `2x - 6 + 4 = 12`, and is verified `VALID` at Hint Level 1.
- **Student B (`needs_scaffolding`):** Expresses confusion across consecutive turns, escalating from Level 1 (`socratic_nudge`) $\to$ Level 2 (`conceptual_rule_reminder`) $\to$ Level 3 (`analogous_worked_example`) before correcting Step 2 to `2x - 6 + 4 = 12`.

---

## 8. Project Folder Structure

```text
ThinkBack/
├── .env.example                    # Template environment variables (no secrets)
├── .gitignore                      # Ignores .env, .venv/, __pycache__/, .pytest_cache/
├── .streamlit/
│   └── config.toml                 # Light warm theme and 12 MB maxUploadSize
├── README.md
├── app.py                          # Streamlit multi-screen UI and telemetry dashboard
├── requirements.txt                # Python package requirements
├── assets/
│   ├── demo_scripts.py             # Shared image fixture & Student A / B reply trajectories
│   ├── generate_samples.py         # Generator script for assets/sample_problem.png
│   └── sample_problem.png          # Shared notebook-style sample image for A/B demos
├── src/
│   ├── __init__.py
│   ├── classifier.py               # SymPy misconception heuristics + Gemini fallback
│   ├── config.py                   # Env config, cached Gemini clients, timeouts, retries, redaction
│   ├── extractor.py                # Image preprocessing, ThinkingLevel.MINIMAL extraction, caching
│   ├── parser.py                   # Restricted recursive-descent math parser
│   ├── schemas.py                  # Shared Pydantic v2 JSON data contracts
│   ├── tutor.py                    # 4-level adaptive state machine, leak guard, substitution check
│   └── verifier.py                 # 3-outcome deterministic SymPy transition verifier
└── tests/
    ├── test_classifier.py
    ├── test_demos_and_extractor.py
    ├── test_parser.py
    ├── test_performance_and_reliability.py
    ├── test_tutor_state.py
    └── test_verifier.py
```

---

## 9. Installation Instructions (Windows PowerShell)

Run the following commands from the project root (`d:\ThinkBack`):

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your local .env file from the template
Copy-Item .env.example .env
```

---

## 10. Gemini API Configuration

Open `.env` in an editor and set your Gemini API key (never commit `.env` or hardcode keys in source files):

```env
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

- `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` if omitted or blank.
- You can run Student A/B demos and deterministic SymPy verification even without an API key (the tutor falls back cleanly to built-in misconception-aware hints), while live photo extraction requires a valid `GEMINI_API_KEY`.

---

## 11. Running ThinkBack AI Locally

With your virtual environment activated:

```powershell
python -m streamlit run app.py
```

Streamlit will print the local URL (typically `http://localhost:8501`).

---

## 12. Executing the Test Suite

Run the full automated test suite (49 unit and SDK-mocked integration tests covering parsing, symbolic verification, misconception classification, A/B tutoring state transitions, caching, timeout/retry policies, error sanitization, and UI rendering guards):

```powershell
python -m pytest -v
```

---

## 13. Performance & Reliability Features

- **Fast Extraction via Minimal Thinking:** Image extraction passes `types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)` to `gemini-3.5-flash-lite` via `types.GenerateContentConfig`, avoiding unnecessary reasoning latency during transcription.
- **Session-Scoped Extraction Caching:** Successful extractions are cached in `st.session_state.extraction_cache` (LRU-bounded at `MAX_SESSION_CACHE_ENTRIES = 8`) keyed on `SHA256(original_image_bytes) + model_name + EXTRACTION_PROMPT_VERSION`. Failed extractions are never cached.
- **Workload-Specific Timeouts & Retry Policies:**
  - **Image extraction:** `60,000 ms` (60s) timeout with `attempts=1` and no automatic `504`, `408`, or `429` retries, preventing stacked multi-minute waits and allowing immediate manual retry on failure.
  - **Text tutoring & classification:** `15,000 ms` (15s) timeout with `HttpRetryOptions(attempts=2)` using exponential backoff with jitter (`initial_delay=0.5s`, `max_delay=1.5s`, `exp_base=2.0`, `jitter=0.5s`) for transient HTTP codes (`408, 500, 502, 503, 504`), plus one bounded retry for temporary `429` rate limits.
- **Permanent Error & Quota Guard:** Permanent client/auth/quota errors (`400`, `401`, `403`, `404`, and exhausted-quota `429`) fail immediately without retrying.
- **Safe Image Preprocessing:** Enforces the 12 MB upload limit (`MAX_IMAGE_UPLOAD_BYTES` & `.streamlit/config.toml`), checks image dimensions (`16 px` min, `40 MP` max pixel bomb guard), applies EXIF orientation correction, downscales oversized photos proportionally to `2000 px` max dimension, and preserves small crisp PNGs unchanged.
- **Secret-Safe Error Sanitization:** `sanitize_api_error()` redacts `AIza...` keys, `?key=` query params, and `Bearer` tokens before showing messages or storing diagnostics.

---

## 14. Known Limitations

- **Algebra-focused prototype scope:** Only single-variable linear equations, distributive property, basic polynomial simplification, and squared-binomial identities are verified; quadratics, 2-variable systems, AP, geometry, trigonometry, and variable-denominator rational equations return `UNABLE_TO_VERIFY` or `in_scope: false`.
- **Equivalence vs. pedagogical form:** `_verify_expressions()` proves symbolic algebraic equivalence (`simplify(e1 - e2) == 0`) rather than preferring expanded vs. factored notation.
- **Synthetic demo worksheet:** `assets/sample_problem.png` is a synthetic ruled-notebook image generated by `assets/generate_samples.py`; Student A/B demos inject the shared fixture transcription and scripted student replies while executing parsing, verification, diagnosis, and tutoring live.
- **Parser boundaries:** Inputs longer than 200 characters, nesting deeper than 16 parentheses, exponents above 12, or multi-letter function names are rejected by the restricted parser (`syntax_error` / `unsafe_rejected`).

---

## 15. Future Improvements

- Add modular verification strategies for **quadratic equations**, **two-variable linear systems**, and **arithmetic progressions** within `src/verifier.py` and `src/parser.py`.
- Add dedicated misconception heuristics and worked micro-scaffolds for multi-step rational and factorization problems.
- Support multi-page / multi-problem solution uploads and persistent student mastery tracking across sessions.
- Optionally apply `ThinkingLevel.MINIMAL` or streaming responses to `src/tutor.py` to further reduce conversational turn latency.
