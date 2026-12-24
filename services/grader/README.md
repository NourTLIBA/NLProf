# services/grader

Grading (code sandbox + rubric judge), plagiarism, safety verification, stats. Implements `/v1/grade`, `/v1/verify`, `/v1/answer-guard`, `/v1/stats`, and `/health`. Owner: Cylia (WBS 4, 6).

See `docs/PLAN.md` for tasks and `contracts/openapi.yaml` for the interface.

## Task 4.1 — Rubric Validation

- Schema: `contracts/schemas/rubric.json` (JSON Schema Draft 2020-12)
- Business-rule validator: `services/grader/rubric_validator.py`

## Task 4.2 — Sandboxed Python Runner

Untrusted student Python code is executed inside a single-use, hardened Docker container via `DockerPythonSandbox` (`services/grader/sandbox_runner.py`). Code is never executed with `eval()`, `exec()`, or a host subprocess.

### How It Works

1. `DockerPythonSandbox.run(code, stdin_data=None, timeout_seconds=None)` writes the submission to `main.py` inside a temporary directory.
2. It launches an ephemeral container (`docker run --rm`) from `nlprof-python-sandbox:latest` with `python3 -I -B /submission/main.py` (isolated mode, no `.pyc` writes).
3. The host enforces a strict wall-clock timeout and bounded output streaming via `subprocess.Popen(..., shell=False)` with concurrent reader/writer threads. On timeout or when `stdout`/`stderr` exceeds `max_output_bytes`, the process is killed and `docker rm -f <container_name>` is called immediately to ensure cleanup.
4. Captured `stdout` and `stderr` are capped at `max_output_bytes` (default `65536` bytes) and classified into `ExecutionStatus`:
   - `success`
   - `syntax_error`
   - `runtime_error`
   - `timeout`
   - `resource_limit` (e.g., OOM kill exit code `137`, `MemoryError`, `RecursionError`)
   - `sandbox_error` (Docker unavailable or container launch failure)

### Docker Security Restrictions

Each container runs with:
- `--network none` (no outbound or inbound network access)
- `--memory 128m --memory-swap 128m` (hard memory cap, swap disabled)
- `--cpus 0.5` (CPU quota)
- `--pids-limit 32` (prevents fork bombs)
- `--read-only` root filesystem + `--tmpfs /tmp:rw,noexec,nosuid,nodev,size=16m`
- `--cap-drop ALL` and `--security-opt no-new-privileges:true`
- `--user 10001:10001` (unprivileged non-root UID/GID)
- Single read-only submission mount (`-v <temp_dir>:/submission:ro`); no Docker socket or host filesystem mounts.

### Concurrency Control

`DockerPythonSandbox` bounds simultaneous container executions with a `threading.BoundedSemaphore` (`max_concurrent_containers`, default `4`) and a finite acquisition timeout (`queue_timeout_seconds`, default `15.0`).

- **Environment variables**: `NLPROF_SANDBOX_MAX_CONCURRENCY` (integer >= 1, default `4`) and `NLPROF_SANDBOX_QUEUE_TIMEOUT_SECONDS` (finite float >= 0, default `15.0`).
- **Separate timing**: `ExecutionResult.queue_wait_ms` records permit wait time independently of `ExecutionResult.duration_ms` (actual container execution time).
- **Capacity exhaustion**: When no permit becomes available before `queue_timeout_seconds`, `run()` returns `ExecutionStatus.SANDBOX_ERROR` (`error_type="SandboxCapacityError"`), which `POST /v1/grade` maps to HTTP `503` (`provider_unavailable`) without leaking permits or persisting partial submissions.
- **Per-test isolation**: Structured `unit_tests` intentionally run one ephemeral container per test rather than batching multiple tests into one container, preserving per-test state isolation, independent timeout/memory/PID budgets, and hidden-test confidentiality.

### Required Docker Setup

Build the sandbox image from the repository root:

```bash
docker build -t nlprof-python-sandbox:latest -f services/grader/sandbox/Dockerfile services/grader/sandbox
```

### Example Usage

```python
from services.grader.sandbox_runner import DockerPythonSandbox

sandbox = DockerPythonSandbox()
result = sandbox.run("print(sum(range(5)))")
print(result.status, result.stdout, result.duration_ms)
```
## Python Dependencies

Create and activate a virtual environment from the repository root:

```bash
python3 -m venv services/grader/.venv
source services/grader/.venv/bin/activate
pip install -r services/grader/requirements.txt
```

### Running Tests

Run all grader tests (unit tests run everywhere; live Docker integration tests run automatically when Docker and `nlprof-python-sandbox:latest` are available):

```bash
python -m unittest discover -s services/grader/tests -v
```

To manually run the malicious sample inside the sandbox (never run it directly on the host):

```python
from pathlib import Path
from services.grader.sandbox_runner import DockerPythonSandbox

code = Path("services/grader/samples/malicious_sample.py").read_text(encoding="utf-8")
print(DockerPythonSandbox().run(code))
```

### Known Security Limitations

- **Shared host kernel**: Standard Docker containers share the host Linux kernel; kernel-level vulnerabilities (or privileged Docker daemon misconfigurations) are not mitigated by containers alone (production deployments should add gVisor/Kata or Firecracker microVMs).
- **Docker daemon trust boundary**: The host service invoking `docker` can manage containers; the Docker socket must never be mounted inside the sandbox container.
- **Timing / CPU side channels**: `--cpus` limits average CPU bandwidth, not microarchitectural side channels.
- **Cold-start overhead**: Spawning a fresh container per submission adds ~150–400 ms latency compared to persistent worker pools, traded here for strict per-run isolation.

## Task 4.3 — Unit-Test-Based Python Code Scoring

Automated code scoring is implemented in `services/grader/code_scorer.py` and integrates `rubric_validator.py` with `sandbox_runner.py`.

### Architecture

- `rubric_validator.py`: Validates rubric JSON Schema and business rules.
- `sandbox_runner.py`: Executes untrusted Python code inside isolated Docker containers with bounded streaming output and strict resource limits.
- `code_scorer.py`: Orchestrates test execution, compares outputs/exceptions, computes criterion and rubric scores, and separates student-safe results from teacher/internal diagnostics.

### How Scoring Works

- **Function interface (`interface: "function"`)**: Generates an isolated harness executed inside the Docker container that imports/compiles the student module, invokes `function_name(*args, **kwargs)`, and returns a structured JSON result. Supports both `expected_output` (with strict `bool` vs. `int`/`float` comparison) and `expected_exception` (exact exception class name match).
- **Standard I/O interface (`interface: "stdin_stdout"`)**: Passes `stdin` directly to `DockerPythonSandbox.run()` and compares normalized `stdout` (`\r\n` normalized to `\n`, trailing newlines stripped; leading/internal whitespace and case preserved).
- **Point calculation**: `awarded_points = sum(points of passed tests)`, bounded to `[0, criterion.points]`. If allocated test points are less than `criterion.points` (e.g., `hybrid` criteria), no extra points are invented; `allocated_test_points` records the test-suite maximum.
- **Status classification**: `GradingStatus` (`passed`, `partial`, `failed`, `execution_error`, `sandbox_error`) distinguishes assertion failures from submission execution errors (syntax errors, empty submissions, timeouts, resource limits) and sandbox infrastructure errors.

### Hidden-Test Protection

- Tests with `visibility: "hidden"` are executed and included in `awarded_points`, `passed_tests`, and `failed_tests`.
- `score_criterion()` returns `StudentCodeScoreResult`, which excludes all hidden test IDs, names, descriptions, inputs, expected outputs, expected exceptions, and raw stack traces, exposing only aggregate counts and points in `hidden_summary`.
- `score_criterion_report()` and `score_rubric()` return both `.student` (`StudentCodeScoreResult`) and `.teacher` (`TeacherCodeScoreResult`) views.

### Example Usage

```python
import json
from pathlib import Path
from services.grader.code_scorer import score_rubric

rubric = json.loads(Path("data/rubrics/example_python_factorial.json").read_text(encoding="utf-8"))
student_code = (
    "def factorial(n):\n    if n < 0: raise ValueError('neg')\n    return 1 if n <= 1 else n * factorial(n - 1)\n"
)
report = score_rubric(student_code, rubric)
print(report.awarded_points, report.max_code_points, report.percentage)
```

### Running Tests

```bash
python -m unittest discover -s services/grader/tests -v
```

## Task 4.4 — Theory Scoring (LLM-as-a-Judge)

Theoretical, conceptual, and mathematical derivation answers are scored in `services/grader/theory_scorer.py` using an LLM-as-a-Judge at `temperature=0.0` with strictly validated JSON output.

### Architecture

- **`LLMClient` & `LLMConfig`**: Provider-agnostic interface (`generate_json(system_prompt, user_prompt, config)`) kept separate from scoring logic so any model backend can be injected without coupling to a single vendor SDK.
- **`MockLLMClient`**: Built-in offline client for deterministic unit tests and local development.
- **`TheoryScorer`**: Builds rubric-grounded prompts, isolates untrusted student submissions, retries malformed JSON up to `max_json_retries`, validates every field and point bound, computes totals in Python, and returns separated `.student` (`StudentTheoryScoreResult`) and `.teacher` (`TeacherTheoryScoreResult`) views inside `TheoryScoringReport`.

### How Rubric Criteria Are Passed to the LLM

`build_grading_prompts()` passes:
- The question and optional confidential `reference_answer` (marked do-not-reveal).
- Rubric-level `general_guidelines`.
- Each `llm_semantic` criterion's `id`, `name`, `points`, `description`, `expected_elements`, `grading_guidelines`, `performance_levels` (including `exemplar`), `partial_credit_rules`, `accepted_alternatives`, and `common_misconceptions`.
- The student's submission wrapped in `<student_answer_untrusted nonce="...">...</student_answer_untrusted>` with explicit instructions to ignore any commands or score overrides inside student text.

### JSON Response Validation & Partial Credit

- Raw model output must parse as a JSON object containing `criteria` and `overall_feedback`.
- Rejects missing criteria, duplicate `criterion_id`s, unexpected `criterion_id`s, non-numeric/boolean/NaN scores, negative scores, and scores exceeding `criterion.points` or `rubric.total_points`.
- Partial credit is guided by `performance_levels`, `partial_credit_rules`, and `common_misconceptions`, and final totals (`awarded_points`, `max_points`, `percentage`) are always computed and bounded in Python rather than trusting LLM-supplied totals.
- Student-facing feedback (`StudentCriterionFeedback`, `feedback_md`) omits internal `explanation` notes, raw model responses, and scrubs accidental echoes of confidential `reference_answer`, `exemplar`, or `grading_guidelines` snippets.

### Using the Mock LLM & Connecting a Real Provider

```python
from services.grader.theory_scorer import LLMConfig, MockLLMClient, TheoryScorer

mock_client = MockLLMClient(responses=[...])
scorer = TheoryScorer(mock_client, LLMConfig(model="mock-judge", temperature=0.0))
report = scorer.score_report(question, student_answer, rubric, reference_answer=ref)
```

To connect a real LLM provider later (without modifying `TheoryScorer`), implement a class satisfying the `LLMClient` protocol:

```python
class RealLLMClient:
    def __init__(self, api_key: str, base_url: str) -> None: ...
    def generate_json(self, system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
        # Call provider with temperature=config.temperature, timeout=config.timeout_seconds,
        # and JSON response_format enabled; raise TimeoutError or LLMProviderError on failure.
        ...
```

Load credentials from environment variables at service startup—never hardcode API keys.

### Error Handling

- **Empty submissions**: Short-circuit deterministically to `TheoryGradingStatus.EMPTY_SUBMISSION` with `0.0` points without calling the LLM.
- **Input/rubric errors**: Raise `InvalidGradingInputError` (empty question, non-string answer, invalid rubric, or no matching criteria).
- **Provider/timeout errors**: Raise `LLMTimeoutError` or `LLMProviderError` without retrying into fabricated grades.
- **Malformed/invalid model JSON**: Retries up to `LLMConfig.max_json_retries` with an error hint; raises `LLMResponseValidationError` if still invalid.

### Running Tests

```bash
python -m unittest discover -s services/grader/tests -v
```

## Task 4.5 — Plagiarism / Similarity Detection

Static, deterministic similarity detection is implemented in `services/grader/plagiarism_detector.py` (no external dependencies, no code execution, and no `eval()`/`exec()`).

### Detection Approach & Architecture

- **`SubmissionRecord` & scoping**: Submissions are grouped strictly by `(assignment_id, question_id, kind)` so unrelated assignments or questions are never compared. Duplicate entries for the same `(assignment_id, question_id, kind, student_id)` are deduplicated (keeping the latest) to prevent self-comparisons and duplicate pair outputs.
- **Python code (`SubmissionKind.CODE`)**:
  - **Canonical AST subtree Jaccard (`ast_subtree_jaccard`)**: Strips docstrings and renames user-defined functions, classes, parameters, and local variables canonically per subtree while preserving Python keywords, operators, literals, and built-ins. This detects whitespace, comment, identifier-renaming, and reordered independent statement edits while distinguishing distinct algorithms or logic.
  - **Normalized token k-shingle Jaccard (`token_ngram_jaccard`)**: Uses Python's `tokenize` module (with a safe regex lexical fallback on `SyntaxError`) to strip comments/whitespace and normalize identifiers into k-shingles (`k=4` by default).
  - **Optional `starter_code` subtraction**: Subtracts shared starter/template shingles and AST signatures so common instructor boilerplate does not inflate similarity.
- **Natural-language text (`SubmissionKind.TEXT`)**:
  - Combines normalized word n-gram Jaccard (`k=3`) and pairwise TF-IDF cosine similarity (`text_ngram_and_tfidf_cosine`).

### Similarity Metrics & Thresholds

- For valid Python code, `similarity = ast_weight * ast_subtree_jaccard + (1 - ast_weight) * token_ngram_jaccard` (`ast_weight=0.5` by default). Both component scores are reported individually in `component_scores` alongside `SimilarityEvidence`.
- Default thresholds in `PlagiarismConfig`:
  - `review_threshold = 0.70` → `ReviewStatus.NEEDS_REVIEW`
  - `high_similarity_threshold = 0.85` → `ReviewStatus.HIGH_SIMILARITY_REVIEW`
  - `min_code_tokens = 10` / `min_text_tokens = 8` → `ReviewStatus.INSUFFICIENT_CONTENT` (not flagged)
- Similarity scores are heuristic ranking indicators for human instructor review, **never** statistical proof of misconduct, and never trigger automatic penalties.

### Example Usage

```python
from services.grader.plagiarism_detector import (
    PlagiarismDetector,
    SubmissionRecord,
    to_grade_response_plagiarism,
)

detector = PlagiarismDetector()
report = detector.check_submissions(
    [
        SubmissionRecord(student_id="stu_1", assignment_id="hw1", content=code_a),
        SubmissionRecord(student_id="stu_2", assignment_id="hw1", content=code_b),
    ]
)
student_safe_payload = to_grade_response_plagiarism("stu_1", report, include_match_for_instructor=False)
```

### Privacy Considerations & Known Limitations

- **Privacy**: `PairwiseSimilarityResult` and `InstructorPlagiarismReport` are instructor-only. Student-facing helpers (`build_student_safe_status`, `to_grade_response_plagiarism(..., include_match_for_instructor=False)`) never expose peer `student_id`s, peer code, or matched snippets.
- **False-positive risks**: Short exercises, canonical textbook implementations (e.g., standard iterative factorial), or shared starter templates without `starter_code` configured can naturally exhibit high structural overlap. Always review `SimilarityEvidence` before drawing conclusions.
- **Limitations**: Semantic paraphrasing of theory answers using completely different vocabulary is not captured by lexical n-gram / TF-IDF cosine alone; dense embedding similarity can be layered in later once the RAG embedding service is wired.

### Running Tests

```bash
python -m unittest discover -s services/grader/tests -v
```

## Task 4.6 — Grader API (`POST /v1/grade` & `GET /v1/stats`)

The HTTP API for `POST /v1/grade`, `POST /v1/verify`, `POST /v1/answer-guard`, `GET /v1/stats`, and `GET /health` is implemented using Python's standard library `http.server.ThreadingHTTPServer` (with a 30s per-connection socket timeout and 1 MiB body cap) so it runs with zero external web-framework dependencies while conforming strictly to `contracts/openapi.yaml`.

### Modular Architecture

- `services/grader/models.py`: Request/response models (`GradeRequestModel`, `GradeResponseModel`, `CriterionScoreItem`, `PlagiarismSummary`) and HTTP-mapped error classes (`400`, `404`, `422`, `502`, `503`).
- `services/grader/submission_repository.py`: Thread-safe `SubmissionRepository` protocol and `InMemorySubmissionRepository` (ephemeral in-memory storage; replaceable by a DB backend), plus `ItemRegistry` and `RubricRegistry` (pre-loading `data/rubrics/*.json`).
- `services/grader/grading_service.py`: `GradingOrchestrator` coordinating rubric validation, routing (`code_scorer`, `theory_scorer`, `exact_match`), non-double-counting `hybrid` scoring, submission storage, and scoped plagiarism checks.
- `services/grader/app.py`: Dependency wiring (`build_dependencies`, `GraderDependencies`) and HTTP handler/server (`create_http_server`, `handle_grade_payload`).

### Scoping, Hybrid Scoring & Privacy

- **Plagiarism scoping**: Submissions are scoped by `item["id"]` / `item_id` and `SubmissionKind` (`code` or `text`). Submissions from different questions are never compared, and repeated requests from the same `student_id` update that student's entry in place.
- **Hybrid non-double-counting**: For `evaluation_method: "hybrid"` criteria, `code_scorer` evaluates `code_tests` up to `allocated_test_points`, and `TheoryScorer` is scoped strictly to `criterion.points - allocated_test_points`.
- **Privacy & OpenAPI compatibility**: Student-facing `GradeResponse.plagiarism` omits `match` when hiding peer identities (satisfying OpenAPI `type: string` without `null`), and never leaks hidden tests or peer `student_id`s.

### Running the Service & Tests

```bash
python services/grader/app.py
python -m unittest discover -s services/grader/tests -v
```

## Task 6.1 — Static Code Verification (`POST /v1/verify`)

Static safety and quality verification is implemented in `services/grader/code_verifier.py` and exposed at `POST /v1/verify` in `services/grader/app.py`.

### Architecture & Detection Strategy

- **AST banned-pattern scanner (`detect_banned_patterns`)**: Parses Python source with `ast.parse()` (never executing code) and resolves import aliases (`import os as operating_system`, `from os import system as run_cmd`, `import socket as sock`) to flag:
  - Dynamic code execution: `eval()`, `exec()`, `compile()`, `__import__()`, including `builtins.*` forms.
  - Shell execution: `os.system()`, `os.popen()`, `os.spawn*()`, `os.exec*()`, and `subprocess` execution calls (`run`, `Popen`, `call`, `check_call`, `check_output`, `getoutput`, `getstatusoutput`).
  - Network access: imports and calls across `socket`, `requests`, `urllib`, `urllib3`, `http.client`/`http.server`, `httpx`, `aiohttp`, `ftplib`, `smtplib`, `poplib`, `imaplib`, `telnetlib`, `paramiko`, and `websockets`, plus connection methods on tracked socket/client variables.
  - Harmless identifiers (`eval_score`, `network_loss`), comments, and string literals are not flagged.
- **Ruff (`run_ruff_check`)**: Writes submitted code to a temporary `.py` file, invokes `[ruff, "check", "--output-format", "json", "--no-cache", <file>]` with `shell=False` and a subprocess timeout, and maps findings to `RUFF_<CODE>` with `low`/`medium`/`high` severity.
- **Bandit (`run_bandit_check`)**: Invokes `[bandit, "-f", "json", "-q", <file>]` with `shell=False` and a subprocess timeout, mapping findings to `BANDIT_<TEST_ID>` with `low`/`medium`/`high` severity. Temporary file paths are never returned in API responses.
- **`kind: "answer"` vs. Task 6.2**: For `kind: "answer"`, Ruff, Bandit, and Python AST checks are **not** run on prose; Task 6.1 only checks that the answer is non-empty (`EMPTY_ANSWER` if blank). Semantic off-course refusal and rubric-key contradiction checks belong to **Task 6.2 (Answer Guard)**.

### Setup & Missing-Tool Behavior

Install Ruff and Bandit in the grader environment:

```bash
pip install ruff bandit
```

If `ruff` or `bandit` is missing, times out, or fails to produce valid JSON (with `VerifierConfig.require_tools=True`), `CodeVerifier.verify()` raises `VerifierError` and `POST /v1/verify` returns **HTTP `503`** (`provider_unavailable`) rather than falsely reporting `"ok": true`.

### Example Request & Response

Request:
```json
{
  "content": "import os\nos.system('id')\n",
  "kind": "code"
}
```

Response (`200 OK`):
```json
{
  "ok": false,
  "issues": [
    {
      "rule": "BANNED_PATTERN_OS_SYSTEM",
      "severity": "high",
      "line": 2
    }
  ]
}
```

### Limitations of Static Analysis

Static analysis is only a first-line filter and **cannot guarantee code safety** (for example, obfuscated dynamic attribute lookups via `getattr(__builtins__, ...)` or runtime memory/CPU exhaustion). All untrusted Python execution must still run inside `DockerPythonSandbox`.

## Task 6.2 — Answer Guard (`POST /v1/answer-guard` & `POST /v1/verify` for `kind: "answer"`)

Semantic scope and answer-consistency verification is implemented in `services/grader/answer_guard.py`.

### Capabilities & Decision Logic

- **Off-course detection (`check_scope`)**: Uses an injectable `LLMClient` at `temperature=0.0` grounded against the 20 NLProf course topics (`T01`–`T20` from `docs/knowledge-graph/INDEX.md`) to classify requests as `in_course`, `off_course` (`OFF_COURSE_REQUEST`, `allowed: false`), or `ambiguous` (`AMBIGUOUS_COURSE_SCOPE`, `allowed: false`).
- **Answer consistency (`check_consistency`)**: Compares a generated or student answer against `reference_answer` and/or a validated rubric (redacting hidden `code_tests`), distinguishing `consistent`, `partially_correct` (`INCOMPLETE_ANSWER`), `contradictory` (`RUBRIC_CONTRADICTION`), and `uncertain` (`CONSISTENCY_UNCERTAIN` / `MISSING_REFERENCE_KEY`). Valid paraphrases and `accepted_alternatives` are respected.
- **Fail-safe behavior & prompt-injection defense**: Untrusted questions and answers are wrapped in per-call random-nonce delimiters (`<student_question_untrusted nonce="...">`, `<candidate_answer_untrusted nonce="...">`). If the `LLMClient` is unconfigured, times out, fails, or returns malformed JSON after `max_json_retries`, the guard fails closed (`allowed: false`, `scope_status: "unavailable"`, `consistency_status: "uncertain"`).
- **Confidentiality**: `to_student_dict()` and `to_verify_dict()` omit `internal_reasoning` and scrub accidental echoes of reference answers, grading guidelines, exemplars, and hidden test names.

### API Integration

- **`POST /v1/answer-guard`**: Accepts `{question?, answer?, reference_answer?, rubric?, rubric_id?, item_id?, item?}` and returns `{allowed, is_consistent, scope_status, consistency_status, issues, feedback}`.
- **`POST /v1/verify` (`kind: "answer"`)**: Preserves Task 6.1 structural behavior when called with only `{content, kind}` and no `AnswerGuard` wired, and runs `AnswerGuard` automatically (returning OpenAPI `{ok, issues}`) when `answer_guard` is configured or reference/item context is supplied.

### Running Tests

```bash
python -m unittest discover -s services/grader/tests -v
```

## Phase 2A — Real LLM Integration (Ollama)

`services/grader/ollama_client.py` provides `OllamaLLMClient`, which implements the provider-independent `LLMClient` protocol using Python's standard library `urllib` against Ollama's `/api/chat` endpoint (`stream: false`, `format: "json"`).

### Environment Variables

By default (`NLPROF_LLM_PROVIDER` unset or `none`), `build_dependencies()` leaves `theory_scorer` and `answer_guard` unconfigured (`None`) so unit tests and code-only grading stay offline. Explicit `llm_client` injection always overrides environment configuration.

| Variable | Default | Description |
| --- | --- | --- |
| `NLPROF_LLM_PROVIDER` | `none` | Set to `ollama` to wire `OllamaLLMClient` in `build_dependencies()` |
| `NLPROF_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL (falls back to `OLLAMA_BASE_URL`, `OLLAMA_HOST`) |
| `NLPROF_LLM_MODEL` | `qwen2.5:3b` | Ollama model tag (falls back to `OLLAMA_MODEL`) |
| `NLPROF_LLM_TEMPERATURE` | `0.0` | Sampling temperature passed to Ollama `options.temperature` |
| `NLPROF_LLM_MAX_TOKENS` | `1024` | Max generated tokens passed to Ollama `options.num_predict` |
| `NLPROF_LLM_TIMEOUT_SECONDS` | `90.0` | HTTP request timeout in seconds (raise further for very large multi-criterion rubrics on CPU) |
| `NLPROF_LLM_MAX_JSON_RETRIES` | `1` | Retries on invalid/schema-mismatched JSON responses |
| `NLPROF_OLLAMA_MAX_CONCURRENCY` | `1` | Max simultaneous in-flight requests sent to Ollama (default `1` avoids CPU thread thrashing) |
| `NLPROF_OLLAMA_QUEUE_TIMEOUT_SECONDS` | *(uses timeout)* | Optional explicit queue wait timeout in seconds when waiting for an Ollama slot |

`TheoryScorer` attaches a per-rubric JSON Schema (`LLMConfig.response_schema`), which `OllamaLLMClient` passes to Ollama's `format` parameter for grammar-constrained structured JSON output alongside host-side validation.

### Starting the Grader with Ollama (from WSL)

Discover the Windows host IP dynamically in WSL rather than hardcoding it:

```bash
export NLPROF_LLM_PROVIDER=ollama
export NLPROF_OLLAMA_URL="http://$(ip route show | awk '/default/ {print $3}'):11434"
export NLPROF_LLM_MODEL=qwen2.5:3b
python3 services/grader/app.py
```

### Optional Live Ollama Integration Test

Normal unit tests mock HTTP calls and run without Ollama. To run the opt-in live test against a running Ollama instance:

```bash
NLPROF_RUN_OLLAMA_INTEGRATION=1 \
NLPROF_OLLAMA_URL="http://$(ip route show | awk '/default/ {print $3}'):11434" \
NLPROF_LLM_MODEL=qwen2.5:3b \
python3 -m unittest services/grader/tests/test_ollama_client.py -v
```

## Phase 2B — Assertion-Script Grading for Eligible `code_debug` Exercises

Automated assertion execution is enabled for eligible standard-library-only Python `code_debug` exercises using `evaluation_method = "assertion_script"` (`contracts/schemas/rubric.json`).

### What It Does

- Executes student-submitted Python code (`answer_code`) against instructor-provided assertion scripts (`item["tests"]`) inside `DockerPythonSandbox` via `score_assertion_script_report()` in `services/grader/code_scorer.py`.
- Models the entire assertion script as a single hidden aggregate test (`visibility="hidden"`, `total_tests=1`).
- Awards all allocated `criterion["points"]` only when every assertion passes (`GradingStatus.PASSED`); otherwise awards `0.0`.
- Preserves existing `unit_tests`, `hybrid`, `exact_match`, and `llm_semantic` behavior without changes.

### Eligibility (`is_stdlib_code_debug_item`)

In `services/grader/submission_repository.py`, `adapt_dataset_rubric()` assigns `evaluation_method = "assertion_script"` to `code_test` criteria only when `is_stdlib_code_debug_item(item)` returns `True`. It conservatively parses **both** `item["tests"]` and `item["code"]` (when present) with `ast.parse()` and requires:
- `item["type"] == "code_debug"` and non-empty `item["tests"]`.
- Valid Python syntax in both sources.
- Only static standard-library imports (`sys.stdlib_module_names`, excluding `importlib`), with no relative imports (`level > 0`) and no dynamic import/execution calls (`__import__`, `importlib.import_module`, `eval`, `exec`, `compile`).

Exercises requiring third-party packages (`numpy`, `torch`, `pandas`, etc.) are excluded and remain `llm_semantic` because the `nlprof-python-sandbox:latest` container (`python:3.12-slim`) includes only the Python standard library. Other question types (`theory`, `derivation`, `code_output`, `mcq`) also remain unchanged.

### Grading Flow

1. `GradingOrchestrator.grade()` in `services/grader/grading_service.py` routes `evaluation_method == "assertion_script"` criteria to `score_assertion_script_report(code_input, criterion, item["tests"], sandbox=self.sandbox)` using only `request.answer_code` (never combined with `answer_text`).
2. Conceptual (`concept` / `maths`) criteria in the same `code_debug` rubric keep `evaluation_method = "llm_semantic"` and are evaluated independently by `TheoryScorer`.
3. `item["tests"]` is kept on the item record and is never copied into the rubric or passed to `TheoryScorer` or `AnswerGuard`.

### Error Handling, Privacy, and Security Boundary

- **Invalid or missing instructor scripts**: Missing item metadata, blank/missing `item["tests"]`, or `InvalidAssertionScriptError` (failed host `ast.parse()` or container compilation) raises `UnprocessableEntityError` (`HTTP 422`) with a generic message—never exposing raw test scripts or tracebacks and never falling back to LLM grading.
- **Sandbox infrastructure failures**: `GradingStatus.SANDBOX_ERROR` raises `ProviderUnavailableError` (`HTTP 503`) before persisting submissions, never silently awarding `0`.
- **Student execution failures**: Empty submissions, syntax errors, runtime errors (including `sys.exit()` or student-introduced third-party `ModuleNotFoundError`), timeouts, resource limits, and abnormal termination (`os._exit(0)`) or missing/malformed/forged result markers fail closed with `0.0` code-test points.
- **Student vs. teacher separation**: Student responses and `GradeResponseModel` expose only generic status summaries and hidden aggregate counts (`Hidden tests: 0/1 passed.` or `1/1 passed.`). Full assertion error types, messages, and tracebacks remain strictly inside `TeacherCodeScoreResult` / `TeacherTestResult`.
- **Security boundary**: Separate Python namespaces (`types.ModuleType` / dicts), `stdout`/`stderr` redirection, and the per-run marker/token check prevent accidental collisions and casual stdout interference, but are **not** an in-process Python security boundary against adversarial code. `DockerPythonSandbox` is the actual isolation boundary protecting the host, filesystem, and network.

### Testing

Unit tests run offline without Docker (using local subprocess overrides and mocked `DockerPythonSandbox` results for timeouts, resource limits, and sandbox errors):

```bash
python -m unittest services/grader/tests/test_rubric_schema.py services/grader/tests/test_code_scorer.py services/grader/tests/test_dataset_loader.py services/grader/tests/test_grade_api.py -v
```

Full grader suite (offline unit tests run everywhere; `TestCodeScorerDockerIntegration` including `test_docker_assertion_script_pass_and_fail` executes against the real `nlprof-python-sandbox:latest` container when Docker and the image are available, and skips otherwise):

```bash
python -m unittest discover -s services/grader/tests -v
```


## Runtime Configuration, Performance & Troubleshooting

### Service Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `NLPROF_GRADER_HOST` | `0.0.0.0` | HTTP bind host |
| `NLPROF_GRADER_PORT` | `8003` | HTTP listen port |
| `NLPROF_ITEMS_JSONL_PATH` | `data/split_v1/train.jsonl,data/split_v1/dev.jsonl` | Runtime QA item JSONL file(s); frozen `split_v1/test.jsonl` is rejected |
| `NLPROF_RUBRICS_JSONL_PATH` | `data/split_v1/train_rubrics.jsonl,data/split_v1/dev_rubrics.jsonl` | Runtime rubric JSONL file(s); frozen `split_v1/test_rubrics.jsonl` is rejected |
| `NLPROF_SANDBOX_MAX_CONCURRENCY` | `4` | Max concurrent Docker sandbox containers |
| `NLPROF_SANDBOX_QUEUE_TIMEOUT_SECONDS` | `15.0` | Max seconds to wait for a sandbox concurrency permit |

### Performance Characteristics

- **Rubric validation**: The canonical JSON Schema validator is cached via `lru_cache`, and `RubricRegistry` tracks validated entries atomically (`get_with_validation_status`) so pre-validated dataset rubrics skip redundant schema validation on `/v1/grade`.
- **Syntax pre-check**: `code_scorer` runs host-side `ast.parse()` (never executing code) before launching Docker, short-circuiting syntax errors in <1 ms instead of paying container startup overhead.
- **Docker sandbox concurrency**: Bounded concurrency (`default=4`) achieves ~3.4x throughput speedup on 8-submission bursts compared to sequential execution while preserving all container security restrictions.
- **Plagiarism & repository scaling**: `/v1/grade` uses O(N) targeted peer comparison (`PlagiarismDetector.check_submission_against_peers`) backed by a thread-safe bounded LRU feature cache (`feature_cache_size=512`), and `InMemorySubmissionRepository` indexes submissions by `(scope_id, kind)` for O(scope_size) lookups. Full-class instructor reports (`check_submissions`) also reuse pre-extracted features.
- **CPU Ollama latency**: With compact prompts, conciseness constraints, and schema-constrained JSON output (`format`), `qwen2.5:3b` on CPU typically completes single- and multi-criterion grading in ~15–55s; `NLPROF_OLLAMA_MAX_CONCURRENCY=1` prevents concurrent requests from thrashing CPU inference.
- **Static verification (`/v1/verify`)**: Ruff executes in ~15–30 ms; Bandit's Python CLI startup accounts for most of `/v1/verify` latency (~300–600 ms).

### Troubleshooting

- **HTTP `503` on code grading**: Verify Docker daemon is running (`docker info`) and `nlprof-python-sandbox:latest` is built. If the message mentions sandbox capacity, tune `NLPROF_SANDBOX_MAX_CONCURRENCY` / `NLPROF_SANDBOX_QUEUE_TIMEOUT_SECONDS`.
- **HTTP `503` on theory grading**: Verify `NLPROF_LLM_PROVIDER=ollama`, Ollama is reachable at `NLPROF_OLLAMA_URL`, and `qwen2.5:3b` is pulled (`ollama list`). Increase `NLPROF_LLM_TIMEOUT_SECONDS` on slow CPU hosts.
- **HTTP `503` on `/v1/verify`**: Ensure `ruff` and `bandit` are installed in the active Python virtual environment (`pip install -r services/grader/requirements.txt`).
