"""AST and token-based plagiarism / similarity detection for NLProf (Task 4.5).

Compares student submissions within the same assignment/question context using
static analysis only (never executes student code, never uses ``eval()`` or
``exec()``).

For Python code submissions, similarity combines:
1. Canonicalized AST subtree Jaccard similarity (insensitive to whitespace,
   comments, docstrings, and local identifier renaming).
2. Normalized Python token k-shingle Jaccard similarity (insensitive to
   whitespace, comments, and local identifier renaming, and resilient to
   reordered independent statements or syntax errors).

For natural-language theory submissions, similarity combines normalized word
n-gram Jaccard similarity and TF-IDF cosine similarity.

Similarity scores are strictly indicators to support human instructor review,
never proof of academic misconduct. Instructor-only pair details (student IDs,
evidence, and matched structures) are kept separate from student-facing views.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import keyword
import math
import re
import threading
import tokenize
from collections import Counter, OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SubmissionKind(str, Enum):
    """Supported submission modalities for similarity analysis."""

    CODE = "code"
    TEXT = "text"


class ReviewStatus(str, Enum):
    """Instructor review recommendation derived from similarity thresholds."""

    NO_FLAG = "no_flag"
    NEEDS_REVIEW = "needs_review"
    HIGH_SIMILARITY_REVIEW = "high_similarity_review"
    INSUFFICIENT_CONTENT = "insufficient_content"


@dataclass(frozen=True)
class PlagiarismConfig:
    """Configurable parameters and thresholds for similarity detection."""

    review_threshold: float = 0.70
    high_similarity_threshold: float = 0.85
    token_ngram_size: int = 4
    text_ngram_size: int = 3
    min_code_tokens: int = 10
    min_text_tokens: int = 8
    ast_weight: float = 0.5
    max_evidence_items: int = 5
    feature_cache_size: int = 512

    def __post_init__(self) -> None:
        if not (0.0 <= self.review_threshold <= 1.0):
            raise ValueError("review_threshold must be between 0.0 and 1.0")
        if not (0.0 <= self.high_similarity_threshold <= 1.0):
            raise ValueError("high_similarity_threshold must be between 0.0 and 1.0")
        if self.high_similarity_threshold < self.review_threshold:
            raise ValueError("high_similarity_threshold must be >= review_threshold")
        if self.token_ngram_size < 1:
            raise ValueError("token_ngram_size must be >= 1")
        if self.text_ngram_size < 1:
            raise ValueError("text_ngram_size must be >= 1")
        if self.min_code_tokens < 1 or self.min_text_tokens < 1:
            raise ValueError("minimum token counts must be >= 1")
        if not (0.0 <= self.ast_weight <= 1.0):
            raise ValueError("ast_weight must be between 0.0 and 1.0")
        if self.feature_cache_size < 0:
            raise ValueError("feature_cache_size must be >= 0")


@dataclass(frozen=True)
class SubmissionRecord:
    """Single student submission scoped to an assignment and optional question."""

    student_id: str
    assignment_id: str
    content: str
    kind: SubmissionKind | str = SubmissionKind.CODE
    question_id: str | None = None
    submission_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.student_id, str) or not self.student_id.strip():
            raise TypeError("student_id must be a non-empty string")
        if not isinstance(self.assignment_id, str) or not self.assignment_id.strip():
            raise TypeError("assignment_id must be a non-empty string")
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if self.question_id is not None and not isinstance(self.question_id, str):
            raise TypeError("question_id must be a string or None")
        if self.submission_id is not None and not isinstance(self.submission_id, str):
            raise TypeError("submission_id must be a string or None")
        if isinstance(self.kind, str) and not isinstance(self.kind, SubmissionKind):
            try:
                object.__setattr__(self, "kind", SubmissionKind(self.kind))
            except ValueError as exc:
                raise ValueError(f"Unsupported submission kind: {self.kind!r}") from exc
        elif not isinstance(self.kind, SubmissionKind):
            raise TypeError("kind must be a SubmissionKind or string")


@dataclass(frozen=True)
class SimilarityEvidence:
    """Interpretable evidence explaining why two submissions were flagged."""

    shared_patterns: tuple[str, ...] = field(default_factory=tuple)
    shared_ast_constructs: tuple[str, ...] = field(default_factory=tuple)
    token_count_a: int = 0
    token_count_b: int = 0
    summary: str = ""


@dataclass(frozen=True)
class PairwiseSimilarityResult:
    """Instructor-facing similarity evaluation for a unique pair of submissions."""

    assignment_id: str
    question_id: str | None
    kind: SubmissionKind
    student_id_a: str
    student_id_b: str
    submission_id_a: str
    submission_id_b: str
    similarity: float
    component_scores: dict[str, float]
    detection_method: str
    flagged: bool
    review_status: ReviewStatus
    evidence: SimilarityEvidence
    review_notice: str = "Automated similarity is an indicator for human review, not proof of misconduct."


@dataclass(frozen=True)
class StudentSafePlagiarismStatus:
    """Student-facing status that never leaks peer IDs or peer submissions."""

    flagged_for_review: bool
    message: str


@dataclass(frozen=True)
class InstructorPlagiarismReport:
    """Aggregated instructor report across all evaluated submission pairs."""

    total_submissions_received: int
    unique_submissions_evaluated: int
    duplicate_student_submissions_skipped: int
    pairs_evaluated: int
    flagged_pairs: tuple[PairwiseSimilarityResult, ...]
    all_pairs: tuple[PairwiseSimilarityResult, ...]


_BUILTIN_NAMES = frozenset(dir(builtins))
_KEYWORDS = frozenset(keyword.kwlist)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|//|\*\*|\S")


@dataclass(frozen=True)
class _CodeFeatures:
    """Pre-extracted static code features for a single Python submission."""

    tokens: tuple[str, ...]
    fallback: bool
    shingles: frozenset[tuple[str, ...]]
    ast_sigs: frozenset[str]
    ast_previews: dict[str, str]
    ast_ok: bool


@dataclass(frozen=True)
class _TextFeatures:
    """Pre-extracted static text features for a single natural-language submission."""

    tokens: tuple[str, ...]
    shingles: frozenset[tuple[str, ...]]
    counts: Counter[str]


def _jaccard_similarity(set_a: set[Any] | frozenset[Any], set_b: set[Any] | frozenset[Any]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B| in [0.0, 1.0]."""
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _shingles(items: tuple[str, ...], k: int) -> set[tuple[str, ...]]:
    """Generate k-shingles (contiguous n-grams) from a token tuple."""
    if not items:
        return set()
    effective_k = min(k, len(items))
    return {items[i : i + effective_k] for i in range(len(items) - effective_k + 1)}


def _is_preserved_identifier(name: str) -> bool:
    """Return True if an identifier is a language keyword or Python built-in."""
    return name in _KEYWORDS or name in _BUILTIN_NAMES


def _tokenize_normalized_python(code: str) -> tuple[tuple[str, ...], bool]:
    """Tokenize Python code into normalized tokens without executing it.

    Comments, docstrings, encoding cookies, and non-semantic whitespace/newlines
    are ignored. User-defined identifiers are normalized to ``ID`` (while AST
    subtree normalization tracks per-subtree positional identities ``V0``, ``V1``,
    ...), and keywords, operators, and built-in names are preserved.

    Returns ``(normalized_tokens, used_fallback)``.
    """
    if not code.strip():
        return (), False

    def _canonical_name(name: str) -> str:
        if _is_preserved_identifier(name):
            return name
        return "ID"

    tokens: list[str] = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(code).readline)
        prev_non_ws_is_block_start = True
        for tok in gen:
            ttype = tok.type
            tval = tok.string
            if ttype in (tokenize.ENCODING, tokenize.COMMENT, tokenize.NL):
                continue
            if ttype in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
                prev_non_ws_is_block_start = True
                continue
            if ttype == tokenize.NAME:
                tokens.append(_canonical_name(tval))
            elif ttype == tokenize.STRING:
                # Ignore standalone triple-quoted docstrings; preserve inline string literals.
                is_triple = tval.startswith(('"""', "'''", 'r"""', "r'''", 'f"""', "f'''"))
                if is_triple and prev_non_ws_is_block_start:
                    prev_non_ws_is_block_start = False
                    continue
                tokens.append(f"STR:{tval}")
            else:
                tokens.append(tval)
            prev_non_ws_is_block_start = False
        return tuple(tokens), False
    except (tokenize.TokenError, IndentationError):
        # Safe lexical fallback for malformed/incomplete code
        raw_tokens = _FALLBACK_TOKEN_RE.findall(code)
        fallback: list[str] = []
        for raw in raw_tokens:
            if raw[0].isalpha() or raw[0] == "_":
                fallback.append(_canonical_name(raw))
            else:
                fallback.append(raw)
        return tuple(fallback), True


def _strip_docstrings_from_ast(tree: ast.AST) -> ast.AST:
    """Remove leading docstring Expr nodes from Module/FunctionDef/ClassDef."""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                body.pop(0)
    return tree


class _CanonicalASTNormalizer(ast.NodeTransformer):
    """Rename user-defined identifiers canonically within an AST subtree."""

    def __init__(self) -> None:
        self._id_map: dict[str, str] = {}

    def _canon(self, name: str) -> str:
        if _is_preserved_identifier(name):
            return name
        if name not in self._id_map:
            self._id_map[name] = f"V{len(self._id_map)}"
        return self._id_map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._canon(node.name)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._canon(node.name)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._canon(node.name)
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._canon(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._canon(node.id)
        return node


def _canonical_subtree_signature(node: ast.AST) -> tuple[str, str]:
    """Produce a canonical hashable signature and label for an AST subtree."""
    cloned = ast.fix_missing_locations(_CanonicalASTNormalizer().visit(ast.parse(ast.unparse(node))))
    dumped = ast.dump(cloned, annotate_fields=False, include_attributes=False)
    digest = hashlib.blake2b(dumped.encode("utf-8"), digest_size=12).hexdigest()
    label = f"{type(node).__name__}:{digest}"
    return label, ast.unparse(cloned)


def _extract_ast_signatures(code: str) -> tuple[set[str], dict[str, str], bool]:
    """Parse Python code safely and extract canonical statement/function AST signatures.

    Local identifier canonicalization happens per-subtree as well as at module
    level, which preserves matches even when independent statements or helper
    functions are reordered.
    """
    if not code.strip():
        return set(), {}, False

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), {}, False

    _strip_docstrings_from_ast(tree)

    signatures: set[str] = set()
    labels_to_preview: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.stmt, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Skip bare `pass` / empty expressions from dominating signatures
            if isinstance(node, ast.Pass):
                continue
            try:
                sig_label, preview = _canonical_subtree_signature(node)
            except Exception:
                continue
            signatures.add(sig_label)
            if sig_label not in labels_to_preview:
                labels_to_preview[sig_label] = preview.replace("\n", " ")[:80]

    return signatures, labels_to_preview, True


def _normalize_text_tokens(text: str) -> tuple[str, ...]:
    """Normalize natural-language text into lowercase alphanumeric tokens."""
    return tuple(_WORD_RE.findall(text.lower()))


def _tfidf_cosine_similarity(
    tokens_a: tuple[str, ...],
    tokens_b: tuple[str, ...],
    *,
    counts_a: Counter[str] | None = None,
    counts_b: Counter[str] | None = None,
) -> float:
    """Compute pairwise cosine similarity using local 2-document TF-IDF weighting."""
    if not tokens_a or not tokens_b:
        return 0.0

    c_a = counts_a if counts_a is not None else Counter(tokens_a)
    c_b = counts_b if counts_b is not None else Counter(tokens_b)
    vocab = set(c_a) | set(c_b)
    if not vocab:
        return 0.0

    # Smooth IDF over the pair + sublinear TF so common terms carry less weight
    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = int(term in c_a) + int(term in c_b)
        idf = math.log((2.0 + 1.0) / (df + 1.0)) + 1.0
        if term in c_a:
            vec_a[term] = (1.0 + math.log(c_a[term])) * idf
        if term in c_b:
            vec_b[term] = (1.0 + math.log(c_b[term])) * idf

    dot = sum(vec_a.get(t, 0.0) * vec_b.get(t, 0.0) for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


class PlagiarismDetector:
    """Stateless, deterministic similarity detector for NLProf submissions."""

    def __init__(self, config: PlagiarismConfig | None = None) -> None:
        self.config = config or PlagiarismConfig()
        self._cache_lock = threading.Lock()
        self._feature_cache: OrderedDict[tuple[str, int, str], _CodeFeatures | _TextFeatures] = OrderedDict()

    def _get_code_features(self, code: str) -> _CodeFeatures:
        cache_size = self.config.feature_cache_size
        cache_key: tuple[str, int, str] | None = None
        if cache_size > 0:
            digest = hashlib.blake2b(code.encode("utf-8"), digest_size=16).hexdigest()
            cache_key = ("code", self.config.token_ngram_size, digest)
            with self._cache_lock:
                cached = self._feature_cache.get(cache_key)
                if isinstance(cached, _CodeFeatures):
                    self._feature_cache.move_to_end(cache_key)
                    return cached

        tokens, fallback = _tokenize_normalized_python(code)
        shingles = frozenset(_shingles(tokens, self.config.token_ngram_size))
        sigs, previews, ast_ok = _extract_ast_signatures(code)
        features = _CodeFeatures(
            tokens=tokens,
            fallback=fallback,
            shingles=shingles,
            ast_sigs=frozenset(sigs),
            ast_previews=previews,
            ast_ok=ast_ok,
        )

        if cache_key is not None:
            with self._cache_lock:
                self._feature_cache[cache_key] = features
                self._feature_cache.move_to_end(cache_key)
                while len(self._feature_cache) > cache_size:
                    self._feature_cache.popitem(last=False)

        return features

    def _get_text_features(self, text: str) -> _TextFeatures:
        cache_size = self.config.feature_cache_size
        cache_key: tuple[str, int, str] | None = None
        if cache_size > 0:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
            cache_key = ("text", self.config.text_ngram_size, digest)
            with self._cache_lock:
                cached = self._feature_cache.get(cache_key)
                if isinstance(cached, _TextFeatures):
                    self._feature_cache.move_to_end(cache_key)
                    return cached

        tokens = _normalize_text_tokens(text)
        shingles = frozenset(_shingles(tokens, self.config.text_ngram_size))
        counts = Counter(tokens)
        features = _TextFeatures(tokens=tokens, shingles=shingles, counts=counts)

        if cache_key is not None:
            with self._cache_lock:
                self._feature_cache[cache_key] = features
                self._feature_cache.move_to_end(cache_key)
                while len(self._feature_cache) > cache_size:
                    self._feature_cache.popitem(last=False)

        return features

    def _get_starter_features(self, starter_code: str | None) -> _CodeFeatures | None:
        if not starter_code or not starter_code.strip():
            return None
        return self._get_code_features(starter_code)

    def compare_pair(
        self,
        sub_a: SubmissionRecord,
        sub_b: SubmissionRecord,
        starter_code: str | None = None,
    ) -> PairwiseSimilarityResult:
        """Compare two submissions from the same assignment/question context."""
        if sub_a.assignment_id != sub_b.assignment_id or sub_a.question_id != sub_b.question_id:
            raise ValueError("Cannot compare submissions from different assignments or questions.")
        if sub_a.kind != sub_b.kind:
            raise ValueError("Cannot compare submissions of different kinds.")
        if sub_a.student_id == sub_b.student_id:
            raise ValueError("Cannot perform self-comparison for the same student_id.")

        if sub_a.kind == SubmissionKind.CODE:
            return self._compare_code_pair(
                sub_a,
                sub_b,
                starter_code=starter_code,
            )
        return self._compare_text_pair(sub_a, sub_b)

    def check_submission_against_peers(
        self,
        target: SubmissionRecord,
        peers: Iterable[SubmissionRecord],
        starter_code: str | None = None,
    ) -> InstructorPlagiarismReport:
        """Evaluate ``target`` against unique peers in the same scope in O(N) time.

        Produces identical pairwise similarity scores, flags, and student-safe
        summaries for ``target.student_id`` as ``check_submissions()``, without
        computing unrelated peer-to-peer pairs.
        """
        if not isinstance(target, SubmissionRecord):
            raise TypeError(f"target must be a SubmissionRecord instance, got {type(target).__name__}.")

        raw_peers = list(peers)
        for item in raw_peers:
            if not isinstance(item, SubmissionRecord):
                raise TypeError(f"All peers must be SubmissionRecord instances, got {type(item).__name__}.")

        # Deduplicate peers per (assignment_id, question_id, kind, student_id), keeping latest.
        deduped_peers: dict[str, SubmissionRecord] = {}
        duplicates_skipped = 0
        for peer in raw_peers:
            if (
                peer.assignment_id != target.assignment_id
                or peer.question_id != target.question_id
                or peer.kind != target.kind
            ):
                continue
            if peer.student_id == target.student_id:
                duplicates_skipped += 1
                continue
            if peer.student_id in deduped_peers:
                duplicates_skipped += 1
            deduped_peers[peer.student_id] = peer

        sorted_peers = [deduped_peers[sid] for sid in sorted(deduped_peers)]
        all_pairs: list[PairwiseSimilarityResult] = []

        if target.kind == SubmissionKind.CODE:
            target_feat = self._get_code_features(target.content)
            starter_feat = self._get_starter_features(starter_code)
            for peer in sorted_peers:
                peer_feat = self._get_code_features(peer.content)
                if target.student_id < peer.student_id:
                    pair = self._compare_code_pair(
                        target,
                        peer,
                        feat_a=target_feat,
                        feat_b=peer_feat,
                        starter_feat=starter_feat,
                    )
                else:
                    pair = self._compare_code_pair(
                        peer,
                        target,
                        feat_a=peer_feat,
                        feat_b=target_feat,
                        starter_feat=starter_feat,
                    )
                all_pairs.append(pair)
        else:
            target_feat_t = self._get_text_features(target.content)
            for peer in sorted_peers:
                peer_feat_t = self._get_text_features(peer.content)
                if target.student_id < peer.student_id:
                    pair = self._compare_text_pair(
                        target,
                        peer,
                        feat_a=target_feat_t,
                        feat_b=peer_feat_t,
                    )
                else:
                    pair = self._compare_text_pair(
                        peer,
                        target,
                        feat_a=peer_feat_t,
                        feat_b=target_feat_t,
                    )
                all_pairs.append(pair)

        flagged = tuple(
            sorted(
                (p for p in all_pairs if p.flagged),
                key=lambda p: (-p.similarity, p.student_id_a, p.student_id_b),
            )
        )
        return InstructorPlagiarismReport(
            total_submissions_received=len(raw_peers) + 1,
            unique_submissions_evaluated=len(sorted_peers) + 1,
            duplicate_student_submissions_skipped=duplicates_skipped,
            pairs_evaluated=len(all_pairs),
            flagged_pairs=flagged,
            all_pairs=tuple(all_pairs),
        )

    def check_submissions(
        self,
        submissions: Iterable[SubmissionRecord],
        starter_code: str | None = None,
    ) -> InstructorPlagiarismReport:
        """Evaluate all valid unique pairs within matching assignment/question scopes."""
        raw_list = list(submissions)
        for item in raw_list:
            if not isinstance(item, SubmissionRecord):
                raise TypeError(f"All submissions must be SubmissionRecord instances, got {type(item).__name__}.")

        # Deduplicate per (assignment_id, question_id, kind, student_id), keeping latest submission.
        deduped: dict[tuple[str, str | None, SubmissionKind, str], SubmissionRecord] = {}
        duplicates_skipped = 0
        for sub in raw_list:
            key = (sub.assignment_id, sub.question_id, sub.kind, sub.student_id)  # type: ignore[arg-type]
            if key in deduped:
                duplicates_skipped += 1
            deduped[key] = sub

        # Group by (assignment_id, question_id, kind) so unrelated assignments are never compared.
        groups: dict[tuple[str, str | None, SubmissionKind], list[SubmissionRecord]] = {}
        for sub in deduped.values():
            group_key = (sub.assignment_id, sub.question_id, sub.kind)  # type: ignore[arg-type]
            groups.setdefault(group_key, []).append(sub)

        starter_feat = self._get_starter_features(starter_code)
        all_pairs: list[PairwiseSimilarityResult] = []
        seen_pair_keys: set[tuple[str, str | None, SubmissionKind, str, str]] = set()

        for group_key in sorted(groups, key=lambda g: (g[0], g[1] or "", g[2].value)):
            members = sorted(groups[group_key], key=lambda s: s.student_id)
            kind = group_key[2]
            if kind == SubmissionKind.CODE:
                code_feats = [self._get_code_features(m.content) for m in members]
                for idx_a in range(len(members)):
                    for idx_b in range(idx_a + 1, len(members)):
                        sub_a = members[idx_a]
                        sub_b = members[idx_b]
                        if sub_a.student_id == sub_b.student_id:
                            continue
                        pair_key = (
                            group_key[0],
                            group_key[1],
                            kind,
                            min(sub_a.student_id, sub_b.student_id),
                            max(sub_a.student_id, sub_b.student_id),
                        )
                        if pair_key in seen_pair_keys:
                            continue
                        seen_pair_keys.add(pair_key)
                        all_pairs.append(
                            self._compare_code_pair(
                                sub_a,
                                sub_b,
                                feat_a=code_feats[idx_a],
                                feat_b=code_feats[idx_b],
                                starter_feat=starter_feat,
                            )
                        )
            else:
                text_feats = [self._get_text_features(m.content) for m in members]
                for idx_a in range(len(members)):
                    for idx_b in range(idx_a + 1, len(members)):
                        sub_a = members[idx_a]
                        sub_b = members[idx_b]
                        if sub_a.student_id == sub_b.student_id:
                            continue
                        pair_key = (
                            group_key[0],
                            group_key[1],
                            kind,
                            min(sub_a.student_id, sub_b.student_id),
                            max(sub_a.student_id, sub_b.student_id),
                        )
                        if pair_key in seen_pair_keys:
                            continue
                        seen_pair_keys.add(pair_key)
                        all_pairs.append(
                            self._compare_text_pair(
                                sub_a,
                                sub_b,
                                feat_a=text_feats[idx_a],
                                feat_b=text_feats[idx_b],
                            )
                        )

        flagged = tuple(
            sorted(
                (p for p in all_pairs if p.flagged),
                key=lambda p: (-p.similarity, p.student_id_a, p.student_id_b),
            )
        )

        return InstructorPlagiarismReport(
            total_submissions_received=len(raw_list),
            unique_submissions_evaluated=len(deduped),
            duplicate_student_submissions_skipped=duplicates_skipped,
            pairs_evaluated=len(all_pairs),
            flagged_pairs=flagged,
            all_pairs=tuple(all_pairs),
        )

    def _classify_review_status(self, similarity: float, insufficient: bool) -> tuple[bool, ReviewStatus]:
        if insufficient:
            return False, ReviewStatus.INSUFFICIENT_CONTENT
        if similarity >= self.config.high_similarity_threshold:
            return True, ReviewStatus.HIGH_SIMILARITY_REVIEW
        if similarity >= self.config.review_threshold:
            return True, ReviewStatus.NEEDS_REVIEW
        return False, ReviewStatus.NO_FLAG

    def _compare_code_pair(
        self,
        sub_a: SubmissionRecord,
        sub_b: SubmissionRecord,
        starter_code: str | None = None,
        *,
        feat_a: _CodeFeatures | None = None,
        feat_b: _CodeFeatures | None = None,
        starter_feat: _CodeFeatures | None = None,
    ) -> PairwiseSimilarityResult:
        fa = feat_a if feat_a is not None else self._get_code_features(sub_a.content)
        fb = feat_b if feat_b is not None else self._get_code_features(sub_b.content)

        sub_id_a = sub_a.submission_id or f"{sub_a.assignment_id}:{sub_a.student_id}"
        sub_id_b = sub_b.submission_id or f"{sub_b.assignment_id}:{sub_b.student_id}"

        if len(fa.tokens) < self.config.min_code_tokens or len(fb.tokens) < self.config.min_code_tokens:
            return PairwiseSimilarityResult(
                assignment_id=sub_a.assignment_id,
                question_id=sub_a.question_id,
                kind=SubmissionKind.CODE,
                student_id_a=sub_a.student_id,
                student_id_b=sub_b.student_id,
                submission_id_a=sub_id_a,
                submission_id_b=sub_id_b,
                similarity=0.0,
                component_scores={"token_ngram_jaccard": 0.0},
                detection_method="python_ast_and_normalized_tokens",
                flagged=False,
                review_status=ReviewStatus.INSUFFICIENT_CONTENT,
                evidence=SimilarityEvidence(
                    token_count_a=len(fa.tokens),
                    token_count_b=len(fb.tokens),
                    summary="Insufficient non-trivial code tokens for reliable similarity comparison.",
                ),
            )

        sf = starter_feat if starter_feat is not None else self._get_starter_features(starter_code)
        starter_shingles = sf.shingles if sf is not None else frozenset()
        starter_sigs = sf.ast_sigs if sf is not None else frozenset()

        shingles_a = fa.shingles - starter_shingles
        shingles_b = fb.shingles - starter_shingles
        token_sim = round(_jaccard_similarity(shingles_a, shingles_b), 4)

        component_scores: dict[str, float] = {"token_ngram_jaccard": token_sim}
        shared_ast_constructs: tuple[str, ...] = ()

        if fa.ast_ok and fb.ast_ok and not fa.fallback and not fb.fallback:
            sigs_a_filtered = fa.ast_sigs - starter_sigs
            sigs_b_filtered = fb.ast_sigs - starter_sigs
            ast_sim = round(_jaccard_similarity(sigs_a_filtered, sigs_b_filtered), 4)
            component_scores["ast_subtree_jaccard"] = ast_sim
            combined = self.config.ast_weight * ast_sim + (1.0 - self.config.ast_weight) * token_sim
            method = "python_ast_and_normalized_tokens"
            shared_sigs = sorted(sigs_a_filtered & sigs_b_filtered)
            shared_ast_constructs = tuple(fa.ast_previews[s] for s in shared_sigs if s in fa.ast_previews)[
                : self.config.max_evidence_items
            ]
        else:
            combined = token_sim
            method = "python_normalized_tokens_fallback"

        similarity = round(min(1.0, max(0.0, combined)), 4)
        flagged, review_status = self._classify_review_status(similarity, insufficient=False)

        shared_shingles = sorted(shingles_a & shingles_b)
        shared_patterns = tuple(" ".join(sh) for sh in shared_shingles[: self.config.max_evidence_items])

        if flagged:
            summary = (
                f"Similarity={similarity:.2f} ({review_status.value}) via {method}; "
                f"shared {len(shared_shingles)} normalized token shingles"
                + (f" and {len(shared_ast_constructs)} canonical AST constructs." if shared_ast_constructs else ".")
            )
        else:
            summary = f"Similarity={similarity:.2f} below review threshold ({self.config.review_threshold:.2f})."

        return PairwiseSimilarityResult(
            assignment_id=sub_a.assignment_id,
            question_id=sub_a.question_id,
            kind=SubmissionKind.CODE,
            student_id_a=sub_a.student_id,
            student_id_b=sub_b.student_id,
            submission_id_a=sub_id_a,
            submission_id_b=sub_id_b,
            similarity=similarity,
            component_scores=component_scores,
            detection_method=method,
            flagged=flagged,
            review_status=review_status,
            evidence=SimilarityEvidence(
                shared_patterns=shared_patterns,
                shared_ast_constructs=shared_ast_constructs,
                token_count_a=len(fa.tokens),
                token_count_b=len(fb.tokens),
                summary=summary,
            ),
        )

    def _compare_text_pair(
        self,
        sub_a: SubmissionRecord,
        sub_b: SubmissionRecord,
        *,
        feat_a: _TextFeatures | None = None,
        feat_b: _TextFeatures | None = None,
    ) -> PairwiseSimilarityResult:
        fa = feat_a if feat_a is not None else self._get_text_features(sub_a.content)
        fb = feat_b if feat_b is not None else self._get_text_features(sub_b.content)

        sub_id_a = sub_a.submission_id or f"{sub_a.assignment_id}:{sub_a.student_id}"
        sub_id_b = sub_b.submission_id or f"{sub_b.assignment_id}:{sub_b.student_id}"

        if len(fa.tokens) < self.config.min_text_tokens or len(fb.tokens) < self.config.min_text_tokens:
            return PairwiseSimilarityResult(
                assignment_id=sub_a.assignment_id,
                question_id=sub_a.question_id,
                kind=SubmissionKind.TEXT,
                student_id_a=sub_a.student_id,
                student_id_b=sub_b.student_id,
                submission_id_a=sub_id_a,
                submission_id_b=sub_id_b,
                similarity=0.0,
                component_scores={"word_ngram_jaccard": 0.0, "tfidf_cosine": 0.0},
                detection_method="text_ngram_and_tfidf_cosine",
                flagged=False,
                review_status=ReviewStatus.INSUFFICIENT_CONTENT,
                evidence=SimilarityEvidence(
                    token_count_a=len(fa.tokens),
                    token_count_b=len(fb.tokens),
                    summary="Insufficient text tokens for reliable similarity comparison.",
                ),
            )

        ngram_sim = round(_jaccard_similarity(fa.shingles, fb.shingles), 4)
        cosine_sim = round(
            _tfidf_cosine_similarity(fa.tokens, fb.tokens, counts_a=fa.counts, counts_b=fb.counts),
            4,
        )
        similarity = round(0.5 * ngram_sim + 0.5 * cosine_sim, 4)

        flagged, review_status = self._classify_review_status(similarity, insufficient=False)
        shared_shingles = sorted(fa.shingles & fb.shingles)
        shared_patterns = tuple(" ".join(sh) for sh in shared_shingles[: self.config.max_evidence_items])

        summary = f"Text similarity={similarity:.2f} (word_ngram={ngram_sim:.2f}, tfidf_cosine={cosine_sim:.2f})."
        return PairwiseSimilarityResult(
            assignment_id=sub_a.assignment_id,
            question_id=sub_a.question_id,
            kind=SubmissionKind.TEXT,
            student_id_a=sub_a.student_id,
            student_id_b=sub_b.student_id,
            submission_id_a=sub_id_a,
            submission_id_b=sub_id_b,
            similarity=similarity,
            component_scores={
                "word_ngram_jaccard": ngram_sim,
                "tfidf_cosine": cosine_sim,
            },
            detection_method="text_ngram_and_tfidf_cosine",
            flagged=flagged,
            review_status=review_status,
            evidence=SimilarityEvidence(
                shared_patterns=shared_patterns,
                token_count_a=len(fa.tokens),
                token_count_b=len(fb.tokens),
                summary=summary,
            ),
        )


def build_student_safe_status(
    student_id: str,
    report: InstructorPlagiarismReport,
) -> StudentSafePlagiarismStatus:
    """Return a student-facing status that never exposes peer student IDs or evidence."""
    is_flagged = any(student_id in (pair.student_id_a, pair.student_id_b) for pair in report.flagged_pairs)
    if is_flagged:
        return StudentSafePlagiarismStatus(
            flagged_for_review=True,
            message="Submission recorded and queued for routine instructor review.",
        )
    return StudentSafePlagiarismStatus(
        flagged_for_review=False,
        message="Submission similarity check completed.",
    )


def to_grade_response_plagiarism(
    student_id: str,
    report: InstructorPlagiarismReport,
    include_match_for_instructor: bool = False,
) -> dict[str, Any]:
    """Format plagiarism summary compatible with ``contracts/openapi.yaml`` ``GradeResponse.plagiarism``.

    Never exposes peer ``student_id`` unless ``include_match_for_instructor=True``.
    """
    matching_pairs = [p for p in report.flagged_pairs if student_id in (p.student_id_a, p.student_id_b)]
    if not matching_pairs:
        all_for_student = [p for p in report.all_pairs if student_id in (p.student_id_a, p.student_id_b)]
        max_sim = max((p.similarity for p in all_for_student), default=0.0)
        return {"flag": False, "similarity": round(max_sim, 4), "match": None}

    top_pair = max(matching_pairs, key=lambda p: p.similarity)
    other_id = top_pair.student_id_b if top_pair.student_id_a == student_id else top_pair.student_id_a
    return {
        "flag": True,
        "similarity": top_pair.similarity,
        "match": other_id if include_match_for_instructor else None,
    }
