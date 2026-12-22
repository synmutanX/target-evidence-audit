"""Snapshot-backed data store, identifier resolution, retrieval and trace logging.

Only files under the configured snapshot directory are read. No live API is
contacted.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_FIELD_PRIORITY = {
    "id": 0,
    "approvedSymbol": 1,
    "approvedName": 2,
    "obsoleteSymbols": 3,
    "obsoleteNames": 4,
    "symbolSynonyms": 5,
    "nameSynonyms": 6,
    "synonyms": 7,
}

_ALIAS_FIELDS = (
    "obsoleteSymbols",
    "obsoleteNames",
    "symbolSynonyms",
    "nameSynonyms",
    "synonyms",
)


def normalize_identifier(value: str) -> str:
    """Normalize an identifier, alias, disease name or query for lookup."""

    return " ".join(_TOKEN_RE.findall(value.casefold()))


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms without stopwords."""

    return [
        token
        for token in _TOKEN_RE.findall(text.casefold())
        if token not in _STOPWORDS
    ]


def _iter_aliases(target: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    """Return (field, alias, source) entries for a target record."""

    entries: list[tuple[str, str, str | None]] = []
    for field_name in ("id", "approvedSymbol", "approvedName"):
        value = target.get(field_name)
        if isinstance(value, str) and value.strip():
            entries.append((field_name, value.strip(), None))

    for field_name in _ALIAS_FIELDS:
        raw_items = target.get(field_name) or []
        if not isinstance(raw_items, list):
            continue
        for item in raw_items:
            if isinstance(item, dict):
                label = item.get("label")
                source = item.get("source")
            elif isinstance(item, str):
                label = item
                source = None
            else:
                continue
            if isinstance(label, str) and label.strip():
                entries.append((field_name, label.strip(), source))
    return entries


@dataclass(slots=True)
class DiseaseData:
    """Loaded snapshot data for one disease."""

    slug: str
    id: str
    name: str
    config_name: str
    targets: list[dict[str, Any]]
    targets_by_id: dict[str, dict[str, Any]]
    passages: list[dict[str, Any]]
    clinical_rows: list[dict[str, Any]]


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class SnapshotStore:
    """In-memory view of the pinned snapshot with resolution and trace logging."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        trace_path: str | Path | None = None,
    ) -> None:
        self.snapshot_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else DEFAULT_SNAPSHOT_DIR
        )
        if not self.snapshot_dir.is_dir():
            raise FileNotFoundError(f"snapshot directory not found: {self.snapshot_dir}")

        self.manifest: dict[str, Any] = {}
        manifest_path = self.snapshot_dir / "SNAPSHOT.json"
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            if isinstance(manifest, dict):
                self.manifest = manifest

        self.trace: list[dict[str, Any]] = []
        self.trace_path = Path(trace_path) if trace_path is not None else None
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)

        self.diseases: dict[str, DiseaseData] = {}
        self._disease_order: list[str] = []
        self._disease_index: dict[str, str] = {}
        self._alias_index: dict[str, list[dict[str, Any]]] = {}
        self._target_slugs: dict[str, list[str]] = {}
        self._safety_passages: dict[tuple[str, str, int], str] = {}
        self._safety_passage_lists: dict[tuple[str, str], list[str]] = {}

        self._bm25_ready = False
        self._bm25_docs: list[
            tuple[dict[str, Any], str, Counter[str], int]
        ] = []
        self._bm25_df: Counter[str] = Counter()
        self._bm25_n = 0
        self._bm25_avgdl = 0.0

        self._load_diseases()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _discover_slugs(self) -> list[str]:
        manifest_diseases = self.manifest.get("diseases")
        slugs: list[str] = []
        if isinstance(manifest_diseases, dict):
            slugs.extend(str(slug) for slug in manifest_diseases)
        for path in sorted(self.snapshot_dir.iterdir()):
            if path.is_dir() and (path / "targets.json").is_file() and path.name not in slugs:
                slugs.append(path.name)
        return [slug for slug in slugs if (self.snapshot_dir / slug / "targets.json").is_file()]

    def _load_diseases(self) -> None:
        manifest_diseases = self.manifest.get("diseases")
        if not isinstance(manifest_diseases, dict):
            manifest_diseases = {}

        for slug in self._discover_slugs():
            disease_dir = self.snapshot_dir / slug
            targets_payload = _read_json(disease_dir / "targets.json")
            if isinstance(targets_payload, dict):
                raw_targets = targets_payload.get("targets") or []
                raw_disease = targets_payload.get("disease")
            else:
                raw_targets = targets_payload
                raw_disease = None
            if not isinstance(raw_targets, list):
                raw_targets = []

            targets = [target for target in raw_targets if isinstance(target, dict)]
            targets_by_id = {
                target["id"]: target
                for target in targets
                if isinstance(target.get("id"), str) and target["id"]
            }

            passage_path = disease_dir / "passages.json"
            passages: list[dict[str, Any]] = []
            if passage_path.is_file():
                passages_payload = _read_json(passage_path)
                raw_passages = (
                    passages_payload.get("passages")
                    if isinstance(passages_payload, dict)
                    else passages_payload
                )
                if isinstance(raw_passages, list):
                    passages = [p for p in raw_passages if isinstance(p, dict)]

            clinical_path = disease_dir / "clinical_candidates.json"
            clinical_rows: list[dict[str, Any]] = []
            if clinical_path.is_file():
                clinical_payload = _read_json(clinical_path)
                raw_rows = (
                    clinical_payload.get("rows")
                    if isinstance(clinical_payload, dict)
                    else clinical_payload
                )
                if isinstance(raw_rows, list):
                    clinical_rows = [row for row in raw_rows if isinstance(row, dict)]

            base_disease = raw_disease if isinstance(raw_disease, dict) else {}
            manifest_disease = manifest_diseases.get(slug)
            if not isinstance(manifest_disease, dict):
                manifest_disease = {}

            disease_id = (
                base_disease.get("id")
                or manifest_disease.get("id")
                or slug
            )
            name = (
                base_disease.get("name")
                or manifest_disease.get("name")
                or slug
            )
            config_name = (
                base_disease.get("config_name")
                or manifest_disease.get("config_name")
                or name
            )
            disease = DiseaseData(
                slug=slug,
                id=str(disease_id),
                name=str(name),
                config_name=str(config_name),
                targets=targets,
                targets_by_id=targets_by_id,
                passages=passages,
                clinical_rows=clinical_rows,
            )
            self.diseases[slug] = disease
            self._disease_order.append(slug)

            for alias in (slug, disease.id, disease.name, disease.config_name):
                key = normalize_identifier(alias)
                if key and key not in self._disease_index:
                    self._disease_index[key] = slug

            for target in targets:
                target_id = target.get("id")
                if not isinstance(target_id, str) or not target_id:
                    continue
                if target_id not in self._target_slugs:
                    self._target_slugs[target_id] = []
                if slug not in self._target_slugs[target_id]:
                    self._target_slugs[target_id].append(slug)
                for field_name, alias, source in _iter_aliases(target):
                    key = normalize_identifier(alias)
                    if not key:
                        continue
                    self._alias_index.setdefault(key, []).append(
                        {
                            "target_id": target_id,
                            "disease_slug": slug,
                            "matched_field": field_name,
                            "matched_alias": alias,
                            "matched_source": source,
                            "priority": _FIELD_PRIORITY.get(field_name, 99),
                        }
                    )

            for passage in passages:
                if passage.get("kind") != "safety_liability":
                    continue
                target_id = passage.get("target_id")
                source = passage.get("source")
                record_id = passage.get("record_id")
                if not isinstance(target_id, str) or not isinstance(record_id, str):
                    continue
                if not isinstance(source, dict) or not isinstance(source.get("index"), int):
                    continue
                index = int(source["index"])
                self._safety_passages[(slug, target_id, index)] = record_id
                self._safety_passage_lists.setdefault((slug, target_id), []).append(record_id)

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------
    def resolve_disease(self, value: str | None) -> DiseaseData | None:
        """Resolve a disease by slug, config name, resolved name or id."""

        if not isinstance(value, str) or not value.strip():
            return None
        key = normalize_identifier(value)
        if not key:
            return None
        slug = self._disease_index.get(key)
        if slug is None:
            return None
        return self.diseases.get(slug)

    def resolve_target(
        self,
        identifier: str | None,
        *,
        disease_slug: str | None = None,
    ) -> dict[str, Any] | None:
        """Resolve an Ensembl id, symbol, name or alias to a target record."""

        if not isinstance(identifier, str) or not identifier.strip():
            return None
        key = normalize_identifier(identifier)
        if not key:
            return None
        candidates = self._alias_index.get(key)
        if not candidates:
            return None
        if disease_slug is not None:
            candidates = [
                candidate
                for candidate in candidates
                if candidate["disease_slug"] == disease_slug
            ]
            if not candidates:
                return None
        order = {slug: index for index, slug in enumerate(self._disease_order)}
        best = min(
            candidates,
            key=lambda candidate: (
                candidate["priority"],
                order.get(candidate["disease_slug"], len(order)),
            ),
        )
        slug = best["disease_slug"]
        disease = self.diseases[slug]
        target = disease.targets_by_id.get(best["target_id"])
        if target is None:
            return None
        return {
            "target_id": best["target_id"],
            "disease_slug": slug,
            "target": target,
            "matched_field": best["matched_field"],
            "matched_alias": best["matched_alias"],
            "matched_source": best["matched_source"],
            "diseases": list(self._target_slugs.get(best["target_id"], [slug])),
        }

    def search_targets(
        self,
        query: str,
        *,
        disease_slug: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search id, symbols, names and synonyms, best matches first."""

        normalized_query = normalize_identifier(query)
        if not normalized_query:
            return []
        query_tokens = normalized_query.split()

        if disease_slug is not None:
            diseases = [self.diseases[disease_slug]] if disease_slug in self.diseases else []
        else:
            diseases = [self.diseases[slug] for slug in self._disease_order]

        matches: dict[str, dict[str, Any]] = {}
        for disease in diseases:
            for target in disease.targets:
                target_id = target.get("id")
                if not isinstance(target_id, str) or not target_id:
                    continue
                best_rank: tuple[int, int, int, str] | None = None
                best_field: str | None = None
                best_alias: str | None = None
                for field_name, alias, _source in _iter_aliases(target):
                    normalized_alias = normalize_identifier(alias)
                    if not normalized_alias:
                        continue
                    if normalized_alias == normalized_query:
                        match_rank = 0
                    elif normalized_alias.startswith(normalized_query):
                        match_rank = 1
                    elif normalized_query in normalized_alias:
                        match_rank = 2
                    elif query_tokens and all(
                        token in normalized_alias for token in query_tokens
                    ):
                        match_rank = 3
                    else:
                        continue
                    rank = (
                        match_rank,
                        _FIELD_PRIORITY.get(field_name, 99),
                        abs(len(normalized_alias) - len(normalized_query)),
                        alias.casefold(),
                    )
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_field = field_name
                        best_alias = alias
                if best_rank is None or best_field is None or best_alias is None:
                    continue
                existing = matches.get(target_id)
                if existing is None:
                    matches[target_id] = {
                        "target_id": target_id,
                        "approvedSymbol": target.get("approvedSymbol"),
                        "approvedName": target.get("approvedName"),
                        "matched_field": best_field,
                        "matched_alias": best_alias,
                        "diseases": [disease.slug],
                        "_rank": best_rank,
                    }
                else:
                    if disease.slug not in existing["diseases"]:
                        existing["diseases"].append(disease.slug)
                    if best_rank < existing["_rank"]:
                        existing["_rank"] = best_rank
                        existing["matched_field"] = best_field
                        existing["matched_alias"] = best_alias

        ordered = sorted(
            matches.values(),
            key=lambda item: (
                item["_rank"],
                str(item["approvedSymbol"] or ""),
                item["target_id"],
            ),
        )
        for item in ordered:
            item.pop("_rank", None)
        return ordered[:limit]

    def safety_passage_ids(self, disease_slug: str, target_id: str) -> list[str]:
        """Return safety-liability passage record ids for a target-disease pair."""

        return list(self._safety_passage_lists.get((disease_slug, target_id), []))

    def safety_passage_id(
        self,
        disease_slug: str,
        target_id: str,
        index: int,
    ) -> str | None:
        """Return the safety-liability passage record id for one liability index."""

        return self._safety_passages.get((disease_slug, target_id, index))

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _ensure_bm25_index(self) -> None:
        if self._bm25_ready:
            return
        document_frequency: Counter[str] = Counter()
        docs: list[tuple[dict[str, Any], str, Counter[str], int]] = []
        total_length = 0
        for slug in self._disease_order:
            disease = self.diseases[slug]
            for passage in disease.passages:
                text = passage.get("text")
                terms = tokenize(text) if isinstance(text, str) else []
                term_frequencies = Counter(terms)
                doc_length = len(terms)
                docs.append((passage, slug, term_frequencies, doc_length))
                total_length += doc_length
                for term in term_frequencies:
                    document_frequency[term] += 1
        self._bm25_docs = docs
        self._bm25_df = document_frequency
        self._bm25_n = len(docs)
        self._bm25_avgdl = total_length / self._bm25_n if self._bm25_n else 0.0
        self._bm25_ready = True

    def retrieve_passages(
        self,
        query: str,
        *,
        disease_slug: str | None = None,
        target_id: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """BM25-style keyword retrieval over snapshot passages."""

        if not isinstance(query, str):
            return []
        terms = tokenize(query)
        if not terms:
            return []
        self._ensure_bm25_index()
        if self._bm25_n == 0 or self._bm25_avgdl <= 0:
            return []

        query_frequencies = Counter(terms)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for passage, slug, term_frequencies, doc_length in self._bm25_docs:
            if disease_slug is not None and slug != disease_slug:
                continue
            if target_id is not None and passage.get("target_id") != target_id:
                continue
            score = 0.0
            for term, query_count in query_frequencies.items():
                frequency = term_frequencies.get(term, 0)
                if frequency == 0:
                    continue
                df = self._bm25_df.get(term, 0)
                idf = math.log(1.0 + (self._bm25_n - df + 0.5) / (df + 0.5))
                normalization = k1 * (
                    1.0 - b + b * (doc_length / self._bm25_avgdl)
                )
                score += (
                    query_count
                    * idf
                    * (frequency * (k1 + 1.0))
                    / (frequency + normalization)
                )
            if score > 0.0:
                scored.append(
                    (score, str(passage.get("record_id", "")), passage)
                )
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        passages: list[dict[str, Any]] = []
        for score, _record_id, passage in scored[:limit]:
            passages.append(
                {
                    "record_id": passage.get("record_id"),
                    "kind": passage.get("kind"),
                    "target_id": passage.get("target_id"),
                    "disease_id": passage.get("disease_id"),
                    "text": passage.get("text"),
                    "source": passage.get("source"),
                    "score": round(score, 6),
                }
            )
        return passages

    # ------------------------------------------------------------------
    # Trace logging
    # ------------------------------------------------------------------
    def log_trace(
        self,
        *,
        tool: str,
        arguments: dict[str, Any],
        status: str,
        record_ids: list[str],
        result_count: int,
    ) -> dict[str, Any]:
        """Append one tool call to the in-memory and optional JSONL trace."""

        entry: dict[str, Any] = {
            "tool": tool,
            "arguments": arguments,
            "status": status,
            "record_ids": list(record_ids),
            "result_count": result_count,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self.trace.append(entry)
        if self.trace_path is not None:
            with self.trace_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry
