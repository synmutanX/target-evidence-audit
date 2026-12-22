#!/usr/bin/env python3
"""Build the pinned Open Targets snapshot from the live GraphQL API.

The script reads the disease list and target-selection rule from the config,
resolves each disease id by API search, selects targets from association score
bands, fetches per-target details plus a small literature-evidence corpus, and
writes `data/snapshot/<disease>/*.json` with checksums in `SNAPSHOT.json`.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from evals.provenance import git_commit, sha256_file, sha256_json, utc_timestamp

REPO_ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://api.platform.opentargets.org/api/v4/graphql"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "opentargets"
REQUEST_TIMEOUT_SECONDS = 60
DEFAULT_PAUSE_SECONDS = 0.25
BAND_PAGE_SIZE = 100
LITERATURE_ROWS_LIMIT = 3
SENTENCES_PER_EVIDENCE_LIMIT = 5
LITERATURE_DATASOURCES = ["europepmc", "uniprot_literature"]

META_QUERY = """
query SnapshotMeta {
  meta {
    name
    product
    dataPrefix
    enableDataReleasePrefix
    apiVersion { x y z suffix }
    dataVersion { year month iteration }
  }
}
"""

DISEASE_SEARCH_QUERY = """
query ResolveDisease($queryString: String!) {
  search(queryString: $queryString, entityNames: "disease", page: {index: 0, size: 5}) {
    total
    hits { id name entity score }
  }
}
"""

ASSOCIATED_TARGETS_QUERY = """
query AssociatedTargetsPage(
  $efoId: String!
  $orderByScore: String!
  $pageIndex: Int!
  $pageSize: Int!
) {
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(
      enableIndirect: false
      orderByScore: $orderByScore
      page: {index: $pageIndex, size: $pageSize}
    ) {
      count
      rows {
        score
        target { id approvedSymbol approvedName }
        datatypeScores { id score }
        datasourceScores { id score }
      }
    }
  }
}
"""

TARGET_DETAIL_QUERY = """
query TargetDetail($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    biotype
    functionDescriptions
    obsoleteSymbols { label source }
    symbolSynonyms { label source }
    nameSynonyms { label source }
    obsoleteNames { label source }
    synonyms { label source }
    tractability { label modality value }
    safetyLiabilities {
      eventId
      event
      datasource
      literature
      url
      effects { direction dosing }
      studies { name type description }
      biosamples { cellLabel tissueLabel tissueId cellId cellFormat }
    }
    drugAndClinicalCandidates {
      count
      rows {
        id
        maxClinicalStage
        drug { id name maximumClinicalStage drugType }
      }
    }
  }
}
"""

LITERATURE_EVIDENCE_QUERY = """
query LiteratureEvidence($efoId: String!, $ensemblId: String!, $size: Int!) {
  disease(efoId: $efoId) {
    evidences(
      ensemblIds: [$ensemblId]
      enableIndirect: false
      datasourceIds: ["europepmc", "uniprot_literature"]
      size: $size
    ) {
      count
      rows {
        id
        datatypeId
        datasourceId
        score
        literature
        studyOverview
        statisticalMethodOverview
        projectDescription
        publicationYear
        textMiningSentences { text section }
      }
    }
  }
}
"""

DISEASE_CLINICAL_QUERY = """
query DiseaseClinicalCandidates($efoId: String!) {
  disease(efoId: $efoId) {
    id
    name
    drugAndClinicalCandidates {
      count
      rows {
        id
        maxClinicalStage
        drug { id name maximumClinicalStage drugType }
      }
    }
  }
}
"""

QUERIES_USED = {
    "meta": META_QUERY,
    "disease_search": DISEASE_SEARCH_QUERY,
    "associated_targets": ASSOCIATED_TARGETS_QUERY,
    "target_detail": TARGET_DETAIL_QUERY,
    "literature_evidence": LITERATURE_EVIDENCE_QUERY,
    "disease_clinical_candidates": DISEASE_CLINICAL_QUERY,
}

SCHEMA_FIELDS = {
    "association_overall": "Disease.associatedTargets.rows[].score",
    "association_by_evidence_type": (
        "Disease.associatedTargets.rows[].datatypeScores[].{id,score}"
    ),
    "association_by_datasource": (
        "Disease.associatedTargets.rows[].datasourceScores[].{id,score}"
    ),
    "tractability": "Target.tractability[].{label,modality,value}",
    "safety_liabilities": (
        "Target.safetyLiabilities[].{eventId,event,datasource,literature,url,"
        "effects,studies,biosamples}"
    ),
    "drugs_clinical_stage": (
        "Target.drugAndClinicalCandidates.rows[]."
        "{id,maxClinicalStage,drug{id,name,maximumClinicalStage,drugType}}"
    ),
    "disease_drugs_clinical_stage": (
        "Disease.drugAndClinicalCandidates.rows[]."
        "{id,maxClinicalStage,drug{id,name,maximumClinicalStage,drugType}}"
    ),
    "previous_symbols": "Target.obsoleteSymbols[].{label,source}",
    "identifier_synonyms": (
        "Target.symbolSynonyms[], Target.nameSynonyms[], Target.obsoleteNames[], "
        "Target.synonyms[]"
    ),
    "free_text_target_function": "Target.functionDescriptions[]",
    "free_text_safety": (
        "Target.safetyLiabilities[].{event,effects[].{direction,dosing},"
        "studies[].{name,type,description},biosamples[],datasource,literature,"
        "url,eventId}"
    ),
    "free_text_literature": (
        "Disease.evidences(...).rows[].textMiningSentences[].{text,section}; "
        "rows[].studyOverview; rows[].statisticalMethodOverview; "
        "rows[].projectDescription"
    ),
}

LICENCE = {
    "name": "CC0 1.0",
    "url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "platform_docs": "https://platform-docs.opentargets.org/licence",
    "note": "Platform data is CC0 1.0; underlying sources carry their own terms.",
    "citation": (
        "Buniello, A. et al. (2025). Open Targets Platform: facilitating therapeutic "
        "hypotheses building in drug discovery. Nucleic Acids Research. "
        "https://academic.oup.com/nar/article/53/D1/D1467/7917960"
    ),
}


class SnapshotError(RuntimeError):
    """Raised when the live API cannot produce a valid snapshot."""


class GraphQLClient:
    """Small polite GraphQL client with a deterministic on-disk response cache."""

    def __init__(
        self,
        *,
        endpoint: str = API_URL,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        pause_seconds: float = DEFAULT_PAUSE_SECONDS,
        timeout_seconds: int = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.endpoint = endpoint
        self.cache_dir = cache_dir
        self.pause_seconds = pause_seconds
        self.timeout_seconds = timeout_seconds
        self.network_calls = 0

    def _cache_path(self, query: str, variables: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = sha256_json(
            {"endpoint": self.endpoint, "query": query, "variables": variables}
        )
        return self.cache_dir / f"{key}.json"

    def query(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        variables = variables or {}
        cache_path = self._cache_path(query, variables)
        if cache_path is not None and cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "target-evidence-audit/0.1",
            },
        )

        if self.network_calls > 0 and self.pause_seconds > 0:
            time.sleep(self.pause_seconds)
        self.network_calls += 1

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    data = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = SnapshotError(f"GraphQL HTTP {exc.code}: {body}")
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise last_error from exc
                time.sleep(2**attempt)
            except urllib.error.URLError as exc:
                raise SnapshotError(f"GraphQL request failed: {exc}") from exc
        else:
            raise last_error or SnapshotError("GraphQL request failed")

        if "errors" in data:
            raise SnapshotError(f"GraphQL errors: {data['errors']}")
        if "data" not in data or not isinstance(data["data"], dict):
            raise SnapshotError("GraphQL response has no data object")

        result = data["data"]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(result, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
        return result


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SnapshotError(f"config is not a mapping: {path}")
    if not isinstance(config.get("diseases"), list) or not config["diseases"]:
        raise SnapshotError("config must declare at least one disease")
    selection = config.get("target_selection")
    if not isinstance(selection, dict) or not isinstance(selection.get("bands"), dict):
        raise SnapshotError("config must declare target_selection.bands")
    return config


def _score_in_band(score: float, band: dict[str, Any]) -> bool:
    if score < float(band["score_min"]):
        return False
    if band.get("score_max_inclusive", False):
        return score <= float(band["score_max"])
    return score < float(band["score_max"])


def band_for_score(score: float, bands: dict[str, dict[str, Any]]) -> str:
    for name, band in bands.items():
        if _score_in_band(score, band):
            return name
    raise SnapshotError(f"association score {score!r} fell outside configured bands")


def _fetch_association_page(
    client: GraphQLClient,
    disease_id: str,
    order_by: str,
    page_index: int,
    page_size: int = BAND_PAGE_SIZE,
) -> dict[str, Any]:
    data = client.query(
        ASSOCIATED_TARGETS_QUERY,
        {
            "efoId": disease_id,
            "orderByScore": order_by,
            "pageIndex": page_index,
            "pageSize": page_size,
        },
    )
    disease = data.get("disease")
    if not disease:
        raise SnapshotError(f"disease not found: {disease_id}")
    return disease["associatedTargets"]


def first_index_at_least(
    client: GraphQLClient,
    disease_id: str,
    threshold: float,
    total: int,
    page_size: int = BAND_PAGE_SIZE,
) -> int:
    """Return the first ascending index whose score is >= threshold."""
    if total <= 0:
        return 0
    total_pages = (total + page_size - 1) // page_size
    low, high = 0, total_pages
    while low < high:
        page_index = (low + high) // 2
        rows = _fetch_association_page(
            client, disease_id, "score asc", page_index, page_size
        )["rows"]
        if not rows:
            high = page_index
        elif float(rows[-1]["score"]) < threshold:
            low = page_index + 1
        elif float(rows[0]["score"]) >= threshold:
            high = page_index
        else:
            for offset, row in enumerate(rows):
                if float(row["score"]) >= threshold:
                    return page_index * page_size + offset
            low = page_index + 1
    return min(low * page_size, total)


def _fetch_ascending_slice(
    client: GraphQLClient,
    disease_id: str,
    start: int,
    end: int,
    page_size: int = BAND_PAGE_SIZE,
) -> list[dict[str, Any]]:
    if start >= end:
        return []
    first_page = start // page_size
    last_page = (end - 1) // page_size
    rows: list[dict[str, Any]] = []
    for page_index in range(first_page, last_page + 1):
        page = _fetch_association_page(
            client, disease_id, "score asc", page_index, page_size
        )
        rows.extend(page["rows"])
    offset = start - first_page * page_size
    return rows[offset : offset + (end - start)]


def select_targets(
    client: GraphQLClient,
    disease_id: str,
    selection_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select target associations from configured score bands, highest first."""
    bands = selection_config["bands"]
    base_page = _fetch_association_page(client, disease_id, "score asc", 0)
    total = int(base_page["count"])

    boundaries: dict[float, int] = {}
    for band in bands.values():
        thresholds = [float(band["score_min"])]
        if not band.get("score_max_inclusive", False):
            thresholds.append(float(band["score_max"]))
        for threshold in thresholds:
            if threshold == 0.0:
                boundaries[threshold] = 0
            elif threshold not in boundaries:
                boundaries[threshold] = first_index_at_least(
                    client, disease_id, threshold, total
                )

    selected_by_band: dict[str, list[dict[str, Any]]] = {}
    for name, band in bands.items():
        start = boundaries[float(band["score_min"])]
        if band.get("score_max_inclusive", False):
            end = total
        else:
            end = boundaries[float(band["score_max"])]
        count = int(band["count"])
        take_start = max(start, end - count)
        rows = _fetch_ascending_slice(client, disease_id, take_start, end)
        rows = list(reversed(rows))
        for row in rows:
            if band_for_score(float(row["score"]), bands) != name:
                raise SnapshotError(
                    f"selected target {row['target']['id']} with score {row['score']} "
                    f"does not belong to band {name}"
                )
            row["band"] = name
        selected_by_band[name] = rows[:count]

    ordered: list[dict[str, Any]] = []
    for name in bands:
        ordered.extend(selected_by_band[name])
    return ordered


def resolve_disease(client: GraphQLClient, query_string: str) -> dict[str, Any]:
    data = client.query(DISEASE_SEARCH_QUERY, {"queryString": query_string})
    search = data.get("search") or {}
    hits = search.get("hits") or []
    if not hits:
        raise SnapshotError(f"disease search returned no hits: {query_string!r}")
    wanted = query_string.strip().lower()
    for hit in hits:
        if str(hit.get("name", "")).strip().lower() == wanted:
            return hit
    return hits[0]


def _unique_sentences(
    sentences: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sentence in sentences or []:
        text = (sentence.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(sentence)
    return unique


def _safety_liability_text(liability: dict[str, Any]) -> str:
    parts: list[str] = []
    event = (liability.get("event") or "").strip()
    if event:
        parts.append(event)
    for effect in liability.get("effects") or []:
        pieces = [
            value.strip()
            for key in ("direction", "dosing")
            if isinstance((value := effect.get(key)), str) and value.strip()
        ]
        if pieces:
            parts.append("effect: " + ", ".join(pieces))
    for study in liability.get("studies") or []:
        description = (study.get("description") or "").strip()
        if description and description.lower() != event.lower():
            parts.append("study: " + description)
    tissues = sorted(
        {
            sample["tissueLabel"]
            for sample in liability.get("biosamples") or []
            if sample.get("tissueLabel")
        }
    )
    if tissues:
        parts.append("tissue: " + ", ".join(tissues))
    return "; ".join(parts)


def build_passages(
    target_detail: dict[str, Any],
    literature_rows: list[dict[str, Any]],
    *,
    target_id: str,
    disease_id: str,
) -> list[dict[str, Any]]:
    passages: list[dict[str, Any]] = []
    for index, text in enumerate(target_detail.get("functionDescriptions") or []):
        if isinstance(text, str) and text.strip():
            passages.append(
                {
                    "record_id": f"target_function:{target_id}:{index}",
                    "kind": "target_function",
                    "target_id": target_id,
                    "disease_id": disease_id,
                    "text": text.strip(),
                    "source": {"field": "Target.functionDescriptions", "index": index},
                }
            )

    for index, liability in enumerate(target_detail.get("safetyLiabilities") or []):
        text = _safety_liability_text(liability)
        if not text:
            continue
        passages.append(
            {
                "record_id": f"safety_liability:{target_id}:{index}",
                "kind": "safety_liability",
                "target_id": target_id,
                "disease_id": disease_id,
                "text": text,
                "source": {
                    "field": "Target.safetyLiabilities",
                    "index": index,
                    "eventId": liability.get("eventId"),
                    "event": liability.get("event"),
                    "datasource": liability.get("datasource"),
                    "literature": liability.get("literature"),
                    "url": liability.get("url"),
                },
            }
        )

    for record in literature_rows:
        evidence_id = str(record["id"])
        base_source = {
            "evidenceId": evidence_id,
            "datasourceId": record.get("datasourceId"),
            "datatypeId": record.get("datatypeId"),
            "score": record.get("score"),
            "literature": record.get("literature"),
            "publicationYear": record.get("publicationYear"),
        }
        for field_name, suffix in (
            ("studyOverview", "study_overview"),
            ("statisticalMethodOverview", "statistical_method_overview"),
            ("projectDescription", "project_description"),
        ):
            text = record.get(field_name)
            if isinstance(text, str) and text.strip():
                passages.append(
                    {
                        "record_id": (
                            f"literature_evidence:{target_id}:{evidence_id}:{suffix}"
                        ),
                        "kind": "literature_evidence",
                        "target_id": target_id,
                        "disease_id": disease_id,
                        "text": text.strip(),
                        "source": {
                            **base_source,
                            "field": f"Evidence.{field_name}",
                        },
                    }
                )

        for index, sentence in enumerate(
            _unique_sentences(record.get("textMiningSentences"))[
                :SENTENCES_PER_EVIDENCE_LIMIT
            ]
        ):
            text = (sentence.get("text") or "").strip()
            if not text:
                continue
            passages.append(
                {
                    "record_id": (
                        f"literature_evidence:{target_id}:{evidence_id}:sentence:{index}"
                    ),
                    "kind": "literature_evidence",
                    "target_id": target_id,
                    "disease_id": disease_id,
                    "text": text,
                    "source": {
                        **base_source,
                        "field": "Evidence.textMiningSentences",
                        "section": sentence.get("section"),
                    },
                }
            )
    return passages


def build_target_record(
    association_row: dict[str, Any],
    target_detail: dict[str, Any],
    literature: dict[str, Any],
) -> dict[str, Any]:
    record = dict(target_detail)
    record["association"] = {
        "score": association_row["score"],
        "band": association_row["band"],
        "datatypeScores": association_row["datatypeScores"],
        "datasourceScores": association_row["datasourceScores"],
    }
    literature_rows = []
    for row in literature.get("rows") or []:
        sentences = _unique_sentences(row.get("textMiningSentences"))
        clean_row = {
            key: value for key, value in row.items() if key != "textMiningSentences"
        }
        clean_row["sentenceCount"] = len(sentences)
        clean_row["storedSentenceCount"] = min(
            len(sentences), SENTENCES_PER_EVIDENCE_LIMIT
        )
        literature_rows.append(clean_row)
    record["literatureEvidence"] = {
        "availableCount": int(literature.get("count") or 0),
        "fetchedCount": len(literature_rows),
        "rows": literature_rows,
    }
    return record


def _evidence_type_target_counts(targets: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for target in targets:
        for component in target["association"]["datatypeScores"]:
            counts[str(component["id"])] += 1
    return dict(sorted(counts.items()))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _disease_header(disease_config: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": resolved["id"],
        "name": resolved["name"],
        "slug": disease_config["slug"],
        "config_name": disease_config["name"],
    }


def fetch_snapshot(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    client: GraphQLClient | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if client is None:
        client = GraphQLClient(
            cache_dir=cache_dir,
            pause_seconds=pause_seconds,
        )

    meta = client.query(META_QUERY)["meta"]
    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "query_date": utc_timestamp(),
        "platform": {
            "name": meta.get("name"),
            "product": meta.get("product"),
            "data_prefix": meta.get("dataPrefix"),
            "data_release": meta.get("dataVersion"),
            "api_version": meta.get("apiVersion"),
            "endpoint": API_URL,
        },
        "licence": LICENCE,
        "config_hash": sha256_file(config_path),
        "git_commit": git_commit(REPO_ROOT),
        "snapshot_policy": {
            "target_selection": config["target_selection"],
            "within_band": "highest_score_first",
            "literature_evidence_max_rows_per_target": LITERATURE_ROWS_LIMIT,
            "max_sentences_per_evidence": SENTENCES_PER_EVIDENCE_LIMIT,
            "literature_datasources": LITERATURE_DATASOURCES,
        },
        "schema_fields": SCHEMA_FIELDS,
        "queries": QUERIES_USED,
        "diseases": {},
        "checksums": {},
    }

    for disease_config in config["diseases"]:
        slug = str(disease_config["slug"])
        resolved = resolve_disease(client, str(disease_config["name"]))
        disease_id = str(resolved["id"])
        selection = select_targets(client, disease_id, config["target_selection"])

        clinical_data = client.query(DISEASE_CLINICAL_QUERY, {"efoId": disease_id})
        disease_node = clinical_data["disease"]
        clinical_candidates = {
            "count": int(disease_node["drugAndClinicalCandidates"]["count"]),
            "rows": disease_node["drugAndClinicalCandidates"]["rows"],
        }

        targets: list[dict[str, Any]] = []
        passages: list[dict[str, Any]] = []
        for association in selection:
            target_id = str(association["target"]["id"])
            detail_data = client.query(TARGET_DETAIL_QUERY, {"ensemblId": target_id})
            target_detail = detail_data.get("target")
            if not target_detail:
                raise SnapshotError(f"target detail missing: {target_id}")

            literature_data = client.query(
                LITERATURE_EVIDENCE_QUERY,
                {
                    "efoId": disease_id,
                    "ensemblId": target_id,
                    "size": LITERATURE_ROWS_LIMIT,
                },
            )
            disease_evidence = literature_data.get("disease")
            if not disease_evidence:
                raise SnapshotError(f"literature query disease missing: {disease_id}")
            literature = disease_evidence["evidences"]

            targets.append(build_target_record(association, target_detail, literature))
            passages.extend(
                build_passages(
                    target_detail,
                    literature.get("rows") or [],
                    target_id=target_id,
                    disease_id=disease_id,
                )
            )

        target_payload = {
            "disease": _disease_header(disease_config, resolved),
            "selection": config["target_selection"],
            "targets": targets,
        }
        passage_payload = {
            "disease": _disease_header(disease_config, resolved),
            "passages": passages,
        }
        clinical_payload = {
            "disease": _disease_header(disease_config, resolved),
            **clinical_candidates,
        }

        disease_dir = snapshot_dir / slug
        targets_path = disease_dir / "targets.json"
        passages_path = disease_dir / "passages.json"
        clinical_path = disease_dir / "clinical_candidates.json"
        _write_json(targets_path, target_payload)
        _write_json(passages_path, passage_payload)
        _write_json(clinical_path, clinical_payload)

        for path in (targets_path, passages_path, clinical_path):
            relative = path.relative_to(snapshot_dir).as_posix()
            snapshot["checksums"][relative] = sha256_file(path)

        band_counts = Counter(target["association"]["band"] for target in targets)
        passage_kind_counts = Counter(passage["kind"] for passage in passages)
        snapshot["diseases"][slug] = {
            "config_name": disease_config["name"],
            "slug": slug,
            "id": disease_id,
            "name": resolved["name"],
            "search_hit": resolved,
            "target_count": len(targets),
            "band_counts": dict(band_counts),
            "evidence_type_target_counts": _evidence_type_target_counts(targets),
            "passage_counts_by_kind": dict(sorted(passage_kind_counts.items())),
            "record_counts": {
                "targets": len(targets),
                "passages": len(passages),
                "tractability_records": sum(
                    len(target.get("tractability") or []) for target in targets
                ),
                "safety_liability_records": sum(
                    len(target.get("safetyLiabilities") or []) for target in targets
                ),
                "target_drug_rows": sum(
                    len((target.get("drugAndClinicalCandidates") or {}).get("rows") or [])
                    for target in targets
                ),
                "disease_drug_rows": len(clinical_candidates["rows"]),
                "literature_evidence_rows_fetched": sum(
                    len((target.get("literatureEvidence") or {}).get("rows") or [])
                    for target in targets
                ),
                "literature_evidence_available": sum(
                    int((target.get("literatureEvidence") or {}).get("availableCount") or 0)
                    for target in targets
                ),
            },
        }

    _write_json(snapshot_dir / "SNAPSHOT.json", snapshot)
    return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    args = parser.parse_args(argv)

    snapshot = fetch_snapshot(
        config_path=args.config,
        snapshot_dir=args.output,
        cache_dir=args.cache,
        pause_seconds=args.pause,
    )
    print(
        f"Wrote snapshot {snapshot['platform']['data_prefix']} "
        f"to {args.output}"
    )
    for slug, disease in snapshot["diseases"].items():
        print(
            f"  {slug}: {disease['target_count']} targets "
            f"({disease['band_counts']}), {disease['record_counts']['passages']} passages"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
