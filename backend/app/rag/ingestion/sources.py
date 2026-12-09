"""Authoritative Knowledge Source Registry & Collection Mapping (B1–B3)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from .schemas import KnowledgeSourceRecord

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
DEFAULT_RAW_DIR = DEFAULT_KNOWLEDGE_DIR / "raw"
DEFAULT_PROCESSED_DIR = DEFAULT_KNOWLEDGE_DIR / "processed"
DEFAULT_METADATA_DIR = DEFAULT_KNOWLEDGE_DIR / "metadata"
DEFAULT_DOCS_ML_DIR = PROJECT_ROOT / "docs" / "ml"

# Canonical registry of authoritative Indian road safety, traffic intelligence, and ROADGUARD technical sources
AUTHORITATIVE_SOURCES: Tuple[KnowledgeSourceRecord, ...] = (
    KnowledgeSourceRecord(
        source_id="mv_act_1988",
        title="The Motor Vehicles Act, 1988 (Act No. 59 of 1988)",
        publisher="Ministry of Law and Justice / India Code Digital Repository (Government of India)",
        source_url="https://www.indiacode.nic.in/bitstream/123456789/9460/1/a1988-59.pdf",
        publication_date="1988-10-14",
        document_identifier="Act No. 59 of 1988 (IndiaCode handle 123456789/9460)",
        category="laws_and_regulations",
        licensing_and_access="Public statutory legislation (Government of India open digital repository).",
        authority_level="Primary Statutory Law (Parliament of India)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf",
        notes="111-page statutory base act governing licensing, registration, traffic signs, speed limits, and offences.",
    ),
    KnowledgeSourceRecord(
        source_id="mv_amendment_act_2019",
        title="The Motor Vehicles (Amendment) Act, 2019 (Act No. 32 of 2019)",
        publisher="Ministry of Law and Justice / PRS Legislative Research Parliamentary Archive",
        source_url="https://prsindia.org/files/bills_acts/bills_parliament/2019/Motor%20Vehicles%20(Amendment)%20Act,%202019.pdf",
        publication_date="2019-08-09",
        document_identifier="Act No. 32 of 2019",
        category="laws_and_regulations",
        licensing_and_access="Public statutory legislation (Parliamentary enactment open archive).",
        authority_level="Primary Statutory Amendment (Parliament of India)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/laws_and_regulations/motor_vehicles_amendment_act_2019.pdf",
        notes="45-page enacted amendment revising traffic violation penalties, Good Samaritan protection, and electronic monitoring.",
    ),
    KnowledgeSourceRecord(
        source_id="cmvr_1989_portal",
        title="Central Motor Vehicles Rules, 1989 (CMVR) & Amendments",
        publisher="Ministry of Road Transport and Highways (MoRTH) / Parivahan Sewa",
        source_url="https://parivahan.gov.in/",
        publication_date="1989-06-02",
        document_identifier="G.S.R. 590(E) / CMVR 1989",
        category="laws_and_regulations",
        licensing_and_access="Public government portal; rules & amendment GSRs split across interactive portal downloads (not a single consolidated direct PDF).",
        authority_level="Primary Subordinate Legislation (Central Government of India)",
        reliability_score="HIGH",
        acquisition_status="PORTAL_INTERACTIVE",
        local_relpath=None,
        notes="Catalogued honestly for provenance; individual GSR PDFs require interactive portal selection.",
    ),
    KnowledgeSourceRecord(
        source_id="morth_driving_regulations_2017",
        title="Motor Vehicles (Driving) Regulations, 2017",
        publisher="Ministry of Road Transport and Highways (MoRTH), Government of India",
        source_url="https://morth.nic.in/",
        publication_date="2017-06-23",
        document_identifier="G.S.R. 634(E)",
        category="laws_and_regulations",
        licensing_and_access="Public Gazette notification; automated fetch from morth.nic.in currently blocked/gated behind HTML challenge pages.",
        authority_level="Primary Driving Code Regulations (Government of India)",
        reliability_score="HIGH",
        acquisition_status="BLOCKED_BOT_GATE",
        local_relpath=None,
        notes="Supersedes Rules of the Road Regulations, 1989; left uncollected rather than bypassing anti-bot gates.",
    ),
    KnowledgeSourceRecord(
        source_id="nhai_road_safety_audit_manual",
        title="Manual on Road Safety Audit for National Highways",
        publisher="National Highways Authority of India (NHAI) / Indian Roads Congress (IRC)",
        source_url="https://nhai.gov.in/nhai/sites/default/files/2019-02/Road_Safety_Audit_Manual.pdf",
        publication_date="2019-02",
        document_identifier="NHAI-RSA-Manual-2019",
        category="government_reports",
        licensing_and_access="Public official government highway authority publication.",
        authority_level="Government Agency Engineering & Audit Manual (NHAI)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf",
        notes="108-page official manual covering road safety audit stages, blackspot identification, and engineering countermeasures.",
    ),
    KnowledgeSourceRecord(
        source_id="morth_road_accidents_india_2022",
        title="Road Accidents in India — 2022 Annual Report",
        publisher="Transport Research Wing, Ministry of Road Transport and Highways (MoRTH)",
        source_url="https://morth.nic.in/sites/default/files/RA_2022_30_Oct.pdf",
        publication_date="2023-10-30",
        document_identifier="MoRTH-RA-2022",
        category="government_reports",
        licensing_and_access="Public government report; automated download returned HTTP 200 text/html anti-bot interstitial.",
        authority_level="Official National Statistical Report (MoRTH)",
        reliability_score="HIGH",
        acquisition_status="BLOCKED_BOT_GATE",
        local_relpath=None,
        notes="Full PDF gated on automated requests; official MoRTH 2024 city/state tabular crash summaries are already integrated under datasets/raw/road-accidents-2024-*.csv.",
    ),
    KnowledgeSourceRecord(
        source_id="irc_standards_catalogue",
        title="Indian Roads Congress (IRC) Geometric & Traffic Control Standards (e.g., IRC:67, IRC:SP:88)",
        publisher="Indian Roads Congress (IRC)",
        source_url="https://www.irc.nic.in/",
        publication_date=None,
        document_identifier="IRC:67 / IRC:SP:88 / IRC:99",
        category="road_safety_guidelines",
        licensing_and_access="Copyrighted / paid commercial publications via IRC bookstore; excluded from unauthorized automated download.",
        authority_level="National Road Engineering Standards Body (India)",
        reliability_score="HIGH",
        acquisition_status="PAYWALLED_EXCLUDED",
        local_relpath=None,
        notes="Respects IRC licensing; only open NHAI-published audit guidelines are ingested locally.",
    ),
    KnowledgeSourceRecord(
        source_id="who_global_status_road_safety_2023",
        title="Global Status Report on Road Safety 2023",
        publisher="World Health Organization (WHO)",
        source_url="https://iris.who.int/server/api/core/bitstreams/46275f9f-ef66-4892-8ddd-a496ef8c1b74/content",
        publication_date="2023-12-13",
        document_identifier="ISBN 978-92-4-008651-7",
        category="road_safety_guidelines",
        licensing_and_access="Open Access under WHO Institutional Repository for Information Sharing (IRIS, CC BY-NC-SA 3.0 IGO).",
        authority_level="Intergovernmental Global Health & Road Safety Authority (WHO)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf",
        notes="96-page global report benchmarking speed limits, enforcement laws, and fatality burden including India country profile.",
    ),
    KnowledgeSourceRecord(
        source_id="who_save_lives_package",
        title="Save LIVES: A Road Safety Technical Package",
        publisher="World Health Organization (WHO)",
        source_url="https://iris.who.int/server/api/core/bitstreams/7a2adf80-ea62-4aa6-98a3-fb84d9de8d7f/content",
        publication_date="2017-05-01",
        document_identifier="ISBN 978-92-4-151170-4",
        category="road_safety_guidelines",
        licensing_and_access="Open Access via WHO IRIS repository.",
        authority_level="Intergovernmental Evidence-Based Technical Guidelines (WHO)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/road_safety_guidelines/who_save_lives_road_safety_package.pdf",
        notes="60-page intervention framework covering Speed management, Infrastructure, Vehicle safety, Enforcement, and Survival.",
    ),
    KnowledgeSourceRecord(
        source_id="paper_dcrnn_2018",
        title="Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting (Li et al., ICLR 2018)",
        publisher="arXiv / ICLR 2018 Open-Access Preprint",
        source_url="https://arxiv.org/pdf/1707.01926",
        publication_date="2018-02-22",
        document_identifier="arXiv:1707.01926",
        category="research_papers",
        licensing_and_access="Open-access arXiv distribution.",
        authority_level="Peer-Reviewed ML Traffic Forecasting Paper (ICLR 2018)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/research_papers/dcrnn_traffic_forecasting_li_2018.pdf",
        notes="16-page foundational benchmark paper introducing METR-LA and PEMS-BAY traffic speed forecasting protocols.",
    ),
    KnowledgeSourceRecord(
        source_id="paper_graph_wavenet_2019",
        title="Graph WaveNet for Deep Spatial-Temporal Graph Modeling (Wu et al., IJCAI 2019)",
        publisher="arXiv / IJCAI 2019 Open-Access Preprint",
        source_url="https://arxiv.org/pdf/1906.00121",
        publication_date="2019-05-31",
        document_identifier="arXiv:1906.00121",
        category="research_papers",
        licensing_and_access="Open-access arXiv distribution.",
        authority_level="Peer-Reviewed Spatio-Temporal Graph Paper (IJCAI 2019)",
        reliability_score="HIGH",
        acquisition_status="COLLECTED",
        local_relpath="data/knowledge/raw/research_papers/graph_wavenet_wu_2019.pdf",
        notes="7-page paper describing the Graph WaveNet architecture evaluated in ROADGUARD A21.",
    ),
    KnowledgeSourceRecord(
        source_id="roadguard_internal_docs_ml",
        title="ROADGUARD Internal ML Architecture, Model Cards, Explainability, and Evaluation Documentation",
        publisher="ROADGUARD Engineering Team (Repository Native)",
        source_url="repo://docs/ml/",
        publication_date="2026-12-08",
        document_identifier="ROADGUARD-DOCS-ML-GROUP-A",
        category="technical_documentation",
        licensing_and_access="Repository-internal project documentation (reused in place without duplicating source files).",
        authority_level="System Architecture & Model Governance Documentation",
        reliability_score="HIGH",
        acquisition_status="REPOSITORY_NATIVE",
        local_relpath="docs/ml",
        notes="Includes MODEL_CATALOGUE.md, 10 model cards, explainability audit, readiness audit, CLI & Dashboard guides.",
    ),
)

_BY_LOCAL_PATH: Dict[str, KnowledgeSourceRecord] = {
    rec.local_relpath: rec for rec in AUTHORITATIVE_SOURCES if rec.local_relpath
}


def resolve_source_for_file(
    file_path: Path,
    category: str,
    project_root: Path = PROJECT_ROOT,
) -> KnowledgeSourceRecord:
    """Match a local file path to its catalogued KnowledgeSourceRecord cleanly."""
    try:
        rel = file_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        rel = file_path.as_posix()

    if rel in _BY_LOCAL_PATH:
        return _BY_LOCAL_PATH[rel]

    if rel.startswith("docs/ml/"):
        return KnowledgeSourceRecord(
            source_id=f"roadguard_doc_{file_path.stem}",
            title=file_path.stem.replace("_", " "),
            publisher="ROADGUARD Engineering Team (Repository Native)",
            source_url=f"repo://{rel}",
            publication_date="2026-12-08",
            document_identifier=f"ROADGUARD-DOC-{file_path.stem.upper()}",
            category="technical_documentation",
            licensing_and_access="Repository-internal project documentation (reused in place).",
            authority_level="System Governance & Model Card Documentation",
            reliability_score="HIGH",
            acquisition_status="REPOSITORY_NATIVE",
            local_relpath=rel,
        )

    return KnowledgeSourceRecord(
        source_id="uncatalogued_local_file",
        title=file_path.stem.replace("_", " ").title(),
        publisher="UNVERIFIED_LOCAL_SOURCE",
        source_url=f"file://{rel}",
        publication_date=None,
        document_identifier=f"LOCAL-{file_path.stem.upper()}",
        category=category,
        licensing_and_access="Local file not registered in AUTHORITATIVE_SOURCES.",
        authority_level="UNCATALOGUED (Requires Review)",
        reliability_score="CONDITIONAL",
        acquisition_status="COLLECTED",
        local_relpath=rel,
    )
