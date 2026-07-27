"""
AEO Content Enrichment Engine — SQLAlchemy models.

Mirrors db/init_db.sql table-for-table (products, enrichment_runs, approvals,
preferences, batches, batch_items). Two portability shims let the same models run against both the
production PostgreSQL database (settings.DATABASE_URL) and SQLite for local
dev/tests (see .env.example's commented SQLite fallback):
    - GUID: native UUID on PostgreSQL, CHAR(36) elsewhere.
    - JSONVariant: JSONB on PostgreSQL, JSON (TEXT-backed) elsewhere.
Server-side specifics init_db.sql expresses that an ORM can't (the
pgvector extension/ivfflat index, the update_updated_at trigger) are left to
that script; `updated_at` here is instead maintained via Column(onupdate=...).

get_engine()/get_session() build the SQLAlchemy engine from
settings.DATABASE_URL lazily, on first use — not at import time — so that
`import db` never requires a live database or even the right driver
installed (e.g. psycopg2 for the default PostgreSQL DATABASE_URL). Every
other module in this codebase that talks to external infra (rag/retriever's
ChromaDB client, graph/llm's provider clients) defers the same way. Only
db/repository.py should call get_session() directly.

The `preferences` table is modeled here for schema parity only; the live
preference store is ChromaDB (memory/preference_store.py), and nothing in
this codebase writes to the Preference model.
"""
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker
from sqlalchemy.types import CHAR, TypeDecorator

from config import settings


class Base(DeclarativeBase):
    pass


class GUID(TypeDecorator):
    """Platform-independent UUID type. Mirrors init_db.sql's
    `UUID PRIMARY KEY DEFAULT gen_random_uuid()` columns — native UUID on
    PostgreSQL, a CHAR(36) hex string elsewhere — without requiring
    PostgreSQL for local dev/tests."""

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        if not isinstance(value, uuid.UUID):
            value = uuid.UUID(str(value))
        return value if dialect.name == "postgresql" else str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        return value if isinstance(value, uuid.UUID) else uuid.UUID(value)


# JSON on every dialect, upgraded to native JSONB on PostgreSQL — matches
# init_db.sql's JSONB columns while staying queryable as plain JSON on SQLite.
JSONVariant = JSON().with_variant(JSONB, "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ═══════════════════════════════════════════════════════
# 1. Products
# ═══════════════════════════════════════════════════════

class Product(Base):
    __tablename__ = "products"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    product_id = Column(String(100), unique=True, nullable=False)
    sku = Column(String(100))
    brand = Column(String(200), nullable=False)
    category = Column(String(200))
    raw_seo_meta = Column(Text)
    raw_reviews = Column(Text)
    raw_design_copy = Column(Text)
    raw_product_desc = Column(Text)
    # Populated only by the "Scrape URL" ingestion path (api/main.py's
    # POST /api/scrape-url) — NULL for products entered by hand or via
    # batch upload. existing_jsonld is whatever <script
    # type="application/ld+json"> block (if any) was already on the source
    # page, captured verbatim for a future feature comparing it against this
    # engine's own generated_schema.jsonld; nothing reads it yet.
    source_url = Column(Text)
    existing_jsonld = Column(JSONVariant)
    created_at = Column(DateTime(timezone=True), default=_utcnow)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    runs = relationship("EnrichmentRun", back_populates="product", cascade="all, delete-orphan")


# ═══════════════════════════════════════════════════════
# 2. Enrichment Runs — one row per pipeline execution
# ═══════════════════════════════════════════════════════

class EnrichmentRun(Base):
    __tablename__ = "enrichment_runs"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    product_id = Column(GUID, ForeignKey("products.id", ondelete="CASCADE"), nullable=False)

    # Phase 1 outputs
    migrated_fields = Column(JSONVariant)
    review_insights = Column(JSONVariant)
    multimodal_tags = Column(JSONVariant)

    # Phase 2 output
    semantic_gaps = Column(JSONVariant)

    # Phase 3 output
    generated_schema = Column(JSONVariant)

    # Guardrail state
    guardrail_status = Column(String(20), nullable=False, default="pending")
    guardrail_violations = Column(JSONVariant, default=list)
    retry_count = Column(Integer, default=0)

    # Self-correct audit trail — NULL when self_correct_node never ran
    # (guardrails passed on the first try). See graph/pipeline.py's AEOState
    # docstring for why these can't just be derived from guardrail_violations.
    pre_correct_violations = Column(JSONVariant)
    self_correct_changes = Column(JSONVariant)

    # Pipeline status: 'processing' | 'review' | 'approved' | 'rejected'
    status = Column(String(20), nullable=False, default="processing")

    created_at = Column(DateTime(timezone=True), default=_utcnow)
    completed_at = Column(DateTime(timezone=True))

    product = relationship("Product", back_populates="runs")
    approvals = relationship("Approval", back_populates="run", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("guardrail_status IN ('pending', 'passed', 'failed')", name="chk_guardrail_status"),
        CheckConstraint("status IN ('processing', 'review', 'approved', 'rejected')", name="chk_status"),
        CheckConstraint("retry_count >= 0 AND retry_count <= 1", name="chk_retry_count"),
    )


# ═══════════════════════════════════════════════════════
# 3. Approvals — human decisions on enrichment runs
# ═══════════════════════════════════════════════════════

class Approval(Base):
    __tablename__ = "approvals"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    run_id = Column(GUID, ForeignKey("enrichment_runs.id", ondelete="CASCADE"), nullable=False)
    decision = Column(String(20), nullable=False)  # 'approved' | 'rejected' | 'override'
    human_edits = Column(JSONVariant)               # diff of manual corrections
    approved_schema = Column(JSONVariant)            # final JSON-LD (may differ from generated)
    approved_by = Column(String(100), nullable=False)
    notes = Column(Text)
    # Merchandiser's per-field disposition on Control Room's AI-inferred
    # content section: {property_name: "confirmed" | "edited" | "removed"}.
    # NULL when this approval had none (nothing AI-inferred was on the run,
    # or it predates this feature).
    inferred_decisions = Column(JSONVariant)
    created_at = Column(DateTime(timezone=True), default=_utcnow)

    run = relationship("EnrichmentRun", back_populates="approvals")

    __table_args__ = (
        CheckConstraint("decision IN ('approved', 'rejected', 'override')", name="chk_decision"),
    )


# ═══════════════════════════════════════════════════════
# 4. Preferences — per-node memory / correction store (schema parity only;
#    see module docstring — the live store is ChromaDB, not this table)
# ═══════════════════════════════════════════════════════

class Preference(Base):
    __tablename__ = "preferences"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    node_type = Column(String(50), nullable=False)
    correction_type = Column(String(100))
    product_category = Column(String(200))
    original_value = Column(Text, nullable=False)
    corrected_value = Column(Text, nullable=False)
    corrected_by = Column(String(100), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (
        CheckConstraint(
            "node_type IN ('seo_migrator', 'review_synthesizer', 'multimodal_tagger', "
            "'gap_finder', 'schema_synthesis')",
            name="chk_node_type",
        ),
    )


# ═══════════════════════════════════════════════════════
# 5. Batches — one row per bulk-ingestion job (POST /api/batch)
# ═══════════════════════════════════════════════════════

class Batch(Base):
    __tablename__ = "batches"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    status = Column(String(20), nullable=False, default="processing")  # 'processing' | 'completed' | 'failed'
    total_products = Column(Integer, nullable=False)
    completed_products = Column(Integer, nullable=False, default=0)
    failed_products = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=_utcnow)
    completed_at = Column(DateTime(timezone=True))

    items = relationship("BatchItem", back_populates="batch", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("status IN ('processing', 'completed', 'failed')", name="chk_batch_status"),
        CheckConstraint("completed_products + failed_products <= total_products", name="chk_batch_counts"),
    )


# ═══════════════════════════════════════════════════════
# 6. Batch items — one row per product within a batch; the skill-time-vs-
#    LLM-time split POST /api/batch exists to surface (see graph/timing.py)
# ═══════════════════════════════════════════════════════

class BatchItem(Base):
    __tablename__ = "batch_items"

    id = Column(GUID, primary_key=True, default=uuid.uuid4)
    batch_id = Column(GUID, ForeignKey("batches.id", ondelete="CASCADE"), nullable=False)
    position = Column(Integer, nullable=False)  # 0-based index in the submitted batch, for stable ordering
    product_id = Column(String(100), nullable=False)  # business product_id from the batch payload
    run_id = Column(GUID, ForeignKey("enrichment_runs.id", ondelete="SET NULL"))
    status = Column(String(20), nullable=False, default="pending")  # 'pending' | 'completed' | 'failed'
    skill_time_seconds = Column(Float)  # wall time minus llm_time_seconds
    llm_time_seconds = Column(Float)    # cumulative time inside call_llm() for this product
    error = Column(Text)                # exception message, when status = 'failed'
    created_at = Column(DateTime(timezone=True), default=_utcnow)
    completed_at = Column(DateTime(timezone=True))

    batch = relationship("Batch", back_populates="items")

    __table_args__ = (
        CheckConstraint("status IN ('pending', 'completed', 'failed')", name="chk_batch_item_status"),
    )


# ═══════════════════════════════════════════════════════
# Engine / session factory
# ═══════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def get_engine():
    """Builds (once, then caches) the SQLAlchemy engine from
    settings.DATABASE_URL. Deferred rather than built at import time — see
    module docstring."""
    url = settings.DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


def get_session():
    """New Session bound to get_engine(). Use as `with get_session() as session: ...`."""
    return sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)()


def init_db() -> None:
    """Create all tables against get_engine(). On PostgreSQL, prefer running
    db/init_db.sql directly — it also sets up the pgvector extension and the
    ivfflat index this ORM layer can't express. This is mainly for SQLite
    local dev/tests."""
    Base.metadata.create_all(bind=get_engine())
