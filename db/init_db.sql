-- AEO Content Enrichment Engine — Database Schema
-- PostgreSQL with JSONB + pgvector extension
-- Run this to initialize the database.

-- Enable pgvector for embedding similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- ═══════════════════════════════════════════════════════
-- 1. Products table — core product identity + raw snapshots
-- ═══════════════════════════════════════════════════════
CREATE TABLE products (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    product_id          VARCHAR(100) UNIQUE NOT NULL,
    sku                 VARCHAR(100),
    brand               VARCHAR(200) NOT NULL,
    category            VARCHAR(200),
    raw_seo_meta        TEXT,
    raw_reviews         TEXT,
    raw_design_copy     TEXT,
    raw_product_desc    TEXT,
    -- Populated only by the "Scrape URL" ingestion path — NULL for products
    -- entered by hand or via batch upload. existing_jsonld is whatever
    -- JSON-LD block was already on the source page, kept for a future
    -- feature comparing it against this engine's own generated schema.
    source_url          TEXT,
    existing_jsonld     JSONB,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_products_product_id ON products(product_id);
CREATE INDEX idx_products_category ON products(category);

-- ═══════════════════════════════════════════════════════
-- 2. Enrichment Runs — one row per pipeline execution
-- ═══════════════════════════════════════════════════════
CREATE TABLE enrichment_runs (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    product_id              UUID NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    
    -- Phase 1 outputs
    migrated_fields         JSONB,
    review_insights         JSONB,
    multimodal_tags         JSONB,
    
    -- Phase 2 output
    semantic_gaps           JSONB,
    
    -- Phase 3 output
    generated_schema        JSONB,
    
    -- Guardrail state
    guardrail_status        VARCHAR(20) NOT NULL DEFAULT 'pending',
    guardrail_violations    JSONB DEFAULT '[]'::jsonb,
    retry_count             INTEGER DEFAULT 0,

    -- Self-correct audit trail — NULL when self_correct_node never ran
    -- (guardrails passed on the first try).
    pre_correct_violations  JSONB,
    self_correct_changes    JSONB,

    -- Pipeline status
    status                  VARCHAR(20) NOT NULL DEFAULT 'processing',
    -- Valid: 'processing' | 'review' | 'approved' | 'rejected'
    
    created_at              TIMESTAMPTZ DEFAULT NOW(),
    completed_at            TIMESTAMPTZ,
    
    CONSTRAINT chk_guardrail_status CHECK (guardrail_status IN ('pending', 'passed', 'failed')),
    CONSTRAINT chk_status CHECK (status IN ('processing', 'review', 'approved', 'rejected')),
    CONSTRAINT chk_retry_count CHECK (retry_count >= 0 AND retry_count <= 1)
);

CREATE INDEX idx_runs_product ON enrichment_runs(product_id);
CREATE INDEX idx_runs_status ON enrichment_runs(status);
CREATE INDEX idx_runs_created ON enrichment_runs(created_at DESC);

-- ═══════════════════════════════════════════════════════
-- 3. Approvals — human decisions on enrichment runs
-- ═══════════════════════════════════════════════════════
CREATE TABLE approvals (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id              UUID NOT NULL REFERENCES enrichment_runs(id) ON DELETE CASCADE,
    decision            VARCHAR(20) NOT NULL,
    -- Valid: 'approved' | 'rejected' | 'override'
    human_edits         JSONB,                  -- diff of manual corrections
    approved_schema     JSONB,                  -- final JSON-LD (may differ from generated)
    approved_by         VARCHAR(100) NOT NULL,
    notes               TEXT,
    -- Per-field disposition on Control Room's AI-inferred content section:
    -- {property_name: "confirmed" | "edited" | "removed"}. NULL if none.
    inferred_decisions  JSONB,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT chk_decision CHECK (decision IN ('approved', 'rejected', 'override'))
);

CREATE INDEX idx_approvals_run ON approvals(run_id);
CREATE INDEX idx_approvals_by ON approvals(approved_by);

-- ═══════════════════════════════════════════════════════
-- 4. Preferences — per-node memory / correction store
-- ═══════════════════════════════════════════════════════
CREATE TABLE preferences (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    node_type           VARCHAR(50) NOT NULL,
    -- Valid: 'seo_migrator' | 'review_synthesizer' | 'multimodal_tagger' | 'gap_finder' | 'schema_synthesis'
    correction_type     VARCHAR(100),
    product_category    VARCHAR(200),
    original_value      TEXT NOT NULL,
    corrected_value     TEXT NOT NULL,
    embedding           vector(1536),           -- for similarity retrieval (adjust dim to your model)
    corrected_by        VARCHAR(100) NOT NULL,
    is_active           BOOLEAN DEFAULT true,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT chk_node_type CHECK (node_type IN (
        'seo_migrator', 'review_synthesizer', 'multimodal_tagger', 
        'gap_finder', 'schema_synthesis'
    ))
);

CREATE INDEX idx_pref_node ON preferences(node_type);
CREATE INDEX idx_pref_category ON preferences(product_category);
CREATE INDEX idx_pref_active ON preferences(is_active) WHERE is_active = true;

-- ANN index for embedding similarity search
-- (ivfflat for moderate scale; switch to hnsw for production)
CREATE INDEX idx_pref_embedding ON preferences
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 20);

-- ═══════════════════════════════════════════════════════
-- 5. Batches — one row per bulk-ingestion job (POST /api/batch)
-- ═══════════════════════════════════════════════════════
CREATE TABLE batches (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status              VARCHAR(20) NOT NULL DEFAULT 'processing',
    -- Valid: 'processing' | 'completed' | 'failed'
    total_products      INTEGER NOT NULL,
    completed_products  INTEGER NOT NULL DEFAULT 0,
    failed_products     INTEGER NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    completed_at        TIMESTAMPTZ,

    CONSTRAINT chk_batch_status CHECK (status IN ('processing', 'completed', 'failed')),
    CONSTRAINT chk_batch_counts CHECK (completed_products + failed_products <= total_products)
);

CREATE INDEX idx_batches_status ON batches(status);
CREATE INDEX idx_batches_created ON batches(created_at DESC);

-- ═══════════════════════════════════════════════════════
-- 6. Batch items — one row per product within a batch. This is what
--    POST /api/batch exists to surface: the skill-time-vs-LLM-time split
--    per product, so slow LLM calls (not the deterministic skill layer)
--    show up clearly as the optimization target.
-- ═══════════════════════════════════════════════════════
CREATE TABLE batch_items (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    batch_id            UUID NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    position            INTEGER NOT NULL,          -- 0-based index in the submitted batch, for stable ordering
    product_id          VARCHAR(100) NOT NULL,     -- business product_id from the batch payload
    run_id              UUID REFERENCES enrichment_runs(id) ON DELETE SET NULL,
    status              VARCHAR(20) NOT NULL DEFAULT 'pending',
    -- Valid: 'pending' | 'completed' | 'failed'
    skill_time_seconds  DOUBLE PRECISION,          -- wall time minus llm_time_seconds — preprocess()/postprocess(), zero LLM
    llm_time_seconds    DOUBLE PRECISION,          -- cumulative time inside call_llm() for this product
    error               TEXT,                      -- exception message, when status = 'failed'
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    completed_at        TIMESTAMPTZ,

    CONSTRAINT chk_batch_item_status CHECK (status IN ('pending', 'completed', 'failed'))
);

CREATE INDEX idx_batch_items_batch ON batch_items(batch_id);
CREATE INDEX idx_batch_items_status ON batch_items(status);

-- ═══════════════════════════════════════════════════════
-- Helper: update timestamp trigger
-- ═══════════════════════════════════════════════════════
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_products_updated
    BEFORE UPDATE ON products
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();
