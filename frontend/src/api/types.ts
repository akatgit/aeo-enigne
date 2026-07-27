// Mirrors db/repository.py's get_run() return shape (api/main.py's
// GET /api/run/{run_id} passes it through unchanged) and, one level down,
// the skill postprocess() shapes in skills/*.py that produced each field.

export interface MigratedFields {
  title: string
  description: string
  category: string
  material: string | null
  color: string | null
  brand_line: string | null
  source_confidence: number
  [key: string]: unknown
}

export interface SizingFit {
  direction: 'runs_large' | 'runs_small' | 'true_to_size'
  magnitude: string
  citation_count: number
  // skills/review_synthesizer_skill.py's _determine_sizing() returns the string
  // "high"|"medium"|"low" once there's enough signal, but 0.0 (a bare float)
  // when there were no sizing mentions at all to judge — both are real shapes.
  confidence: string | number
}

export interface ReviewInsights {
  sizing_fit: SizingFit
  // 0 whenever call_llm() returned nothing (no API key configured, or the
  // call failed) — skills/review_synthesizer_skill.py's postprocess() never
  // fabricates a score, it just leaves this at the code-side default.
  comfort_score: number
  durability_mentions: number
  wear_contexts: string[]
  weather_mentions: string[]
  sentiment: { positive: number; neutral: number; negative: number }
  key_praise_themes: string[]
  key_concern_themes: string[]
  total_reviews_analyzed: number
  average_rating: number
  flagged_review_claims: string[]
  // Only present when an LLM call actually produced them.
  sizing_guidance_text?: string
  durability_summary?: string
}

export type GapSeverity = 'critical' | 'moderate' | 'nice_to_have'

export interface SemanticGap {
  gap_type: string
  description: string
  severity: GapSeverity
  suggested_fill: string | null
  already_covered_by: string | null
  // Set by api/main.py's GET /api/run/{run_id} only (cross-referenced
  // against generated_schema.jsonld.additionalProperty there) — absent on
  // GET /api/products/{id}/runs (History), which doesn't compute it.
  // SemanticGapsCard treats "some gap missing this" as "no filled info
  // available" rather than guessing, see that component.
  filled?: boolean
}

// "source" is absent on tags from before this field existed (older stored
// runs) — AestheticTagsCard.tsx treats that the same as "design_copy".
export interface MultimodalTag {
  label: string
  category: string
  confidence: number
  source_phrase: string
  source?: 'design_copy' | 'inferred_from_description'
}

export interface GeneratedSchema {
  jsonld: Record<string, unknown>
  schema_version: string
  properties_mapped: number
  gaps_filled: number
  gaps_unfilled: number
  is_valid: boolean
}

// check_type/field_path/description/severity — the shape both guardrail
// passes emit (guardrails/deterministic.py's _violation(), guardrails/llm_judge.py's
// run_llm_judge()). field_path is usually "$"-rooted ("$.description",
// "$.additionalProperty[0].value") but the LLM judge (Pass 2) doesn't
// reliably follow that convention — a bare "description" shows up too.
// api/main.py's POST /api/approve resolves either form the same way.
export type GuardrailSeverity = 'critical' | 'moderate' | 'advisory'

export interface GuardrailViolation {
  check_type: string
  field_path: string
  description: string
  severity: GuardrailSeverity
}

// Mirrors guardrails/self_correct.py's compute_schema_diff() output, as
// annotated by graph/nodes.py's self_correct_node — one entry per text
// field self-correct actually changed on its one retry pass.
export interface SelfCorrectChange {
  field_path: string
  before: string
  after: string
  resolved_check_types: string[]
}

// Mirrors api/main.py's _build_ai_inferred_fields() output — one entry per
// additionalProperty that exists only because an LLM inferred it to fill a
// gap, never sourced from the merchant's actual input. Drives Control
// Room's "AI-inferred content" section (Screen 3). `verified` is always
// false here (see that function's docstring) — the merchandiser's actual
// confirmed/edited/removed disposition is tracked client-side until
// submitted via ApproveRequest.inferred_decisions.
export interface AiInferredField {
  gap_type: string
  property_name: string
  value: string
  source: 'ai_inferred'
  verified: boolean
}

export type InferredDecision = 'confirmed' | 'edited' | 'removed'

// Mirrors api/main.py's ApprovalEditInput/ApproveRequest (POST /api/approve/{run_id}).
export interface ApprovalEdit {
  field_path: string
  corrected: string
  check_type: string
}

export type ApprovalDecision = 'approved' | 'rejected' | 'override'

export interface ApproveRequest {
  decision: ApprovalDecision
  user_id: string
  edits: ApprovalEdit[]
  notes?: string
  // Keyed by AiInferredField.property_name — one entry per AI-inferred
  // field the merchandiser has acted on (see ControlRoomScreen's AI-inferred
  // content section). Omitted entirely when the run had none.
  inferred_decisions?: Record<string, InferredDecision>
}

// The run's latest human decision, if any — null until POST /api/approve
// has been called at least once for this run_id. Lets the Control Room's
// approved/rejected in-place views (and their "corrections applied" /
// rejection-reason text) survive a page refresh instead of only being
// known in the moment submitDecision() resolves.
export interface LatestApproval {
  decision: ApprovalDecision
  approved_by: string
  notes: string | null
  human_edits: Record<string, { original: unknown; corrected: string; check_type: string }> | null
  approved_schema: GeneratedSchema | null
  inferred_decisions: Record<string, InferredDecision> | null
  created_at: string | null
}

export interface RunResponse {
  run_id: string
  product_id: string
  product_name: string
  brand: string
  category: string | null
  // Non-null only for products ingested via the "Scrape URL" tab (see
  // Product.existing_jsonld's docstring, db/models.py) — gates whether the
  // Workbench's JSON-LD comparison section (and its own fetch to GET
  // /api/run/{run_id}/jsonld-comparison) renders at all.
  existing_jsonld: Record<string, unknown> | null
  migrated_fields: MigratedFields | null
  review_insights: ReviewInsights | null
  multimodal_tags: MultimodalTag[] | null
  semantic_gaps: SemanticGap[] | null
  generated_schema: GeneratedSchema | null
  guardrail_status: 'pending' | 'passed' | 'failed'
  guardrail_violations: GuardrailViolation[]
  retry_count: number
  // Both null when self_correct_node never ran (guardrails passed on the
  // first try) — see graph/pipeline.py's AEOState docstring. guardrail_violations
  // above is always the LATEST check result, so after a successful retry it's
  // empty even though these two show what was originally wrong and what
  // self-correct changed to fix it.
  pre_correct_violations: GuardrailViolation[] | null
  self_correct_changes: SelfCorrectChange[] | null
  // Only set by GET /api/run/{run_id} — absent (undefined) on GET
  // /api/products/{id}/runs (History), same asymmetry as SemanticGap.filled.
  ai_inferred_fields?: AiInferredField[]
  status: 'processing' | 'review' | 'approved' | 'rejected'
  created_at: string | null
  completed_at: string | null
  latest_approval: LatestApproval | null
}

// Mirrors api/main.py's SuggestFixRequest (POST /api/run/{run_id}/suggest-fix)
// — the "Fix with AI" button. suggested is null (not an error) when the LLM
// is unavailable or the call failed, same as graph/llm.py's call_llm().
export interface SuggestFixRequest {
  field_path: string
  check_type: string
  description: string
}

export interface SuggestFixResponse {
  suggested: string | null
}

// Mirrors db.get_products_list() (GET /api/products) — one row per product
// for History's Products List view. latest_status extends RunResponse's
// status union with "no_runs" (a product row with zero enrichment runs).
export interface ProductListItem {
  product_id: string
  product_name: string
  brand: string
  category: string | null
  run_count: number
  last_run_at: string | null
  latest_status: RunResponse['status'] | 'no_runs'
}

// Mirrors api/main.py's POST /api/approve human_edits shape stored on
// approvals.human_edits — keyed by field_path.
export interface HumanEditRecord {
  original: unknown
  corrected: string
  check_type: string
}

export interface RunApproval {
  id: string
  decision: ApprovalDecision
  human_edits: Record<string, HumanEditRecord> | null
  approved_schema: GeneratedSchema | null
  inferred_decisions: Record<string, InferredDecision> | null
  approved_by: string
  notes: string | null
  created_at: string | null
}

// One run's full Phase 1/2/3 output, as returned inside GET
// /api/products/{product_id}/runs — mirrors db.get_run_history(), a
// superset of RunResponse's fields (adds `approvals`, drops the
// product-identity fields already hoisted to ProductRunsResponse).
export interface ProductRunSummary {
  run_id: string
  status: RunResponse['status']
  migrated_fields: MigratedFields | null
  review_insights: ReviewInsights | null
  multimodal_tags: MultimodalTag[] | null
  semantic_gaps: SemanticGap[] | null
  guardrail_status: RunResponse['guardrail_status']
  guardrail_violations: GuardrailViolation[]
  retry_count: number
  pre_correct_violations: GuardrailViolation[] | null
  self_correct_changes: SelfCorrectChange[] | null
  generated_schema: GeneratedSchema | null
  created_at: string | null
  completed_at: string | null
  approvals: RunApproval[]
}

// Mirrors api/main.py's db.get_product_raw_inputs() shape.
export interface RawInputs {
  raw_seo_meta: string | null
  raw_reviews: string | null
  raw_design_copy: string | null
  raw_product_description: string | null
}

// GET /api/products/{product_id}/runs — History's Run Detail view.
export interface ProductRunsResponse {
  product_id: string
  product_name: string
  brand: string
  category: string | null
  total_runs: number
  raw_inputs: RawInputs
  runs: ProductRunSummary[]
}

// POST /api/rerun/{run_id} (reject -> re-run with feedback).
export interface RerunRequest {
  feedback: string
}

export interface RerunResponse {
  run_id: string
}

// Mirrors api/main.py's BatchProductInput — the same raw-input shape a
// single-product ingestion uses, keyed one per product in a batch.
export interface BatchProductInput {
  product_id: string
  brand: string
  category?: string
  raw_seo_meta?: string
  raw_reviews?: string | null
  raw_design_copy?: string | null
  raw_product_description?: string
}

export interface BatchCreateResponse {
  batch_id: string
  status: string
  total_products: number
}

// Mirrors api/main.py's POST /api/scrape-url — Ingestion Console's "Scrape
// URL" tab. Same shape as BatchProductInput so the response hands straight
// into SingleProductForm's initialValues with no conversion.
export interface ScrapeUrlRequest {
  url: string
}

export type ScrapeUrlResponse = BatchProductInput

export type BatchItemStatus = 'pending' | 'completed' | 'failed'

export interface BatchItem {
  product_id: string
  run_id: string | null
  status: BatchItemStatus
  skill_time_seconds: number | null
  llm_time_seconds: number | null
  error: string | null
  completed_at: string | null
}

export interface BatchResponse {
  batch_id: string
  status: 'processing' | 'completed' | 'failed'
  total_products: number
  completed_products: number
  failed_products: number
  created_at: string | null
  completed_at: string | null
  items: BatchItem[]
}

// Mirrors db.get_analytics() + memory.get_correction_counts_by_date(),
// merged by api/main.py's GET /api/analytics into this one payload.
export interface GapTypeCount {
  gap_type: string
  count: number
}

export interface ViolationsByDate {
  date: string
  code_caught: number
  llm_caught: number
}

export interface TimingByProduct {
  product_id: string
  skill_time_seconds: number
  llm_time_seconds: number
}

export interface CorrectionCountByDate {
  date: string
  count: number
}

export interface AnalyticsResponse {
  total_products_enriched: number
  guardrail_pass_fail: { passed: number; failed: number }
  most_common_gap_types: GapTypeCount[]
  violations_by_date: ViolationsByDate[]
  timing_by_product: TimingByProduct[]
  corrections_over_time: CorrectionCountByDate[]
}

// Admin screen — mirrors api/main.py's three POST /api/admin/* endpoints.
export interface RebuildRagResponse {
  status: string
  chunk_counts: Record<string, number>
}

export interface ClearPreferencesResponse {
  status: string
}

export interface ResetDbResponse {
  status: string
  deleted_counts: Record<string, number>
}

// Mirrors api/main.py's GET /api/run/{run_id}/jsonld-comparison
// (skills/jsonld_diff_skill.py's postprocess() output) — Workbench's
// existing-vs-generated JSON-LD comparison section, only fetched when
// RunResponse.existing_jsonld is non-null.
export interface JsonLdComparisonResponse {
  has_comparison: boolean
  existing_property_count?: number
  generated_property_count?: number
  added_properties?: string[]
  improved_properties?: string[]
  unchanged_properties?: string[]
  not_carried_over_properties?: string[]
  explanation?: string
}
