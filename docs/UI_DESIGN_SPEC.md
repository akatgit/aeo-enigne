# AEO Engine — UI Design Specification

Reference this document when implementing the React frontend. Each screen spec includes exact layout, components, data mapping, and interactions.

---

## Global: Navigation shell

**Layout:** Fixed top bar across all 3 screens.

| Component | Position | Detail |
|-----------|----------|--------|
| Logo | Left | Icon (ti-box) + "AEO engine" text, 14px weight 500 |
| Tab bar | Center | 3 tabs with icons: "Ingest" (ti-upload), "Workbench" (ti-columns), "Control room" (ti-shield-check). Pill-style selector, active tab has surface-2 background |
| User avatar | Right | Initials circle (24px) + role label "Merchandiser" |

**Navigation behavior:**
- Tabs are disabled until relevant: Workbench disabled until pipeline completes, Control room disabled until workbench reviewed
- Active tab has white/surface-2 background, others are transparent
- URL routing: `/ingest`, `/workbench/:runId`, `/control/:runId`

---

## Screen 1: Ingestion console (`/ingest`)

**Purpose:** User pastes raw e-commerce data and triggers the pipeline.

### Layout
```
┌─────────────────────────────────────────────────┐
│  [Product ID search bar]            [Quick sync] │
├─────────────────────┬───────────────────────────┤
│  HTML meta tags     │  Design copy / lookbook    │
│  textarea           │  textarea                  │
├─────────────────────┴───────────────────────────┤
│  Product description (full width textarea)       │
├─────────────────────────────────────────────────┤
│  Customer review feed (full width textarea)      │
├─────────────────────────────────────────────────┤
│  [hint text]              [Generate blueprint ▶] │
└─────────────────────────────────────────────────┘
```

### Components

1. **Quick sync bar** (top)
   - Text input: placeholder "Search by product ID or URL (e.g. ALP-JKT-001)"
   - Button: "Quick sync" with ti-refresh icon
   - Purpose: simulates pulling from legacy PIM (for demo, loads from sample_products.json)

2. **Input cards** (2-column grid, then 2 full-width)
   - Each card has: icon + label, hint text, textarea, node badge
   - Card 1: `ti-code` "HTML meta tags / SEO keywords" → badge "Feeds: SEO migrator" (teal)
   - Card 2: `ti-palette` "Design copy / lookbook" → badge "Feeds: Multi-modal tagger" (purple)
   - Card 3 (full): `ti-file-text` "Product description" → badge "Feeds: Gap finder + tagger" (teal)
   - Card 4 (full): `ti-message-dots` "Customer review feed" → badge "Feeds: Review synthesizer" (teal)

3. **Generate button** (bottom right)
   - Primary accent button: "Generate semantic blueprint" with ti-sparkles icon
   - Left side: hint "Pipeline runs 4 nodes + guardrails. Takes ~15-30 seconds."
   - On click: POST /api/ingest, show loading spinner, navigate to workbench on completion

### Data mapping
```
Input field          →  API field              →  State key
Meta tags textarea   →  raw_seo_meta           →  state.raw_seo_meta
Design copy textarea →  raw_design_copy        →  state.raw_design_copy
Product desc textarea→  raw_product_description→  state.raw_product_description
Review feed textarea →  raw_reviews            →  state.raw_reviews
```

### Loading state
- Replace generate button with pulsing progress bar
- Show step labels as they complete: "Running SEO migrator..." → "Running review synthesizer..." → "Analyzing gaps..." → "Synthesizing schema..." → "Running guardrails..."
- On completion: auto-navigate to `/workbench/:runId`

---

## Screen 2: Merchandiser workbench (`/workbench/:runId`)

**Purpose:** Side-by-side review of generated JSON-LD and AI insights.

### Layout
```
┌──────────────────────────┬───────────────────────┐
│  Header: product badge   │                       │
├──────────────────────────┼───────────────────────┤
│                          │  Semantic gaps card    │
│  JSON-LD code viewport   │  (list with severity)  │
│  (syntax highlighted)    ├───────────────────────┤
│  with line numbers       │  Review insights card  │
│                          │  (metrics + sizing)    │
│  58% width               ├───────────────────────┤
│                          │  Aesthetic tags card   │
│                          │  (pill cloud)          │
│                          │  42% width             │
├──────────────────────────┴───────────────────────┤
│  [Export JSON-LD]               [Proceed to review]│
└─────────────────────────────────────────────────┘
```

### Left column: JSON-LD viewport (58%)
- Code block with syntax highlighting (use a simple approach — color keys, values, comments differently)
- Line numbers in muted color on left gutter
- Top bar: "Generated JSON-LD" label + badge showing "v1.0 · {N} properties"
- Scrollable if content exceeds viewport height

**Syntax color mapping:**
- JSON keys → `var(--text-accent)` (blue)
- String values → `var(--text-success)` (green)
- Comments → `var(--text-warning)` (amber)
- Brackets/structural → `var(--text-primary)`

### Right column: Insights panel (42%)

**Card 1: Semantic gaps**
- Title: ti-alert-triangle icon + "Semantic gaps (N found)"
- List items, each with severity badge + description text
- Severity badges: critical = bg-danger/text-danger, moderate = bg-warning/text-warning, nice to have = surface-1/text-muted
- Data source: `state.semantic_gaps`

**Card 2: Review insights**
- Title: ti-chart-bar icon + "Review insights (N reviews)"
- Sizing pill: ti-ruler-2 icon + direction + magnitude + citation count + confidence
- Metric row (3 small cards): comfort score, positive %, negative %
- Wear contexts as comma-separated text
- Data source: `state.review_insights`

**Card 3: Aesthetic tags**
- Title: ti-tags icon + "Aesthetic tags"
- Pill cloud: each tag shows label + confidence percentage in muted text
- Tags have surface-1 background with border
- Data source: `state.multimodal_tags`

### Footer actions
- Left button (outline): "Export JSON-LD" with ti-download icon → downloads the JSON-LD as .json file
- Right button (primary accent): "Proceed to review" with ti-shield-check icon → navigates to `/control/:runId`

### Data mapping
```
API response field          →  UI component
generated_schema.jsonld     →  JSON-LD viewport (left column)
semantic_gaps               →  Gaps card (right column, card 1)
review_insights             →  Review insights card (right column, card 2)
multimodal_tags             →  Tag cloud (right column, card 3)
```

---

## Screen 3: Control room (`/control/:runId`)

**Purpose:** Guardrail review, violation resolution, human approval.

### Layout
```
┌─────────────────────────────────────────────────┐
│  Status banner (PASSED green or FLAGGED red)     │
├─────────────────────────────────────────────────┤
│  Violation ledger (table)                        │
│  Line | Rule | Violation | Severity | Action     │
├─────────────────────────────────────────────────┤
│  Override editor (shows when "Fix" clicked)      │
│  ┌──────────────────┬──────────────────────┐    │
│  │ Original (red)   │ Corrected (green)    │    │
│  │ flagged text     │ editable textarea    │    │
│  └──────────────────┴──────────────────────┘    │
│  [Memory note: correction will be saved...]      │
├─────────────────────────────────────────────────┤
│  [pipeline time]      [Reject]  [Approve & pub] │
└─────────────────────────────────────────────────┘
```

### Status banner
- Two states:
  - FLAGGED: bg-danger background, ti-alert-circle icon, red text, "Flagged" badge with fill-danger
  - PASSED: bg-success background, ti-circle-check icon, green text, "Passed" badge with fill-success
- Shows count: "N violations detected" and "M critical, K moderate"
- Shows retry info: "Auto self-correct attempted, N violations remain"
- Data source: `state.guardrail_status`, `state.guardrail_violations`, `state.retry_count`

### Violation ledger
- Table with 5 columns: Line, Rule, Violation, Severity, Action
- Line: line number in the JSON-LD where violation occurs
- Rule: rule ID from legal compliance matrix (e.g. LC-002) in mono font
- Violation: description text
- Severity: pill badge (critical = red, moderate = amber)
- Action: "Fix" link with ti-edit icon → opens override editor for that violation
- Data source: `state.guardrail_violations` array

### Override editor
- Opens inline when user clicks "Fix" on a violation
- Dual-column diff view:
  - Left (red/danger tint): "Original (flagged)" — shows the flagged text, read-only
  - Right (green/success tint): "Corrected" — editable textarea for the merchandiser
- Memory note below (accent tint): "This correction will be saved to the preference store and applied to future {category} products"
- After editing, the violation row updates to show "Resolved" state

### Footer
- Left: pipeline timing info (ti-clock icon + "Run completed Xs ago · Pipeline took Xs")
- Right:
  - Reject button (outline, danger border): "Reject" with ti-x icon → POST /api/approve with decision="rejected"
  - Approve button (fill success): "Approve and publish" with ti-check icon → POST /api/approve with decision="approved" (or "override" if edits were made)

### Interactions
1. User reviews status banner
2. If flagged: clicks "Fix" on each violation → override editor opens
3. User types corrected text → violation resolves
4. When all violations resolved, status banner transitions from FLAGGED to PASSED (with 0.5 opacity until all fixed)
5. User clicks "Approve and publish"
6. API call: POST /api/approve/:runId with {decision, human_edits, user_id}
7. If human_edits present: corrections saved to preference store automatically
8. Success toast: "Schema approved and queued for storefront publish"

### Data flow on approval
```
User clicks "Approve and publish"
  → POST /api/approve/:runId
    → body: { decision: "override", human_edits: {...}, user_id: "merchandiser_01" }
  → Backend:
    1. Save to approvals table
    2. For each human_edit: save to preferences table (with node_type, category, embedding)
    3. Update enrichment_runs.status = "approved"
    4. Queue approved JSON-LD for storefront render
  → UI: success toast + redirect to /ingest for next product
```

---

## Design tokens summary (for React/Tailwind implementation)

| Token | Usage |
|-------|-------|
| `var(--surface-0)` | Code block backgrounds, input field backgrounds |
| `var(--surface-1)` | Card backgrounds, nav background, metric cards |
| `var(--surface-2)` | Active tab, override editor background |
| `var(--border)` | All borders (0.5px solid) |
| `var(--border-strong)` | Button borders on hover |
| `var(--text-primary)` | All primary text |
| `var(--text-secondary)` | Labels, supporting text |
| `var(--text-muted)` | Hints, line numbers, timestamps |
| `var(--bg-danger/success/warning/accent)` | Status banners, severity badges |
| `var(--fill-accent)` | Primary action buttons |
| `var(--fill-success)` | Approve button |
| `var(--fill-danger)` | Flagged status badge |
| `12px` | Card border-radius |
| `var(--radius)` (8px) | Button and input border-radius |
| `var(--font-mono)` | JSON-LD code, rule IDs |

## Icons used (Tabler outline)
```
ti-box, ti-upload, ti-columns, ti-shield-check, ti-refresh,
ti-code, ti-palette, ti-file-text, ti-message-dots, ti-sparkles,
ti-braces, ti-alert-triangle, ti-chart-bar, ti-tags, ti-ruler-2,
ti-download, ti-alert-circle, ti-circle-check, ti-list-check,
ti-edit, ti-brain, ti-clock, ti-x, ti-check, ti-info-circle
```
