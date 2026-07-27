import type { CSSProperties } from 'react'
import { useJsonLdComparison } from '../hooks/useJsonLdComparison'
import { InfoTooltip } from './InfoTooltip'

const COMPARISON_TOOLTIP =
  "Compares this product's existing on-page JSON-LD (captured when it was scraped) against " +
  'the schema this engine generated, so you can see exactly what improved before approving. ' +
  'The property lists are a deterministic structural diff; only the one-line summary below them is AI-written.'

const TONE_STYLES: Record<'success' | 'accent' | 'muted' | 'warn', CSSProperties> = {
  success: { background: 'var(--success-bg)', color: 'var(--success-t)', borderColor: 'var(--success)' },
  accent: { background: 'var(--accent-bg)', color: 'var(--accent-t)', borderColor: 'var(--accent)' },
  muted: { background: 'var(--surface-dim)', color: 'var(--text-3)' },
  warn: { background: 'var(--warn-bg)', color: 'var(--warn-t)', borderColor: 'var(--warn)' },
}

function PropertyPillList({
  label,
  properties,
  tone,
}: {
  label: string
  properties: string[]
  tone: keyof typeof TONE_STYLES
}) {
  if (properties.length === 0) return null

  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ fontSize: 11, fontWeight: 500, color: 'var(--text-2)', marginBottom: 4 }}>
        {label} ({properties.length})
      </div>
      <div className="tag-cloud">
        {properties.map((name) => (
          <span className="tag-pill" style={TONE_STYLES[tone]} key={name}>
            {name}
          </span>
        ))}
      </div>
    </div>
  )
}

// Only rendered by WorkbenchScreen when run.existing_jsonld is non-null —
// this product was ingested via the "Scrape URL" tab, so there's something
// to compare against at all. has_comparison should always be true by the
// time this renders (the endpoint 404s otherwise, surfaced as the 'error'
// state below), but the check stays defensive rather than assumed.
export function JsonLdComparisonCard({ runId }: { runId: string }) {
  const state = useJsonLdComparison(runId)

  return (
    <div className="insight-card">
      <div className="card-title">
        <i className="ti ti-git-compare" style={{ color: 'var(--teal)' }} />
        Existing vs. generated JSON-LD
        <InfoTooltip text={COMPARISON_TOOLTIP} />
      </div>

      {state.status === 'loading' && <div className="gap-text">Comparing…</div>}
      {state.status === 'error' && <div className="error-note">{state.message}</div>}

      {state.status === 'ready' && state.comparison.has_comparison && (
        <>
          <div className="metric-row">
            <div className="metric">
              <div className="metric-val">{state.comparison.existing_property_count ?? 0}</div>
              <div className="metric-lbl">Existing properties</div>
            </div>
            <div className="metric">
              <div className="metric-val">{state.comparison.generated_property_count ?? 0}</div>
              <div className="metric-lbl">Generated properties</div>
            </div>
          </div>

          <PropertyPillList label="Added" properties={state.comparison.added_properties ?? []} tone="success" />
          <PropertyPillList label="Improved" properties={state.comparison.improved_properties ?? []} tone="accent" />
          <PropertyPillList label="Unchanged" properties={state.comparison.unchanged_properties ?? []} tone="muted" />
          <PropertyPillList
            label="Not carried over from existing"
            properties={state.comparison.not_carried_over_properties ?? []}
            tone="warn"
          />

          {state.comparison.explanation && (
            <div className="memory-note">
              <i className="ti ti-sparkles" />
              {state.comparison.explanation}
            </div>
          )}
        </>
      )}
    </div>
  )
}
