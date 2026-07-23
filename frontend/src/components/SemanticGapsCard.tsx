import type { GapSeverity, SemanticGap } from '../api/types'
import { InfoTooltip } from './InfoTooltip'

const SEVERITY_META: Record<GapSeverity, { cls: string; label: string }> = {
  critical: { cls: 'sev-crit', label: 'critical' },
  moderate: { cls: 'sev-mod', label: 'moderate' },
  nice_to_have: { cls: 'sev-nice', label: 'nice to have' },
}

const GAPS_TOOLTIP =
  'These are questions AI searchers might ask that your product data can’t answer yet. ' +
  'Critical gaps mean lost discoverability. Moderate gaps are improvement opportunities. ' +
  'These were identified by comparing your data against 10 common conversational search intents.'

// Mirrors schema_synthesis_skill.py's _gap_type_to_property() — used here
// only to LABEL a filled gap with the property name api/main.py's
// cross-reference already determined was added to the schema. The
// filled/unfilled decision itself is computed server-side (gap.filled),
// never recomputed here.
const GAP_TYPE_TO_PROPERTY: Record<string, string> = {
  care_instructions: 'careInstructions',
  body_type_fit: 'bodyTypeFit',
  styling_suggestions: 'stylingSuggestions',
  seasonal_relevance: 'seasonalRelevance',
  durability_longevity: 'durabilityInfo',
}

function GapRow({ gap }: { gap: SemanticGap }) {
  const meta = SEVERITY_META[gap.severity]
  return (
    <div className="gap-item">
      <span className={`gap-sev ${meta.cls}`}>{meta.label}</span>
      <span className="gap-text">{gap.description}</span>
    </div>
  )
}

function FilledGapRow({ gap }: { gap: SemanticGap }) {
  const propertyName = GAP_TYPE_TO_PROPERTY[gap.gap_type]
  return (
    <div className="gap-item gap-item-filled">
      <span className="gap-sev sev-filled">
        <i className="ti ti-check" style={{ fontSize: 10 }} /> fixed
      </span>
      <div>
        <span className="gap-text">{gap.description}</span>
        {propertyName && <div className="gap-filled-note">{propertyName} added to schema</div>}
      </div>
    </div>
  )
}

export function SemanticGapsCard({ gaps }: { gaps: SemanticGap[] }) {
  // The filled/unfilled distinction only exists when the backend actually
  // computed it — GET /api/run/{run_id} (Workbench) does, GET
  // /api/products/{id}/runs (History) doesn't. Falling back to the plain,
  // undifferentiated list (today's behavior) whenever that's not true
  // avoids ever showing a misleading "0 filled".
  const hasFilledInfo = gaps.length > 0 && gaps.every((g) => typeof g.filled === 'boolean')

  const unfilled = hasFilledInfo ? gaps.filter((g) => !g.filled) : gaps
  const filled = hasFilledInfo ? gaps.filter((g) => g.filled) : []

  const countLabel = hasFilledInfo
    ? `${unfilled.length} not fixed, ${filled.length} fixed`
    : `${gaps.length} found`

  return (
    <div className="insight-card">
      <div className="card-title">
        <i className="ti ti-alert-triangle" style={{ color: 'var(--warn)' }} />
        Semantic gaps <span style={{ fontWeight: 400, color: 'var(--text-3)' }}>({countLabel})</span>
        <InfoTooltip text={GAPS_TOOLTIP} />
      </div>
      {gaps.length === 0 ? (
        <div className="gap-text">No gaps found — every conversational intent this pipeline checks is covered.</div>
      ) : (
        <>
          {unfilled.map((gap) => (
            <GapRow gap={gap} key={gap.gap_type} />
          ))}
          {filled.length > 0 && (
            <>
              <div className="gap-divider">Fixed by AI</div>
              {filled.map((gap) => (
                <FilledGapRow gap={gap} key={gap.gap_type} />
              ))}
            </>
          )}
        </>
      )}
    </div>
  )
}
