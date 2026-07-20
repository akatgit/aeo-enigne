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

export function SemanticGapsCard({ gaps }: { gaps: SemanticGap[] }) {
  return (
    <div className="insight-card">
      <div className="card-title">
        <i className="ti ti-alert-triangle" style={{ color: 'var(--warn)' }} />
        Semantic gaps <span style={{ fontWeight: 400, color: 'var(--text-3)' }}>({gaps.length} found)</span>
        <InfoTooltip text={GAPS_TOOLTIP} />
      </div>
      {gaps.length === 0 ? (
        <div className="gap-text">No gaps found — every conversational intent this pipeline checks is covered.</div>
      ) : (
        gaps.map((gap) => {
          const meta = SEVERITY_META[gap.severity]
          return (
            <div className="gap-item" key={gap.gap_type}>
              <span className={`gap-sev ${meta.cls}`}>{meta.label}</span>
              <span className="gap-text">{gap.description}</span>
            </div>
          )
        })
      )}
    </div>
  )
}
