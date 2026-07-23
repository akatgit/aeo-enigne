import type { SelfCorrectChange } from '../api/types'

// Read-only diff view of what self_correct_node's one retry pass actually
// changed — reuses the same diff-row/diff-box/diff-label styling as
// ControlRoomScreen's OverrideEditor (the interactive, single-violation
// version of this same before/after pattern) and override-card/-header for
// the per-field wrapper, so a self-correct change reads as the same kind of
// thing a manual override does, just historical and non-editable. Shown by
// both Control Room (the run currently under review) and History (past
// runs) whenever retry_count > 0 — see each screen for the CTA that reveals
// this.
export function SelfCorrectChangesCard({ changes }: { changes: SelfCorrectChange[] }) {
  if (changes.length === 0) {
    return (
      <div className="gap-text">
        Self-correct ran but made no field-level text changes — it may have only resolved
        non-text/structural issues.
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {changes.map((change, index) => (
        <div className="override-card" key={index}>
          <div className="override-header">
            <i className="ti ti-sparkles" style={{ fontSize: 14 }} />
            <span className="viol-rule">{change.field_path}</span>
            {change.resolved_check_types.length > 0 && (
              <span style={{ color: 'var(--text-3)', fontWeight: 400 }}>
                resolved: {change.resolved_check_types.join(', ')}
              </span>
            )}
          </div>
          <div className="diff-row">
            <div className="diff-box diff-old">
              <div className="diff-label">Before (flagged)</div>
              {change.before || <em>(empty)</em>}
            </div>
            <div className="diff-box diff-new">
              <div className="diff-label">After (self-corrected)</div>
              {change.after || <em>(empty)</em>}
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}
