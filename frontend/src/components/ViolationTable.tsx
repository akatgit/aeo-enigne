import type { GuardrailViolation } from '../api/types'

const SEVERITY_META: Record<string, { cls: string; label: string }> = {
  critical: { cls: 'sev-crit', label: 'critical' },
  moderate: { cls: 'sev-mod', label: 'moderate' },
  advisory: { cls: 'sev-nice', label: 'advisory' },
}

// Read-only — History's "View violations" expander shows what a past run's
// guardrail pass found, with no Fix/Fix-with-AI actions (those only make
// sense on the still-undecided run in Control Room).
export function ViolationTable({ violations }: { violations: GuardrailViolation[] }) {
  if (violations.length === 0) {
    return <div className="gap-text">No guardrail violations on this run.</div>
  }

  return (
    <table className="viol-table">
      <thead>
        <tr>
          <th>Field</th>
          <th>Check</th>
          <th>Violation</th>
          <th>Severity</th>
        </tr>
      </thead>
      <tbody>
        {violations.map((v, i) => {
          const meta = SEVERITY_META[v.severity] ?? SEVERITY_META.advisory
          return (
            <tr key={i}>
              <td>
                <span className="viol-rule">{v.field_path}</span>
              </td>
              <td>
                <span className="viol-rule">{v.check_type}</span>
              </td>
              <td>{v.description}</td>
              <td>
                <span className={`gap-sev ${meta.cls}`}>{meta.label}</span>
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
