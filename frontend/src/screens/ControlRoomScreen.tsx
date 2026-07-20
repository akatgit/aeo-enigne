import { useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { approveRun, rerunPipeline, suggestFix } from '../api/client'
import type { ApprovalDecision, GuardrailViolation, RunResponse } from '../api/types'
import { DeliveryOptions } from '../components/DeliveryOptions'
import { InfoTooltip } from '../components/InfoTooltip'
import { JsonLdViewer } from '../components/JsonLdViewer'
import { NavBar } from '../components/NavBar'
import { useRun } from '../hooks/useRun'
import { getAtPath, stringifyValue } from '../utils/jsonPath'
import { formatAbsoluteTime, formatRelativeTime } from '../utils/time'

const SEVERITY_META: Record<string, { cls: string; label: string }> = {
  critical: { cls: 'sev-crit', label: 'critical' },
  moderate: { cls: 'sev-mod', label: 'moderate' },
  advisory: { cls: 'sev-nice', label: 'advisory' },
}

const FINAL_SCHEMA_TOOLTIP =
  'This is the corrected version with your fixes applied. Deploy it to your product page using the options below.'

// A violation is fixable only if its field_path actually resolves against
// the schema. That excludes "$" (whole-schema issues like jsonld_validation
// — no single field to diff), but real LLM-judge output (Pass 2,
// guardrails/llm_judge.py) also invents field_paths that don't match
// guardrails/deterministic.py's "$.foo[0].bar" convention at all — e.g.
// "additionalProperty[sizingGuidance]" (a property *name* used as a bracket
// key, not an array index). get_at_path (guardrails/deterministic.py) can't
// resolve those either, and api/main.py's POST /api/approve 400s on an edit
// whose field_path doesn't resolve — which would abort the *entire*
// approval, not just that one edit. Checking resolution here keeps an
// unfixable violation from ever reaching that request in the first place.
function isFixable(v: GuardrailViolation, jsonld: Record<string, unknown>): boolean {
  return v.field_path !== '$' && getAtPath(jsonld, v.field_path) !== undefined
}

// The final JSON-LD to show/deliver once a run is approved: the corrected
// version if the approval had edits (latest_approval.approved_schema),
// otherwise the run's own generated schema unchanged — same fallback
// db.get_latest_approved_schema() uses server-side, mirrored here since we
// already have the full run object and don't need a second fetch.
function finalJsonld(run: RunResponse): Record<string, unknown> {
  const approved = run.latest_approval?.approved_schema as { jsonld?: Record<string, unknown> } | null | undefined
  return (approved?.jsonld ?? run.generated_schema?.jsonld ?? {}) as Record<string, unknown>
}

export function ControlRoomScreen() {
  const { runId } = useParams<{ runId: string }>()
  const navigate = useNavigate()
  const state = useRun(runId)

  const [resolved, setResolved] = useState<Record<number, string>>({})
  const [openIndex, setOpenIndex] = useState<number | null>(null)
  const [draft, setDraft] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [aiLoading, setAiLoading] = useState(false)
  const [aiError, setAiError] = useState<string | null>(null)
  // Only one override editor is ever open at once (openIndex), but its AI
  // suggestion fetch is async — if the merchandiser cancels and opens a
  // *different* violation before the first request resolves, that stale
  // response must not overwrite the new editor's draft. openIndex itself
  // would be stale inside the async closure, so track it in a ref instead.
  const openIndexRef = useRef<number | null>(null)

  // useRun() only fetches once on mount — approveRun()/rerunPipeline() both
  // hand back the fully updated run in their response, so that's applied
  // here directly rather than re-fetching, letting Screen 3 transform IN
  // PLACE the instant a decision lands instead of on the next reload.
  const [runOverride, setRunOverride] = useState<RunResponse | null>(null)

  // Reject flow: clicking "Reject" opens this (no API call yet) — the
  // reason must be typed before either action button is enabled, and the
  // actual POST /api/approve (decision="rejected", notes=reason) only
  // fires when the merchandiser commits to one of those two actions.
  const [rejecting, setRejecting] = useState(false)
  const [reasonDraft, setReasonDraft] = useState('')
  const [rerunning, setRerunning] = useState(false)

  if (state.status === 'loading') {
    return (
      <div className="screen">
        <div className="state-message">Loading run…</div>
      </div>
    )
  }

  if (state.status === 'error') {
    return (
      <div className="screen">
        <div className="state-message error">
          <i className="ti ti-alert-circle" /> {state.message}
        </div>
      </div>
    )
  }

  const run = runOverride ?? state.run
  const violations = run.guardrail_violations ?? []
  const jsonld = run.generated_schema?.jsonld ?? {}
  const alreadyRejected = run.status === 'rejected'
  const alreadyApproved = run.status === 'approved'

  const resolvedCount = Object.keys(resolved).length
  const unresolvedCount = violations.length - resolvedCount
  const allResolved = violations.length > 0 && unresolvedCount === 0
  const passed = violations.length === 0 || allResolved
  const criticalCount = violations.filter((v) => v.severity === 'critical').length
  const moderateCount = violations.filter((v) => v.severity === 'moderate').length

  function openOverride(index: number) {
    const violation = violations[index]
    const original = resolved[index] ?? stringifyValue(getAtPath(jsonld, violation.field_path))
    setDraft(original)
    setAiError(null)
    setOpenIndex(index)
    openIndexRef.current = index
  }

  function cancelOverride() {
    setOpenIndex(null)
    openIndexRef.current = null
  }

  function applyFix() {
    if (openIndex === null || !draft.trim()) return
    setResolved((prev) => ({ ...prev, [openIndex]: draft }))
    setOpenIndex(null)
    openIndexRef.current = null
  }

  async function requestAiSuggestion(index: number) {
    const violation = violations[index]
    setAiLoading(true)
    setAiError(null)
    try {
      const res = await suggestFix(run.run_id, {
        field_path: violation.field_path,
        check_type: violation.check_type,
        description: violation.description,
      })
      if (openIndexRef.current !== index) return // editor moved on — discard this response
      if (res.suggested) {
        setDraft(res.suggested)
      } else {
        setAiError('AI suggestion unavailable right now — edit the text manually instead.')
      }
    } catch (err) {
      if (openIndexRef.current !== index) return
      setAiError(err instanceof Error ? err.message : 'Failed to get an AI suggestion.')
    } finally {
      if (openIndexRef.current === index) setAiLoading(false)
    }
  }

  function openOverrideWithAi(index: number) {
    openOverride(index)
    requestAiSuggestion(index)
  }

  async function submitApproval() {
    setSubmitting(true)
    setActionError(null)
    try {
      const edits = Object.entries(resolved).map(([indexStr, corrected]) => {
        const violation = violations[Number(indexStr)]
        return { field_path: violation.field_path, corrected, check_type: violation.check_type }
      })
      const decision: ApprovalDecision = edits.length > 0 ? 'override' : 'approved'
      const updated = await approveRun(run.run_id, { decision, user_id: 'merchandiser_01', edits })
      setRunOverride(updated)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to submit this decision.')
    } finally {
      setSubmitting(false)
    }
  }

  async function handleRejectAction(action: 'rerun' | 'startover') {
    setActionError(null)
    try {
      let current = run
      if (!alreadyRejected) {
        setSubmitting(true)
        current = await approveRun(run.run_id, {
          decision: 'rejected', user_id: 'merchandiser_01', edits: [], notes: reasonDraft,
        })
        setRunOverride(current)
        setSubmitting(false)
      }

      if (action === 'startover') {
        navigate('/ingest')
        return
      }

      setRerunning(true)
      const feedback = alreadyRejected ? current.latest_approval?.notes ?? '' : reasonDraft
      const result = await rerunPipeline(run.run_id, { feedback })
      navigate(`/workbench/${result.run_id}`)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to process this action.')
      setSubmitting(false)
      setRerunning(false)
    }
  }

  const reasonEditable = !alreadyRejected
  const reasonText = reasonEditable ? reasonDraft : run.latest_approval?.notes ?? ''
  const canProceedWithReject = reasonText.trim().length > 0

  return (
    <>
      <NavBar runId={run.status === 'review' || run.status === 'processing' ? run.run_id : undefined} />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-shield-check" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            Control room
          </span>
          {run.retry_count > 0 && (
            <span className="retry-badge">
              <i className="ti ti-refresh" style={{ fontSize: 12 }} /> Self-correct: {run.retry_count} retr
              {run.retry_count === 1 ? 'y' : 'ies'} used
            </span>
          )}
        </div>

        <div className="cr-body">
          {alreadyApproved ? (
            <ApprovedView run={run} onProcessNext={() => navigate('/ingest')} />
          ) : alreadyRejected || rejecting ? (
            <RejectedView
              run={run}
              reasonEditable={reasonEditable}
              reasonText={reasonText}
              onReasonChange={setReasonDraft}
              onRerun={() => handleRejectAction('rerun')}
              onStartOver={() => handleRejectAction('startover')}
              canProceed={canProceedWithReject}
              busy={submitting || rerunning}
              rerunning={rerunning}
            />
          ) : (
            <>
              <StatusBanner
                violations={violations}
                passed={passed}
                resolvedCount={resolvedCount}
                unresolvedCount={unresolvedCount}
                criticalCount={criticalCount}
                moderateCount={moderateCount}
                retryCount={run.retry_count}
              />

              <div>
                <div className="section-label">
                  <i className="ti ti-list-check" /> Violation ledger
                </div>
                {violations.length === 0 ? (
                  <div className="gap-text">No guardrail violations on this run.</div>
                ) : (
                  <table className="viol-table">
                    <thead>
                      <tr>
                        <th>Field</th>
                        <th>Check</th>
                        <th>Violation</th>
                        <th>Severity</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {violations.map((violation, index) => {
                        const meta = SEVERITY_META[violation.severity] ?? SEVERITY_META.advisory
                        const isResolved = index in resolved
                        return (
                          <tr key={index}>
                            <td>
                              <span className="viol-rule">{violation.field_path}</span>
                            </td>
                            <td>
                              <span className="viol-rule">{violation.check_type}</span>
                            </td>
                            <td>{violation.description}</td>
                            <td>
                              <span className={`gap-sev ${meta.cls}`}>{meta.label}</span>
                            </td>
                            <td>
                              {isResolved ? (
                                <span className="viol-resolved">
                                  <i className="ti ti-circle-check" style={{ fontSize: 13 }} /> Resolved
                                </span>
                              ) : isFixable(violation, jsonld) ? (
                                <div style={{ display: 'flex', gap: 10 }}>
                                  <button className="viol-fix" type="button" onClick={() => openOverride(index)}>
                                    <i className="ti ti-edit" style={{ fontSize: 13 }} /> Fix
                                  </button>
                                  <button className="viol-fix" type="button" onClick={() => openOverrideWithAi(index)}>
                                    <i className="ti ti-sparkles" style={{ fontSize: 13 }} /> Fix with AI
                                  </button>
                                </div>
                              ) : (
                                <span className="viol-unfixable">Not directly fixable</span>
                              )}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                )}
              </div>

              {openIndex !== null && (
                <OverrideEditor
                  violation={violations[openIndex]}
                  original={stringifyValue(getAtPath(jsonld, violations[openIndex].field_path))}
                  draft={draft}
                  category={run.category}
                  aiLoading={aiLoading}
                  aiError={aiError}
                  onDraftChange={setDraft}
                  onCancel={cancelOverride}
                  onApply={applyFix}
                  onSuggestAi={() => requestAiSuggestion(openIndex)}
                />
              )}
            </>
          )}

          {actionError && <div className="error-note">{actionError}</div>}
        </div>

        <div className="screen-footer">
          <div className="footer-left">
            <i className="ti ti-clock" style={{ fontSize: 14 }} />
            {run.created_at ? `Run completed ${formatRelativeTime(run.created_at)}` : 'Run time unavailable'}
          </div>
          {!alreadyApproved && !alreadyRejected && !rejecting && (
            <div className="footer-right">
              <button className="btn-danger-o" type="button" disabled={submitting} onClick={() => setRejecting(true)}>
                <i className="ti ti-x" style={{ fontSize: 14 }} /> Reject
              </button>
              <button className="btn-success" type="button" disabled={submitting} onClick={submitApproval}>
                <i className="ti ti-check" style={{ fontSize: 14 }} />
                {submitting ? 'Submitting...' : 'Approve and publish'}
              </button>
            </div>
          )}
        </div>
      </div>
    </>
  )
}

function StatusBanner({
  violations,
  passed,
  resolvedCount,
  unresolvedCount,
  criticalCount,
  moderateCount,
  retryCount,
}: {
  violations: GuardrailViolation[]
  passed: boolean
  resolvedCount: number
  unresolvedCount: number
  criticalCount: number
  moderateCount: number
  retryCount: number
}) {
  if (violations.length === 0) {
    return (
      <div className="status-banner passed">
        <i className="ti ti-circle-check status-icon" />
        <div className="status-info">
          <div className="status-title">All clear — no violations detected</div>
          <div className="status-sub">
            {retryCount > 0
              ? `Self-correct resolved every violation across ${retryCount} retr${retryCount === 1 ? 'y' : 'ies'}.`
              : 'Guardrails passed on the first automated pass.'}
          </div>
        </div>
        <span className="status-badge">Passed</span>
      </div>
    )
  }

  if (passed) {
    return (
      <div className="status-banner passed">
        <i className="ti ti-circle-check status-icon" />
        <div className="status-info">
          <div className="status-title">All clear — no violations remaining</div>
          <div className="status-sub">
            All {violations.length} violation{violations.length === 1 ? '' : 's'} resolved via manual override. Ready
            to approve.
          </div>
        </div>
        <span className="status-badge">Passed</span>
      </div>
    )
  }

  return (
    <div className="status-banner flagged">
      <i className="ti ti-alert-circle status-icon" />
      <div className="status-info">
        <div className="status-title">
          Guardrail flagged — {violations.length} violation{violations.length === 1 ? '' : 's'} detected
        </div>
        <div className="status-sub">
          {criticalCount} critical, {moderateCount} moderate
          {retryCount > 0 ? ` · Self-correct already retried ${retryCount}x` : ''}
          {resolvedCount > 0 ? ` · ${resolvedCount} resolved, ${unresolvedCount} remain` : ''}
        </div>
      </div>
      <span className="status-badge">Flagged</span>
    </div>
  )
}

function ApprovedView({ run, onProcessNext }: { run: RunResponse; onProcessNext: () => void }) {
  const approval = run.latest_approval
  const correctionsCount = approval?.human_edits ? Object.keys(approval.human_edits).length : 0
  const jsonld = finalJsonld(run)

  return (
    <>
      <div className="status-banner passed">
        <i className="ti ti-circle-check status-icon" />
        <div className="status-info">
          <div className="status-title">Schema approved and ready for deployment</div>
          <div className="status-sub">
            {approval
              ? `Approved by ${approval.approved_by} at ${formatAbsoluteTime(approval.created_at)}`
              : 'Approved'}
            {correctionsCount > 0
              ? ` · ${correctionsCount} correction${correctionsCount === 1 ? '' : 's'} applied`
              : ''}
          </div>
        </div>
        <span className="status-badge">Passed</span>
      </div>

      <div>
        <div className="code-head">
          <span className="code-label">
            <i className="ti ti-braces" style={{ fontSize: 14 }} /> Final approved schema (JSON-LD)
            <InfoTooltip text={FINAL_SCHEMA_TOOLTIP} />
          </span>
        </div>
        <JsonLdViewer jsonld={jsonld} />
      </div>

      <DeliveryOptions jsonld={jsonld} productId={run.product_id} />

      <div className="override-actions" style={{ justifyContent: 'flex-start', marginTop: 0 }}>
        <button className="btn-primary" type="button" onClick={onProcessNext}>
          <i className="ti ti-arrow-right" style={{ fontSize: 14 }} /> Process next product
        </button>
      </div>
    </>
  )
}

function RejectedView({
  run,
  reasonEditable,
  reasonText,
  onReasonChange,
  onRerun,
  onStartOver,
  canProceed,
  busy,
  rerunning,
}: {
  run: RunResponse
  reasonEditable: boolean
  reasonText: string
  onReasonChange: (value: string) => void
  onRerun: () => void
  onStartOver: () => void
  canProceed: boolean
  busy: boolean
  rerunning: boolean
}) {
  const approval = run.latest_approval

  return (
    <>
      <div className="status-banner flagged">
        <i className="ti ti-alert-circle status-icon" />
        <div className="status-info">
          <div className="status-title">Schema rejected</div>
          {!reasonEditable && approval && (
            <div className="status-sub">
              Rejected by {approval.approved_by} at {formatAbsoluteTime(approval.created_at)}
            </div>
          )}
        </div>
        <span className="status-badge">Flagged</span>
      </div>

      <div>
        <label className="section-label" htmlFor="reject-reason">
          <i className="ti ti-message-2" /> Why are you rejecting? (required)
        </label>
        <textarea
          id="reject-reason"
          rows={3}
          placeholder={
            'e.g., Description too generic, emphasize packability. Occasion tags are wrong — this is not an office jacket.'
          }
          value={reasonText}
          onChange={(e) => onReasonChange(e.target.value)}
          disabled={!reasonEditable}
        />
      </div>

      <div className="override-actions" style={{ justifyContent: 'flex-start', marginTop: 0 }}>
        <button className="btn-primary" type="button" onClick={onRerun} disabled={!canProceed || busy}>
          <i className={`ti ${rerunning ? 'ti-loader-2 spin' : 'ti-player-play'}`} style={{ fontSize: 14 }} />
          {rerunning ? 'Re-running pipeline...' : 'Re-run pipeline (same data)'}
        </button>
        <button className="btn-outline" type="button" onClick={onStartOver} disabled={!canProceed || busy}>
          <i className="ti ti-refresh" style={{ fontSize: 14 }} /> Start over (new data)
        </button>
      </div>
    </>
  )
}

function OverrideEditor({
  violation,
  original,
  draft,
  category,
  aiLoading,
  aiError,
  onDraftChange,
  onCancel,
  onApply,
  onSuggestAi,
}: {
  violation: GuardrailViolation
  original: string
  draft: string
  category: string | null
  aiLoading: boolean
  aiError: string | null
  onDraftChange: (value: string) => void
  onCancel: () => void
  onApply: () => void
  onSuggestAi: () => void
}) {
  // The "Corrected" box starts pre-filled with the flagged text as an
  // editable starting point — there's no LLM proposing a fix by default,
  // the merchandiser writes it (or clicks "Suggest with AI" below to have
  // POST /api/run/{run_id}/suggest-fix propose one, which still lands here
  // for review rather than applying itself). Applying it unedited would
  // mark a real violation "Resolved" without actually changing anything
  // (and api/main.py's POST /api/approve skips the preference-store write
  // for a no-op edit too), so Apply fix stays disabled until the text
  // diverges from the original — true whether the divergence came from
  // typing or from an applied AI suggestion.
  const unchanged = draft.trim() === original.trim()

  return (
    <div className="override-card">
      <div className="override-header">
        <i className="ti ti-edit" /> Override editor — {violation.field_path} ({violation.check_type})
      </div>
      <div className="diff-row">
        <div className="diff-box diff-old">
          <div className="diff-label">Original (flagged)</div>
          {original || <em>(empty)</em>}
        </div>
        <div className="diff-box diff-new">
          <div className="diff-label">Corrected — edit this to resolve the violation</div>
          <textarea value={draft} onChange={(e) => onDraftChange(e.target.value)} rows={3} disabled={aiLoading} />
        </div>
      </div>
      <div className="override-actions" style={{ justifyContent: 'flex-start', marginTop: 0, marginBottom: 10 }}>
        <button className="btn-sm btn-sm-outline" type="button" onClick={onSuggestAi} disabled={aiLoading}>
          <i className={`ti ${aiLoading ? 'ti-loader-2 spin' : 'ti-sparkles'}`} style={{ fontSize: 12 }} />
          {aiLoading ? 'Asking the AI...' : 'Suggest with AI'}
        </button>
      </div>
      {aiError && (
        <div className="gap-text" style={{ marginBottom: 10 }}>
          <i className="ti ti-alert-circle" style={{ fontSize: 12 }} /> {aiError}
        </div>
      )}
      {unchanged && !aiLoading && (
        <div className="gap-text">Edit the text above before applying — it's currently identical to the original.</div>
      )}
      <div className="memory-note">
        <i className="ti ti-brain" /> This correction will be saved to the preference store and applied to future{' '}
        {category || 'this category’s'} products.
      </div>
      <div className="override-actions">
        <button className="btn-sm btn-sm-outline" type="button" onClick={onCancel}>
          Cancel
        </button>
        <button
          className="btn-sm btn-sm-primary"
          type="button"
          onClick={onApply}
          disabled={!draft.trim() || unchanged || aiLoading}
        >
          <i className="ti ti-check" style={{ fontSize: 12 }} /> Apply fix
        </button>
      </div>
    </div>
  )
}
