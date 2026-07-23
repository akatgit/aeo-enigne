import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { fetchProductRuns } from '../api/client'
import { EMPTY_REVIEW_INSIGHTS } from '../api/defaults'
import type { ProductRunSummary, ProductRunsResponse } from '../api/types'
import { AestheticTagsCard } from '../components/AestheticTagsCard'
import { DeliveryOptions } from '../components/DeliveryOptions'
import { JsonLdViewer } from '../components/JsonLdViewer'
import { NavBar } from '../components/NavBar'
import { ReviewInsightsCard, sizingLabel } from '../components/ReviewInsightsCard'
import { SelfCorrectChangesCard } from '../components/SelfCorrectChangesCard'
import { SemanticGapsCard } from '../components/SemanticGapsCard'
import { ViolationTable } from '../components/ViolationTable'
import { formatAbsoluteTime } from '../utils/time'

type ExpandSection = 'jsonld' | 'insights' | 'violations' | 'corrections' | 'export'

// Color (run-badge-approved/rejected/pending) is computed separately from
// run.status directly at the call site — this only supplies the icon/label,
// since "processing" and "review" share the same amber treatment.
const STATUS_BADGE: Record<string, { icon: string; label: string }> = {
  approved: { icon: 'ti-circle-check', label: 'Approved' },
  rejected: { icon: 'ti-circle-x', label: 'Rejected' },
  review: { icon: 'ti-clock', label: 'Pending review' },
  processing: { icon: 'ti-loader-2 spin', label: 'Processing' },
}

export function HistoryDetailScreen() {
  const { productId } = useParams<{ productId: string }>()
  const navigate = useNavigate()
  const [data, setData] = useState<ProductRunsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!productId) return
    let cancelled = false
    setData(null)
    setError(null)
    fetchProductRuns(productId)
      .then((result) => {
        if (!cancelled) setData(result)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load this product’s history.')
      })
    return () => {
      cancelled = true
    }
  }, [productId])

  function handleEditReprocess() {
    if (!data) return
    navigate('/ingest', {
      state: {
        prefill: {
          product_id: data.product_id,
          brand: data.brand,
          category: data.category ?? '',
          raw_seo_meta: data.raw_inputs.raw_seo_meta ?? '',
          raw_design_copy: data.raw_inputs.raw_design_copy ?? '',
          raw_product_description: data.raw_inputs.raw_product_description ?? '',
          raw_reviews: data.raw_inputs.raw_reviews ?? '',
        },
      },
    })
  }

  return (
    <>
      <NavBar />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-history" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            {data ? data.product_name || data.product_id : 'History'}
          </span>
          {data && (
            <span className="product-badge">
              {data.category || 'uncategorized'} · {data.total_runs} run{data.total_runs === 1 ? '' : 's'}
            </span>
          )}
        </div>

        <div className="history-detail-body">
          {error && <div className="error-note">{error}</div>}
          {!data && !error && <div className="state-message">Loading run history…</div>}
          {data && data.runs.length === 0 && <div className="chart-empty">No runs for this product yet.</div>}

          {data &&
            data.runs.map((run, index) => (
              <RunCard
                key={run.run_id}
                run={run}
                runNumber={data.total_runs - index}
                productId={data.product_id}
                onEditReprocess={handleEditReprocess}
              />
            ))}
        </div>
      </div>
    </>
  )
}

function RunCard({
  run,
  runNumber,
  productId,
  onEditReprocess,
}: {
  run: ProductRunSummary
  runNumber: number
  productId: string
  onEditReprocess: () => void
}) {
  const [expanded, setExpanded] = useState<Set<ExpandSection>>(new Set())

  function toggle(section: ExpandSection) {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (next.has(section)) next.delete(section)
      else next.add(section)
      return next
    })
  }

  const isApproved = run.status === 'approved'
  const isRejected = run.status === 'rejected'
  const latestApproval = run.approvals[0] ?? null

  // The corrected version for an approved run, the draft-that-was-rejected
  // for everything else — approvals.approved_schema is only ever set when
  // the approval had edits (see api/main.py's POST /api/approve), so it
  // falls back to the run's own generated_schema.jsonld either way.
  const finalJsonld =
    (isApproved ? latestApproval?.approved_schema?.jsonld : undefined) ?? run.generated_schema?.jsonld ?? {}

  const propertiesMapped = run.generated_schema?.properties_mapped ?? 0
  const gapsFound = run.semantic_gaps?.length ?? 0
  const tagsCount = run.multimodal_tags?.length ?? 0
  const sizing = run.review_insights?.sizing_fit
  const positivePct = run.review_insights ? Math.round(run.review_insights.sentiment.positive * 100) : null
  const correctionsCount = latestApproval?.human_edits ? Object.keys(latestApproval.human_edits).length : 0

  const badge = STATUS_BADGE[run.status] ?? STATUS_BADGE.review

  return (
    <div className="run-card">
      <div className="run-card-header">
        <span className="run-card-title">
          Run #{runNumber} · {run.created_at ? formatAbsoluteTime(run.created_at) : 'unknown time'}
        </span>
        <span className={`run-card-badge ${isApproved ? 'run-badge-approved' : isRejected ? 'run-badge-rejected' : 'run-badge-pending'}`}>
          <i className={`ti ${badge.icon}`} style={{ fontSize: 12 }} />
          {badge.label}
          {latestApproval ? ` by ${latestApproval.approved_by}` : ''}
        </span>
      </div>

      {isRejected ? (
        <div className="run-card-line">
          <strong>Reason:</strong> “{latestApproval?.notes || 'No reason recorded.'}”
        </div>
      ) : (
        <>
          <div className="run-card-line">
            Guardrails: {run.guardrail_status === 'passed' ? 'Passed' : run.guardrail_status === 'failed' ? 'Failed' : 'Pending'}
            {run.retry_count > 0 ? ` (${run.retry_count} self-correct retr${run.retry_count === 1 ? 'y' : 'ies'} used)` : ''}
          </div>
          {correctionsCount > 0 && (
            <div className="run-card-line">
              Corrections: {correctionsCount} override{correctionsCount === 1 ? '' : 's'} applied
            </div>
          )}
          <div className="run-card-stats">
            {propertiesMapped} properties · {gapsFound} gap{gapsFound === 1 ? '' : 's'} found · {tagsCount} tag
            {tagsCount === 1 ? '' : 's'}
            {sizing ? ` · Sizing: ${sizingLabel(sizing.direction, sizing.magnitude)}` : ''}
            {positivePct !== null ? ` · Sentiment: ${positivePct}% positive` : ''}
          </div>
        </>
      )}

      <div className="run-card-actions">
        <button className="btn-sm btn-sm-outline" type="button" onClick={() => toggle('jsonld')}>
          <i className="ti ti-braces" style={{ fontSize: 12 }} /> View JSON-LD
        </button>
        <button className="btn-sm btn-sm-outline" type="button" onClick={() => toggle('insights')}>
          <i className="ti ti-chart-bar" style={{ fontSize: 12 }} /> View insights
        </button>
        <button className="btn-sm btn-sm-outline" type="button" onClick={() => toggle('violations')}>
          <i className="ti ti-list-check" style={{ fontSize: 12 }} /> View violations
        </button>
        {run.retry_count > 0 && (
          <button className="btn-sm btn-sm-outline" type="button" onClick={() => toggle('corrections')}>
            <i className="ti ti-sparkles" style={{ fontSize: 12 }} /> View self-correct changes
          </button>
        )}
        <button className="btn-sm btn-sm-outline" type="button" onClick={onEditReprocess}>
          <i className="ti ti-edit" style={{ fontSize: 12 }} /> Edit & reprocess
        </button>
        {isApproved && (
          <button className="btn-sm btn-sm-outline" type="button" onClick={() => toggle('export')}>
            <i className="ti ti-download" style={{ fontSize: 12 }} /> Export
          </button>
        )}
      </div>

      {expanded.has('jsonld') && (
        <div className="run-card-expand">
          <JsonLdViewer jsonld={finalJsonld as Record<string, unknown>} />
        </div>
      )}
      {expanded.has('insights') && (
        <div className="run-card-expand run-card-insights">
          <SemanticGapsCard gaps={run.semantic_gaps ?? []} />
          <ReviewInsightsCard insights={run.review_insights ?? EMPTY_REVIEW_INSIGHTS} />
          <AestheticTagsCard tags={run.multimodal_tags ?? []} />
        </div>
      )}
      {expanded.has('violations') && (
        <div className="run-card-expand">
          {run.retry_count > 0 && (run.pre_correct_violations?.length ?? 0) > 0 && (
            <div className="gap-text" style={{ marginBottom: 8 }}>
              {run.pre_correct_violations!.length} violation{run.pre_correct_violations!.length === 1 ? '' : 's'}{' '}
              found before self-correct — see "View self-correct changes" for what was fixed.
            </div>
          )}
          <ViolationTable violations={run.guardrail_violations} />
        </div>
      )}
      {expanded.has('corrections') && (
        <div className="run-card-expand">
          <SelfCorrectChangesCard changes={run.self_correct_changes ?? []} />
        </div>
      )}
      {expanded.has('export') && isApproved && (
        <div className="run-card-expand">
          <DeliveryOptions jsonld={finalJsonld as Record<string, unknown>} productId={productId} />
        </div>
      )}
    </div>
  )
}
