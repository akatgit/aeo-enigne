import { useNavigate, useParams } from 'react-router-dom'
import { EMPTY_REVIEW_INSIGHTS } from '../api/defaults'
import { AestheticTagsCard } from '../components/AestheticTagsCard'
import { InfoTooltip } from '../components/InfoTooltip'
import { JsonLdComparisonCard } from '../components/JsonLdComparisonCard'
import { JsonLdViewer } from '../components/JsonLdViewer'
import { NavBar } from '../components/NavBar'
import { ReviewInsightsCard } from '../components/ReviewInsightsCard'
import { SemanticGapsCard } from '../components/SemanticGapsCard'
import { useRun } from '../hooks/useRun'
import { formatRelativeTime } from '../utils/time'

const SCHEMA_TOOLTIP =
  'This is the structured product data we recommend adding to your product page. ' +
  'AI search engines (ChatGPT, Perplexity, Google AI) read this to understand and ' +
  'recommend your product. Review it here — nothing is published until you approve.'

export function WorkbenchScreen() {
  const { runId } = useParams<{ runId: string }>()
  const navigate = useNavigate()
  const state = useRun(runId)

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

  const { run } = state
  const jsonld = run.generated_schema?.jsonld ?? {}
  const propertiesMapped = run.generated_schema?.properties_mapped ?? 0
  const schemaVersion = run.generated_schema?.schema_version ?? '1.0'

  function handleExport() {
    const blob = new Blob([JSON.stringify(jsonld, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${run.product_id || run.run_id}.jsonld.json`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <>
      <NavBar runId={run.status === 'review' || run.status === 'processing' ? run.run_id : undefined} />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-columns" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            Merchandiser workbench
          </span>
          <span className="product-badge">
            {run.product_id}
            {run.product_name ? ` · ${run.product_name}` : ''}
          </span>
        </div>

        <div className="wb-body">
          <div className="wb-left">
            <div className="code-head">
              <span className="code-label">
                <i className="ti ti-braces" style={{ fontSize: 14 }} /> Suggested schema (JSON-LD)
                <InfoTooltip text={SCHEMA_TOOLTIP} />
              </span>
              <span className="code-badge">
                v{schemaVersion} · {propertiesMapped} properties
              </span>
            </div>
            <JsonLdViewer jsonld={jsonld} />
          </div>

          <div className="wb-right">
            {run.existing_jsonld && <JsonLdComparisonCard runId={run.run_id} />}
            <SemanticGapsCard gaps={run.semantic_gaps ?? []} />
            <ReviewInsightsCard insights={run.review_insights ?? EMPTY_REVIEW_INSIGHTS} />
            <AestheticTagsCard tags={run.multimodal_tags ?? []} />
          </div>
        </div>

        <div className="screen-footer">
          <div className="footer-left">
            <i className="ti ti-clock" style={{ fontSize: 14 }} />
            {/* enrichment_runs.created_at is set once, by human_review_node,
                right after the pipeline finishes — completed_at is instead
                the human *approval* timestamp (see db/repository.py's
                save_enrichment_run/save_approval), which doesn't exist yet
                at the point a merchandiser is looking at this screen. */}
            {run.created_at ? `Pipeline completed ${formatRelativeTime(run.created_at)}` : 'Run time unavailable'}
          </div>
          <div className="footer-right">
            <button className="btn-outline" onClick={handleExport}>
              <i className="ti ti-download" style={{ fontSize: 14 }} /> Export JSON-LD
            </button>
            <button className="btn-primary" onClick={() => navigate(`/control/${run.run_id}`)}>
              <i className="ti ti-shield-check" style={{ fontSize: 14 }} /> Proceed to review
            </button>
          </div>
        </div>
      </div>
    </>
  )
}
