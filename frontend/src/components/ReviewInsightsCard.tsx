import type { ReviewInsights, SizingFit } from '../api/types'
import { InfoTooltip } from './InfoTooltip'

const INSIGHTS_TOOLTIP =
  'Factual metrics extracted from your customer reviews — not AI opinions. Sizing direction, ' +
  'sentiment split, and wear contexts are calculated by code from actual review text. Comfort ' +
  'score and guidance text are AI-assisted.'

export function sizingLabel(direction: SizingFit['direction'], magnitude: string): string {
  if (direction === 'runs_large') return `Runs ${magnitude} large`
  if (direction === 'runs_small') return `Runs ${magnitude} small`
  return 'True to size'
}

function confidenceLabel(confidence: SizingFit['confidence']): string {
  if (typeof confidence === 'string') return `${confidence} confidence`
  return confidence > 0 ? `${Math.round(confidence * 100)}% confidence` : 'no signal'
}

export function ReviewInsightsCard({ insights }: { insights: ReviewInsights }) {
  const { sizing_fit, sentiment, wear_contexts, comfort_score, sizing_guidance_text, total_reviews_analyzed } =
    insights
  const positivePct = Math.round(sentiment.positive * 100)
  const negativePct = Math.round(sentiment.negative * 100)

  return (
    <div className="insight-card">
      <div className="card-title">
        <i className="ti ti-chart-bar" style={{ color: 'var(--accent)' }} />
        Review insights{' '}
        <span style={{ fontWeight: 400, color: 'var(--text-3)' }}>({total_reviews_analyzed} reviews)</span>
        <InfoTooltip text={INSIGHTS_TOOLTIP} />
      </div>

      {/* Trust line: which pieces below came from deterministic code vs an
          LLM call — see task brief, "this builds trust". */}
      <div className="provenance-line">
        <b>Sizing &amp; metrics:</b> code-extracted from review text &middot; <b>Guidance text:</b>{' '}
        {sizing_guidance_text ? 'AI-generated' : 'not yet generated (no LLM available)'}
      </div>

      <div className="sizing-pill">
        <i className="ti ti-ruler-2" style={{ fontSize: 14 }} />
        {sizingLabel(sizing_fit.direction, sizing_fit.magnitude)} &middot; {sizing_fit.citation_count} citations
        &middot; {confidenceLabel(sizing_fit.confidence)}
      </div>

      {sizing_guidance_text && <div className="guidance-text">&ldquo;{sizing_guidance_text}&rdquo;</div>}

      <div className="metric-row">
        <div className="metric">
          {comfort_score > 0 && <span className="ai-badge">AI</span>}
          <div className="metric-val">{comfort_score > 0 ? comfort_score.toFixed(1) : '—'}</div>
          <div className="metric-lbl">Comfort</div>
        </div>
        <div className="metric">
          <div className="metric-val">{positivePct}%</div>
          <div className="metric-lbl">Positive</div>
        </div>
        <div className="metric">
          <div className="metric-val">{negativePct}%</div>
          <div className="metric-lbl">Negative</div>
        </div>
      </div>

      <div className="ctx-line">
        <strong>Wear contexts:</strong> {wear_contexts.length > 0 ? wear_contexts.join(', ') : 'none identified'}
      </div>
    </div>
  )
}
