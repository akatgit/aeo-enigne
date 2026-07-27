import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { createBatch } from '../api/client'
import type { BatchProductInput } from '../api/types'
import { QUICK_SYNC_PRODUCT } from '../data/sampleProducts'
import { InfoTooltip } from './InfoTooltip'
import { useBatchPolling } from '../hooks/useBatchPolling'

const PIPELINE_TOOLTIP = `Your data flows through 4 processing stages:
1. SEO Migrator — extracts structured fields from meta tags
2. Review Synthesizer — calculates sizing, sentiment, and wear contexts from reviews
3. Multi-Modal Tagger — identifies style and aesthetic tags from design copy
4. Semantic Gap Finder — flags what's still missing for AI search discovery
Then a guardrail layer checks for PII, legal issues, and brand safety before review.`

const EMPTY_FORM: BatchProductInput = {
  product_id: '',
  brand: '',
  raw_seo_meta: '',
  raw_design_copy: '',
  raw_product_description: '',
  raw_reviews: '',
}

interface SingleProductFormProps {
  // Pre-fills the form from the Ingestion Console's "Scrape URL" tab
  // (ScrapeUrlForm renders this component directly, passing its fetch
  // result) — distinct from the router-state `prefill` below, which is how
  // History's "Edit & reprocess" pre-fills this same form via navigation.
  initialValues?: BatchProductInput
}

// A single product is submitted as a batch of one (POST /api/batch) rather
// than a separate /api/ingest endpoint — the batch API already does
// everything a single-product submission needs, and this keeps the backend
// surface to exactly the two endpoints this feature added.
export function SingleProductForm({ initialValues }: SingleProductFormProps = {}) {
  const location = useLocation()
  const prefill = (location.state as { prefill?: BatchProductInput } | null)?.prefill
  const [form, setForm] = useState<BatchProductInput>(initialValues ?? prefill ?? EMPTY_FORM)
  const [batchId, setBatchId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const navigate = useNavigate()
  const { batch, error: pollError } = useBatchPolling(batchId)

  // History's "Edit & reprocess" navigates here with router state carrying
  // the original run's inputs — apply it once, then clear the history state
  // entry so a later in-page navigation (or refresh) doesn't keep re-priming
  // the form over the merchandiser's own edits.
  useEffect(() => {
    if (prefill) {
      setForm(prefill)
      navigate(location.pathname, { replace: true, state: null })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const item = batch?.items[0]
  const isProcessing = batchId !== null && item?.status !== 'completed' && item?.status !== 'failed'

  useEffect(() => {
    if (item?.status === 'completed' && item.run_id) {
      navigate(`/workbench/${item.run_id}`)
    }
  }, [item?.status, item?.run_id, navigate])

  useEffect(() => {
    if (!isProcessing) return
    const start = Date.now()
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - start) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [isProcessing])

  function updateField(field: keyof BatchProductInput, value: string) {
    setForm((prev) => ({ ...prev, [field]: value }))
  }

  function loadSample() {
    setForm(QUICK_SYNC_PRODUCT)
  }

  async function handleGenerate() {
    setSubmitError(null)
    if (!form.product_id.trim() || !form.brand.trim()) {
      setSubmitError('Product ID and brand are required.')
      return
    }
    try {
      const response = await createBatch([form])
      setBatchId(response.batch_id)
      setElapsed(0)
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Failed to start the pipeline.')
    }
  }

  return (
    <div className="s1-body">
      <div className="search-row">
        <input
          type="text"
          placeholder="Product ID (e.g. ALP-JKT-001)"
          value={form.product_id}
          onChange={(e) => updateField('product_id', e.target.value)}
        />
        <input
          type="text"
          className="brand-input"
          placeholder="Brand"
          value={form.brand}
          onChange={(e) => updateField('brand', e.target.value)}
        />
        <button className="btn-sync" onClick={loadSample} type="button">
          <i className="ti ti-refresh" style={{ fontSize: 14 }} /> Quick sync
        </button>
      </div>

      <div className="input-grid">
        <div className="input-card">
          <div className="input-label">
            <i className="ti ti-code" /> HTML meta tags / SEO keywords
          </div>
          <div className="input-hint">Paste current title, meta description, OG tags</div>
          <textarea
            rows={4}
            placeholder='<title>...</title>&#10;<meta name="description" ...>'
            value={form.raw_seo_meta}
            onChange={(e) => updateField('raw_seo_meta', e.target.value)}
          />
          <span className="node-badge badge-teal">Feeds: SEO migrator</span>
        </div>
        <div className="input-card">
          <div className="input-label">
            <i className="ti ti-palette" /> Design copy / lookbook
          </div>
          <div className="input-hint">Paste creative briefs, campaign copy, mood notes</div>
          <textarea
            rows={4}
            placeholder="Campaign mood, styling notes, silhouette descriptions..."
            value={form.raw_design_copy ?? ''}
            onChange={(e) => updateField('raw_design_copy', e.target.value)}
          />
          <span className="node-badge badge-purple">Feeds: Multi-modal tagger</span>
        </div>
        <div className="input-card full">
          <div className="input-label">
            <i className="ti ti-file-text" /> Product description
          </div>
          <div className="input-hint">Original product description and image alt-text</div>
          <textarea
            rows={3}
            placeholder="The Alpine Trail Jacket is built for the elements..."
            value={form.raw_product_description}
            onChange={(e) => updateField('raw_product_description', e.target.value)}
          />
          <span className="node-badge badge-teal">Feeds: Gap finder + tagger</span>
        </div>
        <div className="input-card full">
          <div className="input-label">
            <i className="ti ti-message-dots" /> Customer review feed
          </div>
          <div className="input-hint">Paste raw reviews — all reviews, unfiltered</div>
          <textarea
            rows={4}
            placeholder="Review 1 (5 stars, verified): Been wearing this jacket..."
            value={form.raw_reviews ?? ''}
            onChange={(e) => updateField('raw_reviews', e.target.value)}
          />
          <span className="node-badge badge-teal">Feeds: Review synthesizer</span>
        </div>
      </div>

      <div className="gen-row">
        <div className="gen-hint">
          Pipeline: 4 nodes + guardrails
          <InfoTooltip text={PIPELINE_TOOLTIP} />, ~15-30s
        </div>
        <button className="btn-gen" onClick={handleGenerate} disabled={isProcessing} type="button">
          <i className="ti ti-sparkles" style={{ fontSize: 16 }} />
          {isProcessing ? 'Generating...' : 'Generate semantic blueprint'}
        </button>
      </div>

      {isProcessing && (
        <div className="loading-bar">
          <div className="progress-track">
            <div className="progress-fill" style={{ width: '60%' }} />
          </div>
          <div className="loading-step">
            <i className="ti ti-loader-2" style={{ fontSize: 14 }} />
            <span>
              Running pipeline for {form.product_id}... ({elapsed}s)
            </span>
          </div>
        </div>
      )}

      {item?.status === 'failed' && (
        <div className="error-note">
          <i className="ti ti-alert-circle" /> Pipeline failed: {item.error}
        </div>
      )}
      {(submitError || pollError) && <div className="error-note">{submitError || pollError}</div>}
    </div>
  )
}
