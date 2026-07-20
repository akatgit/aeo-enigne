import { useState, type ChangeEvent } from 'react'
import { Link } from 'react-router-dom'
import { createBatch } from '../api/client'
import type { BatchProductInput } from '../api/types'
import { SAMPLE_BATCH } from '../data/sampleProducts'
import { useBatchPolling } from '../hooks/useBatchPolling'
import { TimingBar } from './TimingBar'

function parseProducts(jsonText: string): { products: BatchProductInput[] | null; error: string | null } {
  let parsed: unknown
  try {
    parsed = JSON.parse(jsonText)
  } catch {
    return { products: null, error: 'Could not parse JSON — check the syntax.' }
  }
  if (!Array.isArray(parsed) || parsed.length === 0) {
    return { products: null, error: 'Expected a non-empty JSON array of products.' }
  }
  for (const p of parsed) {
    if (typeof p !== 'object' || p === null || !('product_id' in p) || !('brand' in p)) {
      return { products: null, error: 'Every product needs at least product_id and brand.' }
    }
  }
  return { products: parsed as BatchProductInput[], error: null }
}

export function BatchUploadForm() {
  const [jsonText, setJsonText] = useState('')
  const [batchId, setBatchId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const { batch, error: pollError } = useBatchPolling(batchId)

  const isProcessing = batch?.status === 'processing'

  function loadSample() {
    setJsonText(JSON.stringify(SAMPLE_BATCH, null, 2))
  }

  function handleFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => setJsonText(String(reader.result ?? ''))
    reader.readAsText(file)
    e.target.value = ''
  }

  async function handleUpload() {
    setSubmitError(null)
    const { products, error } = parseProducts(jsonText)
    if (error || !products) {
      setSubmitError(error)
      return
    }
    try {
      const response = await createBatch(products)
      setBatchId(response.batch_id)
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Failed to start the batch.')
    }
  }

  const doneCount = batch ? batch.completed_products + batch.failed_products : 0
  const progressPct = batch && batch.total_products > 0 ? Math.round((doneCount / batch.total_products) * 100) : 0

  const timedItems = batch?.items.filter((i) => i.status === 'completed' && i.skill_time_seconds != null) ?? []
  const avgSkill = timedItems.length
    ? timedItems.reduce((sum, i) => sum + (i.skill_time_seconds ?? 0), 0) / timedItems.length
    : 0
  const avgLlm = timedItems.length
    ? timedItems.reduce((sum, i) => sum + (i.llm_time_seconds ?? 0), 0) / timedItems.length
    : 0
  const llmSharePct = avgSkill + avgLlm > 0 ? Math.round((avgLlm / (avgSkill + avgLlm)) * 100) : 0

  return (
    <div className="s1-body">
      <div className="input-card full">
        <div className="input-label">
          <i className="ti ti-upload" /> Batch product list (JSON)
        </div>
        <div className="batch-hint">
          Paste a JSON array of products (same fields as single-product ingestion), or upload a .json file.
        </div>
        <textarea
          rows={10}
          placeholder='[{"product_id": "...", "brand": "...", "raw_seo_meta": "...", ...}]'
          value={jsonText}
          onChange={(e) => setJsonText(e.target.value)}
          disabled={isProcessing}
        />
        <div className="batch-row">
          <div style={{ display: 'flex', gap: 8 }}>
            <button className="btn-sync" type="button" onClick={loadSample} disabled={isProcessing}>
              <i className="ti ti-refresh" style={{ fontSize: 14 }} /> Load sample batch
            </button>
            <label className="btn-sync" style={{ cursor: isProcessing ? 'not-allowed' : 'pointer' }}>
              <i className="ti ti-file-upload" style={{ fontSize: 14 }} /> Upload .json file
              <input
                type="file"
                accept="application/json"
                onChange={handleFileUpload}
                disabled={isProcessing}
                style={{ display: 'none' }}
              />
            </label>
          </div>
          <button className="btn-gen" type="button" onClick={handleUpload} disabled={isProcessing || !jsonText.trim()}>
            <i className="ti ti-sparkles" style={{ fontSize: 16 }} />
            {isProcessing ? 'Processing...' : 'Upload batch'}
          </button>
        </div>
      </div>

      {(submitError || pollError) && <div className="error-note">{submitError || pollError}</div>}

      {batch && (
        <>
          <div className="loading-bar" style={{ marginTop: 20 }}>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progressPct}%` }} />
            </div>
            <div className="loading-step">
              {isProcessing && <i className="ti ti-loader-2" style={{ fontSize: 14 }} />}
              <span>
                {doneCount} / {batch.total_products} products processed
                {batch.status === 'completed' && batch.failed_products > 0 && ` — ${batch.failed_products} failed`}
              </span>
            </div>
          </div>

          {timedItems.length > 0 && (
            <div className="batch-summary" style={{ marginTop: 16 }}>
              <div className="metric">
                <div className="metric-val">{avgSkill.toFixed(2)}s</div>
                <div className="metric-lbl">Avg skill time</div>
              </div>
              <div className="metric">
                <div className="metric-val">{avgLlm.toFixed(2)}s</div>
                <div className="metric-lbl">Avg LLM time</div>
              </div>
              <div className="metric">
                <div className="metric-val">{llmSharePct}%</div>
                <div className="metric-lbl">Time in LLM calls</div>
              </div>
            </div>
          )}

          <table className="batch-table" style={{ marginTop: 12 }}>
            <thead>
              <tr>
                <th>Product</th>
                <th>Status</th>
                <th>Skill vs LLM time</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {batch.items.map((item) => (
                <tr key={item.product_id}>
                  <td>{item.product_id}</td>
                  <td>
                    <span className={`batch-status ${item.status}`}>{item.status}</span>
                  </td>
                  <td>
                    {item.status === 'completed' && item.skill_time_seconds != null && item.llm_time_seconds != null ? (
                      <TimingBar skillSeconds={item.skill_time_seconds} llmSeconds={item.llm_time_seconds} />
                    ) : item.status === 'failed' ? (
                      <span className="batch-error">{item.error}</span>
                    ) : (
                      <span className="time-bar-label">pending</span>
                    )}
                  </td>
                  <td>
                    {item.status === 'completed' && item.run_id && (
                      <Link className="batch-view-link" to={`/workbench/${item.run_id}`}>
                        View <i className="ti ti-arrow-right" style={{ fontSize: 11 }} />
                      </Link>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}
