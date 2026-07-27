import type {
  AnalyticsResponse,
  ApproveRequest,
  BatchCreateResponse,
  BatchProductInput,
  BatchResponse,
  ClearPreferencesResponse,
  JsonLdComparisonResponse,
  ProductListItem,
  ProductRunsResponse,
  RebuildRagResponse,
  ResetDbResponse,
  RerunRequest,
  RerunResponse,
  RunResponse,
  ScrapeUrlResponse,
  SuggestFixRequest,
  SuggestFixResponse,
} from './types'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

// FastAPI's `detail` is a plain string for HTTPException, but a list of
// {loc, msg, type} objects for a 422 pydantic validation error — stringify
// whichever shape shows up rather than rendering "[object Object]".
function extractDetail(body: unknown, fallback: string): string {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (typeof d === 'object' && d && 'msg' in d ? String((d as { msg: unknown }).msg) : String(d)))
      .join('; ')
  }
  return fallback
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  const body = await res.json().catch(() => null)
  return new ApiError(res.status, extractDetail(body, `Request failed with status ${res.status}`))
}

export async function fetchRun(runId: string): Promise<RunResponse> {
  const res = await fetch(`/api/run/${encodeURIComponent(runId)}`)
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchJsonLdComparison(runId: string): Promise<JsonLdComparisonResponse> {
  const res = await fetch(`/api/run/${encodeURIComponent(runId)}/jsonld-comparison`)
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function approveRun(runId: string, payload: ApproveRequest): Promise<RunResponse> {
  const res = await fetch(`/api/approve/${encodeURIComponent(runId)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function suggestFix(runId: string, payload: SuggestFixRequest): Promise<SuggestFixResponse> {
  const res = await fetch(`/api/run/${encodeURIComponent(runId)}/suggest-fix`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function rerunPipeline(runId: string, payload: RerunRequest): Promise<RerunResponse> {
  const res = await fetch(`/api/rerun/${encodeURIComponent(runId)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchApprovedSchema(productId: string): Promise<Record<string, unknown>> {
  const res = await fetch(`/api/schema/${encodeURIComponent(productId)}`)
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchProducts(): Promise<ProductListItem[]> {
  const res = await fetch('/api/products')
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchProductRuns(productId: string): Promise<ProductRunsResponse> {
  const res = await fetch(`/api/products/${encodeURIComponent(productId)}/runs`)
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function createBatch(products: BatchProductInput[]): Promise<BatchCreateResponse> {
  const res = await fetch('/api/batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ products }),
  })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchBatch(batchId: string): Promise<BatchResponse> {
  const res = await fetch(`/api/batch/${encodeURIComponent(batchId)}`)
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function scrapeUrl(url: string): Promise<ScrapeUrlResponse> {
  const res = await fetch('/api/scrape-url', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function fetchAnalytics(): Promise<AnalyticsResponse> {
  const res = await fetch('/api/analytics')
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function rebuildRag(): Promise<RebuildRagResponse> {
  const res = await fetch('/api/admin/rag/rebuild', { method: 'POST' })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function clearPreferences(): Promise<ClearPreferencesResponse> {
  const res = await fetch('/api/admin/rag/clear-preferences', { method: 'POST' })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}

export async function resetDb(): Promise<ResetDbResponse> {
  const res = await fetch('/api/admin/db/reset', { method: 'POST' })
  if (!res.ok) throw await parseErrorResponse(res)
  return res.json()
}
