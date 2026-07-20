import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { fetchProducts } from '../api/client'
import type { ProductListItem } from '../api/types'
import { NavBar } from '../components/NavBar'
import { formatRelativeTime } from '../utils/time'

type StatusFilter = 'all' | 'approved' | 'rejected' | 'pending'

const STATUS_META: Record<string, { cls: string; icon: string; label: string }> = {
  approved: { cls: 'batch-status completed', icon: 'ti-circle-check', label: 'Approved' },
  rejected: { cls: 'batch-status failed', icon: 'ti-circle-x', label: 'Rejected' },
  review: { cls: 'batch-status pending', icon: 'ti-clock', label: 'Pending review' },
  processing: { cls: 'batch-status processing', icon: 'ti-loader-2 spin', label: 'Processing' },
  no_runs: { cls: 'batch-status pending', icon: 'ti-minus', label: 'No runs yet' },
}

// "review"/"processing" both count as the Pending filter bucket — the
// Products List filter row only has 4 options (All/Approved/Rejected/
// Pending), but the badge itself still distinguishes the two states
// visually (see STATUS_META).
function matchesFilter(status: string, filter: StatusFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'pending') return status === 'review' || status === 'processing'
  return status === filter
}

export function HistoryScreen() {
  const navigate = useNavigate()
  const [products, setProducts] = useState<ProductListItem[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState<StatusFilter>('all')

  useEffect(() => {
    let cancelled = false
    fetchProducts()
      .then((result) => {
        if (!cancelled) setProducts(result)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load product history.')
      })
    return () => {
      cancelled = true
    }
  }, [])

  const filtered = (products ?? []).filter((p) => {
    const matchesSearch =
      !search.trim() ||
      p.product_id.toLowerCase().includes(search.toLowerCase()) ||
      p.product_name.toLowerCase().includes(search.toLowerCase())
    return matchesSearch && matchesFilter(p.latest_status, filter)
  })

  return (
    <>
      <NavBar />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-history" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            History
          </span>
        </div>

        <div className="history-body">
          <div className="history-filter-row">
            <input
              type="text"
              placeholder="Search by product ID or name"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ flex: 1 }}
            />
            <div className="subtab-bar" style={{ margin: 0 }}>
              {(['all', 'approved', 'rejected', 'pending'] as StatusFilter[]).map((f) => (
                <button
                  key={f}
                  type="button"
                  className={`subtab${filter === f ? ' active' : ''}`}
                  onClick={() => setFilter(f)}
                >
                  {f === 'all' ? 'All' : f[0].toUpperCase() + f.slice(1)}
                </button>
              ))}
            </div>
          </div>

          {error && <div className="error-note">{error}</div>}

          {!products && !error && <div className="state-message">Loading history…</div>}

          {products && filtered.length === 0 && (
            <div className="chart-empty">
              {products.length === 0 ? 'No products ingested yet.' : 'No products match this search/filter.'}
            </div>
          )}

          {products && filtered.length > 0 && (
            <table className="batch-table">
              <thead>
                <tr>
                  <th>Product ID</th>
                  <th>Product Name</th>
                  <th>Category</th>
                  <th>Runs</th>
                  <th>Last Run</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((p) => {
                  const meta = STATUS_META[p.latest_status] ?? STATUS_META.no_runs
                  return (
                    <tr
                      key={p.product_id}
                      className="history-row"
                      onClick={() => navigate(`/history/${encodeURIComponent(p.product_id)}`)}
                    >
                      <td>
                        <span className="viol-rule">{p.product_id}</span>
                      </td>
                      <td>{p.product_name || <em style={{ color: 'var(--text-3)' }}>Untitled</em>}</td>
                      <td>{p.category || '—'}</td>
                      <td>{p.run_count}</td>
                      <td>{p.last_run_at ? formatRelativeTime(p.last_run_at) : '—'}</td>
                      <td>
                        <span className={meta.cls}>
                          <i className={`ti ${meta.icon}`} style={{ fontSize: 11, marginRight: 3 }} />
                          {meta.label}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </>
  )
}
