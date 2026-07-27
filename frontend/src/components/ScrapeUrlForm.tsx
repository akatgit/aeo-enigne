import { useState } from 'react'
import { scrapeUrl } from '../api/client'
import type { BatchProductInput } from '../api/types'
import { SingleProductForm } from './SingleProductForm'

// Fetch is a separate step from editing/submitting: once POST
// /api/scrape-url succeeds, this hands off entirely to SingleProductForm
// (via initialValues) for the actual editable fields + submit, so none of
// that form's logic is duplicated here. `key={scraped.product_id}` forces a
// fresh SingleProductForm if the merchandiser scrapes a second URL instead
// of reusing the first one's stale form state.
export function ScrapeUrlForm() {
  const [url, setUrl] = useState('')
  const [scraped, setScraped] = useState<BatchProductInput | null>(null)
  const [isFetching, setIsFetching] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)

  async function handleFetch() {
    setFetchError(null)
    if (!url.trim()) {
      setFetchError('Enter a product page URL.')
      return
    }
    setIsFetching(true)
    try {
      const result = await scrapeUrl(url.trim())
      setScraped(result)
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : 'Failed to fetch the page.')
    } finally {
      setIsFetching(false)
    }
  }

  if (scraped) {
    return <SingleProductForm key={scraped.product_id} initialValues={scraped} />
  }

  return (
    <div className="s1-body">
      <div className="search-row">
        <input
          type="text"
          placeholder="Product page URL (e.g. https://shop.example.com/products/alpine-jacket)"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
        />
        <button className="btn-sync" onClick={handleFetch} disabled={isFetching} type="button">
          <i className="ti ti-world" style={{ fontSize: 14 }} /> {isFetching ? 'Fetching...' : 'Fetch'}
        </button>
      </div>
      {fetchError && <div className="error-note">{fetchError}</div>}
    </div>
  )
}
