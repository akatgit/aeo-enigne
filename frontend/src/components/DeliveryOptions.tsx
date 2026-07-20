import { useState } from 'react'

// Shared by Control Room's approved-state view and History's per-run
// "Export" action (only shown for approved runs) — same 4 delivery options
// either way, just fed a different jsonld/productId.
export function DeliveryOptions({ jsonld, productId }: { jsonld: Record<string, unknown>; productId: string }) {
  const [showEndpoint, setShowEndpoint] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  const endpointPath = `/api/schema/${encodeURIComponent(productId)}`
  const endpointUrl = `${window.location.origin}${endpointPath}`

  function flashNotice(text: string) {
    setNotice(text)
    setTimeout(() => setNotice(null), 2000)
  }

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text)
      flashNotice(`${label} copied!`)
    } catch {
      flashNotice(`Could not copy ${label.toLowerCase()} — copy it manually.`)
    }
  }

  function handleCopyJsonLd() {
    copyText(JSON.stringify(jsonld, null, 2), 'JSON-LD')
  }

  function handleCopyGtm() {
    const snippet = `<script type="application/ld+json">\n${JSON.stringify(jsonld, null, 2)}\n</script>`
    copyText(snippet, 'GTM snippet')
  }

  function handleDownload() {
    const blob = new Blob([JSON.stringify(jsonld, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${productId}_schema.json`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="delivery-options">
      <div className="section-label">
        <i className="ti ti-rocket" /> Deploy to your product page
      </div>
      <div className="delivery-row">
        <button className="btn-outline" type="button" onClick={handleCopyJsonLd}>
          <i className="ti ti-copy" style={{ fontSize: 14 }} /> Copy JSON-LD
        </button>
        <button className="btn-outline" type="button" onClick={handleCopyGtm}>
          <i className="ti ti-code" style={{ fontSize: 14 }} /> Copy GTM Snippet
        </button>
        <button className="btn-outline" type="button" onClick={() => setShowEndpoint((v) => !v)}>
          <i className="ti ti-api" style={{ fontSize: 14 }} /> API Endpoint
        </button>
        <button className="btn-outline" type="button" onClick={handleDownload}>
          <i className="ti ti-download" style={{ fontSize: 14 }} /> Download .json
        </button>
      </div>
      {showEndpoint && (
        <div className="endpoint-row">
          <input type="text" readOnly value={endpointUrl} onFocus={(e) => e.target.select()} />
          <button className="btn-sm btn-sm-outline" type="button" onClick={() => copyText(endpointUrl, 'Endpoint URL')}>
            <i className="ti ti-copy" style={{ fontSize: 12 }} /> Copy
          </button>
        </div>
      )}
      {notice && (
        <div className="toast">
          <i className="ti ti-circle-check" style={{ fontSize: 16 }} /> {notice}
        </div>
      )}
    </div>
  )
}
