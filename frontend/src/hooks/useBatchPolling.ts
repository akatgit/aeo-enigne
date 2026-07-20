import { useEffect, useState } from 'react'
import { ApiError, fetchBatch } from '../api/client'
import type { BatchResponse } from '../api/types'

const POLL_INTERVAL_MS = 1500

export function useBatchPolling(batchId: string | null) {
  const [batch, setBatch] = useState<BatchResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setBatch(null)
    setError(null)
    if (!batchId) return

    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined

    async function poll() {
      try {
        const result = await fetchBatch(batchId as string)
        if (cancelled) return
        setBatch(result)
        if (result.status === 'processing') {
          timer = setTimeout(poll, POLL_INTERVAL_MS)
        }
      } catch (err) {
        if (cancelled) return
        setError(err instanceof ApiError ? err.message : 'Failed to load batch status.')
      }
    }

    poll()

    return () => {
      cancelled = true
      if (timer) clearTimeout(timer)
    }
  }, [batchId])

  return { batch, error }
}
