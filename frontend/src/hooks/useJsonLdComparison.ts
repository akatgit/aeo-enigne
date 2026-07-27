import { useEffect, useState } from 'react'
import { ApiError, fetchJsonLdComparison } from '../api/client'
import type { JsonLdComparisonResponse } from '../api/types'

export type JsonLdComparisonState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; comparison: JsonLdComparisonResponse }

// Only call this when the run's existing_jsonld is known to be present
// (RunResponse.existing_jsonld !== null) — the endpoint 404s otherwise, and
// this hook has nothing useful to show for that case anyway (see
// WorkbenchScreen, which gates rendering the comparison section on that
// same field before this hook ever runs).
export function useJsonLdComparison(runId: string | undefined): JsonLdComparisonState {
  const [state, setState] = useState<JsonLdComparisonState>({ status: 'loading' })

  useEffect(() => {
    if (!runId) {
      setState({ status: 'error', message: 'No run ID provided.' })
      return
    }

    let cancelled = false
    setState({ status: 'loading' })

    fetchJsonLdComparison(runId)
      .then((comparison) => {
        if (!cancelled) setState({ status: 'ready', comparison })
      })
      .catch((err: unknown) => {
        if (cancelled) return
        const message = err instanceof ApiError ? err.message : 'Failed to load the JSON-LD comparison.'
        setState({ status: 'error', message })
      })

    return () => {
      cancelled = true
    }
  }, [runId])

  return state
}
