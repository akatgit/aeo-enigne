import { useEffect, useState } from 'react'
import { ApiError, fetchAnalytics } from '../api/client'
import type { AnalyticsResponse } from '../api/types'

type AnalyticsState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; data: AnalyticsResponse }

export function useAnalytics(): AnalyticsState {
  const [state, setState] = useState<AnalyticsState>({ status: 'loading' })

  useEffect(() => {
    let cancelled = false
    fetchAnalytics()
      .then((data) => {
        if (!cancelled) setState({ status: 'ready', data })
      })
      .catch((err: unknown) => {
        if (cancelled) return
        const message = err instanceof ApiError ? err.message : 'Failed to load analytics.'
        setState({ status: 'error', message })
      })
    return () => {
      cancelled = true
    }
  }, [])

  return state
}
