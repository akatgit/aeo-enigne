import { useEffect, useState } from 'react'
import { ApiError, fetchRun } from '../api/client'
import type { RunResponse } from '../api/types'

export type RunState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; run: RunResponse }

export function useRun(runId: string | undefined): RunState {
  const [state, setState] = useState<RunState>({ status: 'loading' })

  useEffect(() => {
    if (!runId) {
      setState({ status: 'error', message: 'No run ID provided.' })
      return
    }

    let cancelled = false
    setState({ status: 'loading' })

    fetchRun(runId)
      .then((run) => {
        if (!cancelled) setState({ status: 'ready', run })
      })
      .catch((err: unknown) => {
        if (cancelled) return
        const message = err instanceof ApiError ? err.message : 'Failed to load this run.'
        setState({ status: 'error', message })
      })

    return () => {
      cancelled = true
    }
  }, [runId])

  return state
}
