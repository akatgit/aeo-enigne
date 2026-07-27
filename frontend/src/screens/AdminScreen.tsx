import { useState } from 'react'
import { clearPreferences, rebuildRag, resetDb } from '../api/client'
import { NavBar } from '../components/NavBar'

interface ActionState {
  isRunning: boolean
  error: string | null
  result: string | null
}

const IDLE: ActionState = { isRunning: false, error: null, result: null }

function formatCounts(counts: Record<string, number>): string {
  return Object.entries(counts)
    .map(([name, count]) => `${name}: ${count}`)
    .join(', ')
}

export function AdminScreen() {
  const [ragState, setRagState] = useState<ActionState>(IDLE)
  const [memoryState, setMemoryState] = useState<ActionState>(IDLE)
  const [dbState, setDbState] = useState<ActionState>(IDLE)

  async function handleRebuildRag() {
    setRagState({ isRunning: true, error: null, result: null })
    try {
      const res = await rebuildRag()
      setRagState({ isRunning: false, error: null, result: `Rebuilt — ${formatCounts(res.chunk_counts)}` })
    } catch (err) {
      setRagState({
        isRunning: false,
        error: err instanceof Error ? err.message : 'Failed to rebuild RAG corpus.',
        result: null,
      })
    }
  }

  async function handleClearPreferences() {
    if (
      !window.confirm(
        'This permanently deletes ALL accumulated merchandiser correction history used to ' +
          'ground future LLM prompts. It cannot be undone or regenerated. Continue?',
      )
    ) {
      return
    }
    setMemoryState({ isRunning: true, error: null, result: null })
    try {
      await clearPreferences()
      setMemoryState({ isRunning: false, error: null, result: 'Correction memory cleared.' })
    } catch (err) {
      setMemoryState({
        isRunning: false,
        error: err instanceof Error ? err.message : 'Failed to clear correction memory.',
        result: null,
      })
    }
  }

  async function handleResetDb() {
    if (
      !window.confirm(
        'This permanently deletes ALL products, enrichment runs, approvals, and batches. ' +
          'It cannot be undone. Continue?',
      )
    ) {
      return
    }
    setDbState({ isRunning: true, error: null, result: null })
    try {
      const res = await resetDb()
      setDbState({ isRunning: false, error: null, result: `Reset — deleted ${formatCounts(res.deleted_counts)}` })
    } catch (err) {
      setDbState({
        isRunning: false,
        error: err instanceof Error ? err.message : 'Failed to reset database.',
        result: null,
      })
    }
  }

  return (
    <>
      <NavBar />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-settings" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            Admin
          </span>
        </div>

        <div className="analytics-body">
          <div className="insight-card">
            <div className="card-title">
              <i className="ti ti-refresh" style={{ color: 'var(--teal)' }} />
              Rebuild RAG corpus
            </div>
            <div className="gap-text">
              Wipes and rebuilds the brand taxonomy, legal compliance, and approved schema
              collections from their source files in data/. Safe to run any time — nothing here
              is user-entered, everything is reconstructed fresh.
            </div>
            <div style={{ marginTop: 12 }}>
              <button className="btn-sync" onClick={handleRebuildRag} disabled={ragState.isRunning} type="button">
                <i className="ti ti-refresh" style={{ fontSize: 14 }} />
                {ragState.isRunning ? 'Rebuilding...' : 'Rebuild RAG corpus'}
              </button>
            </div>
            {ragState.result && <div className="success-note">{ragState.result}</div>}
            {ragState.error && <div className="error-note">{ragState.error}</div>}
          </div>

          <div className="insight-card">
            <div className="card-title">
              <i className="ti ti-brain" style={{ color: 'var(--danger)' }} />
              Clear correction memory
            </div>
            <div className="gap-text">
              Permanently deletes all accumulated merchandiser correction history. This is{' '}
              <strong>irreversible</strong> — corrections aren't derived from any file and can't
              be regenerated.
            </div>
            <div style={{ marginTop: 12 }}>
              <button
                className="btn-danger-o"
                onClick={handleClearPreferences}
                disabled={memoryState.isRunning}
                type="button"
              >
                <i className="ti ti-trash" style={{ fontSize: 14 }} />
                {memoryState.isRunning ? 'Clearing...' : 'Clear correction memory'}
              </button>
            </div>
            {memoryState.result && <div className="success-note">{memoryState.result}</div>}
            {memoryState.error && <div className="error-note">{memoryState.error}</div>}
          </div>

          <div className="insight-card">
            <div className="card-title">
              <i className="ti ti-database-x" style={{ color: 'var(--danger)' }} />
              Reset all database data
            </div>
            <div className="gap-text">
              Permanently deletes every product, enrichment run, approval, and batch. This is{' '}
              <strong>irreversible</strong> — for resetting a messy local dev database back to
              empty, not for production use.
            </div>
            <div style={{ marginTop: 12 }}>
              <button className="btn-danger-o" onClick={handleResetDb} disabled={dbState.isRunning} type="button">
                <i className="ti ti-trash" style={{ fontSize: 14 }} />
                {dbState.isRunning ? 'Resetting...' : 'Reset all database data'}
              </button>
            </div>
            {dbState.result && <div className="success-note">{dbState.result}</div>}
            {dbState.error && <div className="error-note">{dbState.error}</div>}
          </div>
        </div>
      </div>
    </>
  )
}
