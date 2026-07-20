// Visualizes graph/timing.py's skill_time_seconds vs llm_time_seconds split
// for one batch item — the data point the whole batch feature exists to
// surface: skills are fast, the LLM call is the slow part.
export function TimingBar({ skillSeconds, llmSeconds }: { skillSeconds: number; llmSeconds: number }) {
  const total = skillSeconds + llmSeconds
  const skillPct = total > 0 ? (skillSeconds / total) * 100 : 100
  const llmPct = 100 - skillPct

  return (
    <div className="time-bar">
      <div className="time-bar-track">
        <div className="time-bar-skill" style={{ width: `${skillPct}%` }} />
        <div className="time-bar-llm" style={{ width: `${llmPct}%` }} />
      </div>
      <span className="time-bar-label">
        {skillSeconds.toFixed(2)}s skill / {llmSeconds.toFixed(2)}s LLM
      </span>
    </div>
  )
}
