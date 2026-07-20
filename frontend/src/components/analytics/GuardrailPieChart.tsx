import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'
import { ChartCard } from './ChartCard'

// Pass/fail is a status (good/critical), not series identity — status
// tokens (--success/--danger), not categorical hues, per the dataviz
// skill's color-formula. A 2-slice pie is the requested form; direct
// percentage labels + a legend mitigate the form's usual "just use a stat
// tile" critique.
export function GuardrailPieChart({ passed, failed }: { passed: number; failed: number }) {
  const total = passed + failed
  const data = [
    { name: 'Passed', value: passed, color: 'var(--success)' },
    { name: 'Failed', value: failed, color: 'var(--danger)' },
  ]
  const pct = (value: number) => (total > 0 ? Math.round((value / total) * 100) : 0)

  return (
    <ChartCard
      title="Guardrail pass / fail rate"
      icon="ti-shield-check"
      columns={[
        { key: 'status', label: 'Status' },
        { key: 'count', label: 'Runs' },
        { key: 'share', label: 'Share' },
      ]}
      rows={data.map((d) => ({ status: d.name, count: d.value, share: `${pct(d.value)}%` }))}
      emptyMessage="No completed runs yet."
      legend={
        <div className="chart-legend">
          {data.map((d) => (
            <span className="chart-legend-item" key={d.name}>
              <span className="chart-legend-swatch" style={{ background: d.color }} />
              {d.name} ({pct(d.value)}%)
            </span>
          ))}
        </div>
      }
    >
      <ResponsiveContainer width="100%" height={220}>
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="name"
            outerRadius={80}
            // startAngle=90/endAngle=-270 (a full sweep that doesn't start
            // and end at the same coordinate) rather than the 0/360
            // default — when one slice is 100%, 0deg and 360deg are the
            // same point, so the SVG arc command Recharts emits collapses
            // to a zero-length path and the whole pie silently fails to
            // render. This is the standard workaround.
            startAngle={90}
            endAngle={-270}
            label={(props) => `${props.name ?? ''}: ${pct(Number(props.value ?? 0))}%`}
          >
            {data.map((d) => (
              <Cell key={d.name} fill={d.color} />
            ))}
          </Pie>
          <Tooltip
            contentStyle={{ background: 'var(--surface)', border: '0.5px solid var(--border)', borderRadius: 8, fontSize: 12 }}
            formatter={(value, name) => [`${value} run${Number(value) === 1 ? '' : 's'}`, name]}
          />
        </PieChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
