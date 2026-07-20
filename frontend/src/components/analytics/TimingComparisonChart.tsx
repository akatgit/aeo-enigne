import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { TimingByProduct } from '../../api/types'
import { ChartCard } from './ChartCard'

// Grouped (not stacked) bars per product — a direct magnitude comparison
// of the two times side by side is the "efficiency" story, whereas the
// violations chart's stack tells a composition story. Same --chart-skill/
// --chart-llm pair as ViolationsStackedBarChart and TimingBar.
export function TimingComparisonChart({ data }: { data: TimingByProduct[] }) {
  const rows = data.map((d) => ({
    product_id: d.product_id,
    skill_time_seconds: Number(d.skill_time_seconds.toFixed(2)),
    llm_time_seconds: Number(d.llm_time_seconds.toFixed(2)),
  }))

  return (
    <ChartCard
      title="Skill processing time vs LLM time"
      icon="ti-clock"
      wide
      columns={[
        { key: 'product_id', label: 'Product' },
        { key: 'skill_time_seconds', label: 'Skill (s)' },
        { key: 'llm_time_seconds', label: 'LLM (s)' },
      ]}
      rows={rows}
      emptyMessage="No timed pipeline runs yet — run a batch in the Ingestion Console to see this."
      legend={
        <div className="chart-legend">
          <span className="chart-legend-item">
            <span className="chart-legend-swatch" style={{ background: 'var(--chart-skill)' }} />
            Skill processing (deterministic, free)
          </span>
          <span className="chart-legend-item">
            <span className="chart-legend-swatch" style={{ background: 'var(--chart-llm)' }} />
            LLM calls
          </span>
        </div>
      }
    >
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={rows} margin={{ top: 8, right: 8, left: -8, bottom: 8 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis
            dataKey="product_id"
            tick={{ fontSize: 10, fill: 'var(--text-3)' }}
            axisLine={{ stroke: 'var(--border-s)' }}
            tickLine={false}
          />
          <YAxis
            unit="s"
            tick={{ fontSize: 10, fill: 'var(--text-3)' }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: 'var(--surface-dim)' }}
            contentStyle={{ background: 'var(--surface)', border: '0.5px solid var(--border)', borderRadius: 8, fontSize: 12 }}
            formatter={(value) => `${value}s`}
          />
          <Bar dataKey="skill_time_seconds" fill="var(--chart-skill)" name="Skill time" radius={[4, 4, 0, 0]} maxBarSize={18} />
          <Bar dataKey="llm_time_seconds" fill="var(--chart-llm)" name="LLM time" radius={[4, 4, 0, 0]} maxBarSize={18} />
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
