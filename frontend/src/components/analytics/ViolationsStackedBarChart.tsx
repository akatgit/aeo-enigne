import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ViolationsByDate } from '../../api/types'
import { ChartCard } from './ChartCard'

// Two series that genuinely co-occur per date -> a real stack, not two
// charts. --chart-skill/--chart-llm (validated pair, see index.css) keep
// the same code-vs-LLM color mapping as TimingComparisonChart and the
// Batch Upload tab's TimingBar — color follows the entity everywhere.
export function ViolationsStackedBarChart({ data }: { data: ViolationsByDate[] }) {
  return (
    <ChartCard
      title="Code-caught vs LLM-caught violations"
      icon="ti-list-check"
      wide
      columns={[
        { key: 'date', label: 'Date' },
        { key: 'code_caught', label: 'Code-caught' },
        { key: 'llm_caught', label: 'LLM-caught' },
      ]}
      rows={data}
      emptyMessage="No guardrail violations recorded yet — every run so far passed clean."
      legend={
        <div className="chart-legend">
          <span className="chart-legend-item">
            <span className="chart-legend-swatch" style={{ background: 'var(--chart-skill)' }} />
            Code-caught (Pass 1, deterministic)
          </span>
          <span className="chart-legend-item">
            <span className="chart-legend-swatch" style={{ background: 'var(--chart-llm)' }} />
            LLM-caught (Pass 2 judge)
          </span>
        </div>
      }
    >
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 8 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 10, fill: 'var(--text-3)' }}
            axisLine={{ stroke: 'var(--border-s)' }}
            tickLine={false}
          />
          <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: 'var(--text-3)' }} axisLine={false} tickLine={false} />
          <Tooltip
            cursor={{ fill: 'var(--surface-dim)' }}
            contentStyle={{ background: 'var(--surface)', border: '0.5px solid var(--border)', borderRadius: 8, fontSize: 12 }}
          />
          <Bar dataKey="code_caught" stackId="violations" fill="var(--chart-skill)" name="Code-caught" maxBarSize={32} />
          <Bar
            dataKey="llm_caught"
            stackId="violations"
            fill="var(--chart-llm)"
            name="LLM-caught"
            radius={[4, 4, 0, 0]}
            maxBarSize={32}
          />
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
