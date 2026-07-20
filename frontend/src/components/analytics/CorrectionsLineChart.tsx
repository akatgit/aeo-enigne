import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { CorrectionCountByDate } from '../../api/types'
import { ChartCard } from './ChartCard'

// Single series -> one hue (accent), no legend box — the title already
// names what's plotted.
export function CorrectionsLineChart({ data }: { data: CorrectionCountByDate[] }) {
  return (
    <ChartCard
      title="Memory corrections over time"
      icon="ti-brain"
      columns={[
        { key: 'date', label: 'Date' },
        { key: 'count', label: 'Corrections saved' },
      ]}
      rows={data}
      emptyMessage="No corrections saved yet — approve with an override in Control room to start building memory."
    >
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 8, right: 16, left: -8, bottom: 8 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 10, fill: 'var(--text-3)' }}
            axisLine={{ stroke: 'var(--border-s)' }}
            tickLine={false}
          />
          <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: 'var(--text-3)' }} axisLine={false} tickLine={false} />
          <Tooltip
            contentStyle={{ background: 'var(--surface)', border: '0.5px solid var(--border)', borderRadius: 8, fontSize: 12 }}
          />
          <Line
            type="monotone"
            dataKey="count"
            stroke="var(--accent)"
            strokeWidth={2}
            dot={{ r: 4, fill: 'var(--accent)', stroke: 'var(--surface)', strokeWidth: 2 }}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
