import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { GapTypeCount } from '../../api/types'
import { ChartCard } from './ChartCard'

function formatGapType(gapType: string): string {
  return gapType.replace(/_/g, ' ')
}

// One series (a count per gap type) -> one flat hue, sorted by magnitude —
// never a per-bar value ramp on these nominal categories (dataviz skill's
// anti-pattern: coloring bars by their own value double-encodes what the
// bar length already shows). Horizontal layout because gap-type labels
// ("durability_longevity") are long.
export function GapTypesBarChart({ data }: { data: GapTypeCount[] }) {
  const chartData = data.map((d) => ({ label: formatGapType(d.gap_type), count: d.count }))

  return (
    <ChartCard
      title="Most common gap types"
      icon="ti-alert-triangle"
      wide
      columns={[
        { key: 'label', label: 'Gap type' },
        { key: 'count', label: 'Occurrences' },
      ]}
      rows={chartData}
      emptyMessage="No gaps recorded yet."
    >
      <ResponsiveContainer width="100%" height={Math.max(chartData.length * 32, 120)}>
        <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 4 }}>
          <CartesianGrid horizontal={false} stroke="var(--border)" />
          <XAxis
            type="number"
            allowDecimals={false}
            tick={{ fontSize: 10, fill: 'var(--text-3)' }}
            axisLine={{ stroke: 'var(--border-s)' }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="label"
            width={140}
            tick={{ fontSize: 11, fill: 'var(--text-2)' }}
            axisLine={{ stroke: 'var(--border-s)' }}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: 'var(--surface-dim)' }}
            contentStyle={{ background: 'var(--surface)', border: '0.5px solid var(--border)', borderRadius: 8, fontSize: 12 }}
          />
          <Bar dataKey="count" fill="var(--accent)" radius={[0, 4, 4, 0]} maxBarSize={20} />
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
