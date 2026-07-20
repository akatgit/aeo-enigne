import { useState, type ReactNode } from 'react'

interface ChartCardProps<Row extends object> {
  title: string
  icon: string
  wide?: boolean
  legend?: ReactNode
  columns: { key: keyof Row & string; label: string }[]
  rows: Row[]
  emptyMessage?: string
  children: ReactNode
}

// The accessibility twin every chart needs (dataviz skill: "no table view /
// color-only encoding on a continuous scale") — a plain HTML table of the
// exact data behind the chart, toggled in place of it. Also doubles as the
// "relief channel" a sub-3:1 contrast mark requires instead of relying on
// hover alone. Generic over the row shape so callers can pass their API
// types directly rather than reshaping into some generic record.
export function ChartCard<Row extends object>({
  title,
  icon,
  wide,
  legend,
  columns,
  rows,
  emptyMessage,
  children,
}: ChartCardProps<Row>) {
  const [showTable, setShowTable] = useState(false)
  const isEmpty = rows.length === 0

  return (
    <div className={`chart-card${wide ? ' wide' : ''}`}>
      <div className="chart-card-head">
        <div className="chart-card-title">
          <i className={`ti ${icon}`} />
          {title}
        </div>
        {!isEmpty && (
          <button className="chart-card-toggle" type="button" onClick={() => setShowTable((v) => !v)}>
            {showTable ? 'Chart view' : 'Table view'}
          </button>
        )}
      </div>

      {!isEmpty && legend}

      {isEmpty ? (
        <div className="chart-empty">{emptyMessage ?? 'No data yet.'}</div>
      ) : showTable ? (
        <table className="chart-table">
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key}>{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {columns.map((c) => (
                  <td key={c.key}>{row[c.key] as ReactNode}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        children
      )}
    </div>
  )
}
