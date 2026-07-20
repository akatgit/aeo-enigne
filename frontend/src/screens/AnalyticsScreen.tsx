import { CorrectionsLineChart } from '../components/analytics/CorrectionsLineChart'
import { GapTypesBarChart } from '../components/analytics/GapTypesBarChart'
import { GuardrailPieChart } from '../components/analytics/GuardrailPieChart'
import { TimingComparisonChart } from '../components/analytics/TimingComparisonChart'
import { ViolationsStackedBarChart } from '../components/analytics/ViolationsStackedBarChart'
import { NavBar } from '../components/NavBar'
import { useAnalytics } from '../hooks/useAnalytics'

export function AnalyticsScreen() {
  const state = useAnalytics()

  return (
    <>
      <NavBar />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-chart-bar" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            Analytics
          </span>
        </div>

        {state.status === 'loading' && <div className="state-message">Loading analytics...</div>}

        {state.status === 'error' && (
          <div className="state-message error">
            <i className="ti ti-alert-circle" /> {state.message}
          </div>
        )}

        {state.status === 'ready' && (
          <div className="analytics-body">
            <div className="analytics-stat-row">
              <div className="metric">
                <div className="metric-val">{state.data.total_products_enriched}</div>
                <div className="metric-lbl">Total products enriched</div>
              </div>
            </div>

            <div className="analytics-grid">
              <GuardrailPieChart
                passed={state.data.guardrail_pass_fail.passed}
                failed={state.data.guardrail_pass_fail.failed}
              />
              <CorrectionsLineChart data={state.data.corrections_over_time} />
              <GapTypesBarChart data={state.data.most_common_gap_types} />
              <ViolationsStackedBarChart data={state.data.violations_by_date} />
              <TimingComparisonChart data={state.data.timing_by_product} />
            </div>
          </div>
        )}
      </div>
    </>
  )
}
