import { Navigate, Route, Routes } from 'react-router-dom'
import { AdminScreen } from './screens/AdminScreen'
import { AnalyticsScreen } from './screens/AnalyticsScreen'
import { ControlRoomScreen } from './screens/ControlRoomScreen'
import { HistoryDetailScreen } from './screens/HistoryDetailScreen'
import { HistoryScreen } from './screens/HistoryScreen'
import { IngestionScreen } from './screens/IngestionScreen'
import { WorkbenchScreen } from './screens/WorkbenchScreen'

function App() {
  return (
    <div className="app">
      <Routes>
        <Route path="/" element={<Navigate to="/ingest" replace />} />
        <Route path="/ingest" element={<IngestionScreen />} />
        <Route path="/workbench/:runId" element={<WorkbenchScreen />} />
        <Route path="/control/:runId" element={<ControlRoomScreen />} />
        <Route path="/history" element={<HistoryScreen />} />
        <Route path="/history/:productId" element={<HistoryDetailScreen />} />
        <Route path="/analytics" element={<AnalyticsScreen />} />
        <Route path="/admin" element={<AdminScreen />} />
        <Route path="*" element={<div className="state-message">Not found.</div>} />
      </Routes>
    </div>
  )
}

export default App
