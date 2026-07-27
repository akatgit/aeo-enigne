import { Link, useLocation } from 'react-router-dom'

// Shell matching docs/AEO_UI_Prototype.html's <nav>, plus History, Analytics,
// and Admin tabs (not in the original 3-screen design spec) — all always
// enabled, since they're global views/actions independent of any one run,
// not tied to a specific pipeline execution. Ingest is always a real link now that
// the Ingestion Console exists. Workbench/Control room need a runId to
// link to; callers only pass one while the run is still undecided (status
// "review"/"processing") — once approved/rejected they pass undefined so
// both tabs render disabled again, per the nav rule "after approve,
// Workbench and Control Room disable" (History stays reachable regardless
// of pipeline state). Before any runId exists at all (i.e. on the
// Ingestion screen, no run started yet) they render disabled the same way,
// matching UI_DESIGN_SPEC.md's documented nav behavior ("Workbench
// disabled until pipeline completes, Control room disabled until
// workbench reviewed").
export function NavBar({ runId }: { runId?: string }) {
  const location = useLocation()
  const isActive = (path: string) => location.pathname.startsWith(path)

  return (
    <nav className="nav">
      <div className="nav-logo">
        <i className="ti ti-box" /> AEO engine
      </div>
      <div className="nav-tabs">
        <Link className={`nav-tab${isActive('/ingest') ? ' active' : ''}`} to="/ingest">
          <i className="ti ti-upload" /> Ingest
        </Link>
        {runId ? (
          <Link className={`nav-tab${isActive('/workbench') ? ' active' : ''}`} to={`/workbench/${runId}`}>
            <i className="ti ti-columns" /> Workbench
          </Link>
        ) : (
          <span className="nav-tab disabled">
            <i className="ti ti-columns" /> Workbench
          </span>
        )}
        {runId ? (
          <Link className={`nav-tab${isActive('/control') ? ' active' : ''}`} to={`/control/${runId}`}>
            <i className="ti ti-shield-check" /> Control room
          </Link>
        ) : (
          <span className="nav-tab disabled">
            <i className="ti ti-shield-check" /> Control room
          </span>
        )}
        <Link className={`nav-tab${isActive('/history') ? ' active' : ''}`} to="/history">
          <i className="ti ti-history" /> History
        </Link>
        <Link className={`nav-tab${isActive('/analytics') ? ' active' : ''}`} to="/analytics">
          <i className="ti ti-chart-bar" /> Analytics
        </Link>
        <Link className={`nav-tab${isActive('/admin') ? ' active' : ''}`} to="/admin">
          <i className="ti ti-settings" /> Admin
        </Link>
      </div>
      <div className="nav-user">
        <div className="avatar">MR</div> Merchandiser
      </div>
    </nav>
  )
}
