import { useState } from 'react'
import { BatchUploadForm } from '../components/BatchUploadForm'
import { NavBar } from '../components/NavBar'
import { ScrapeUrlForm } from '../components/ScrapeUrlForm'
import { SingleProductForm } from '../components/SingleProductForm'

type Tab = 'single' | 'batch' | 'scrape'

export function IngestionScreen() {
  const [tab, setTab] = useState<Tab>('single')

  return (
    <>
      <NavBar />
      <div className="screen">
        <div className="screen-header">
          <span className="screen-title">
            <i className="ti ti-upload" style={{ fontSize: 16, verticalAlign: '-2px', marginRight: 4 }} />
            Ingestion console
          </span>
        </div>

        <div className="subtab-bar">
          <button
            className={`subtab${tab === 'single' ? ' active' : ''}`}
            onClick={() => setTab('single')}
            type="button"
          >
            <i className="ti ti-file-text" /> Single product
          </button>
          <button
            className={`subtab${tab === 'batch' ? ' active' : ''}`}
            onClick={() => setTab('batch')}
            type="button"
          >
            <i className="ti ti-upload" /> Batch upload
          </button>
          <button
            className={`subtab${tab === 'scrape' ? ' active' : ''}`}
            onClick={() => setTab('scrape')}
            type="button"
          >
            <i className="ti ti-world" /> Scrape URL
          </button>
        </div>

        {tab === 'single' && <SingleProductForm />}
        {tab === 'batch' && <BatchUploadForm />}
        {tab === 'scrape' && <ScrapeUrlForm />}
      </div>
    </>
  )
}
