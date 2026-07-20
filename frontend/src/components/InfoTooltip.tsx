import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

const POPOVER_WIDTH = 280
const VIEWPORT_MARGIN = 12
const ESTIMATED_HEIGHT = 160 // rough — enough to decide "flip above" before the popover has actually rendered
const CLOSE_DELAY_MS = 150 // absorbs the trigger-to-popover gap so a hover crossing it doesn't flicker closed

interface Coords {
  left: number
  top?: number
  bottom?: number
}

function computeCoords(rect: DOMRect): Coords {
  let left = rect.left
  if (left + POPOVER_WIDTH + VIEWPORT_MARGIN > window.innerWidth) {
    left = Math.max(VIEWPORT_MARGIN, window.innerWidth - POPOVER_WIDTH - VIEWPORT_MARGIN)
  }

  const spaceBelow = window.innerHeight - rect.bottom
  if (spaceBelow < ESTIMATED_HEIGHT && rect.top > ESTIMATED_HEIGHT) {
    return { left, bottom: window.innerHeight - rect.top + 6 }
  }
  return { left, top: rect.bottom + 6 }
}

// Rendered through a portal into document.body, positioned via
// getBoundingClientRect + CSS position:fixed, rather than position:absolute
// inside the trigger — several parents (.screen, .wb-left/.wb-right) clip
// overflow for their own layout reasons, which was cutting the popover off
// instead of letting it float above everything. Hover opens it on desktop;
// tap (no mouseenter on touch) opens it via the button's own onClick.
// Leaving the trigger schedules a delayed close rather than closing
// immediately — the popover isn't a DOM descendant of the trigger anymore
// (it's portaled out), so without the delay, crossing the few px gap
// between icon and popover to read it registers as "left", closes it, and
// re-hovering the icon on the way reopens it — a rapid open/close flicker.
// The delay gives the pointer time to land on either element before the
// close actually happens; entering either cancels it.
export function InfoTooltip({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const [coords, setCoords] = useState<Coords>({ left: 0, top: 0 })
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const closeTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  function clearCloseTimer() {
    if (closeTimer.current) {
      clearTimeout(closeTimer.current)
      closeTimer.current = null
    }
  }

  function openNow() {
    clearCloseTimer()
    const rect = triggerRef.current?.getBoundingClientRect()
    if (rect) setCoords(computeCoords(rect))
    setOpen(true)
  }

  function closeSoon() {
    clearCloseTimer()
    closeTimer.current = setTimeout(() => setOpen(false), CLOSE_DELAY_MS)
  }

  function handleTriggerClick() {
    if (open) {
      clearCloseTimer()
      setOpen(false)
    } else {
      openNow()
    }
  }

  useEffect(() => {
    if (!open) return

    function handlePointerDown(e: PointerEvent) {
      const target = e.target as Node
      if (triggerRef.current?.contains(target) || popoverRef.current?.contains(target)) return
      clearCloseTimer()
      setOpen(false)
    }
    // Scrolling any ancestor (e.g. .wb-right's own overflow:auto) moves the
    // trigger without moving this fixed-position popover — close rather
    // than leave it visibly detached from the icon that opened it.
    function handleScroll() {
      clearCloseTimer()
      setOpen(false)
    }

    document.addEventListener('pointerdown', handlePointerDown)
    window.addEventListener('scroll', handleScroll, true)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      window.removeEventListener('scroll', handleScroll, true)
    }
  }, [open])

  useEffect(() => () => clearCloseTimer(), [])

  return (
    <span className="info-tooltip">
      <button
        ref={triggerRef}
        type="button"
        className="info-tooltip-trigger"
        onMouseEnter={openNow}
        onMouseLeave={closeSoon}
        onClick={handleTriggerClick}
        aria-label="More info"
        aria-expanded={open}
      >
        <i className="ti ti-info-circle" />
      </button>
      {open &&
        createPortal(
          <div
            ref={popoverRef}
            className="info-tooltip-popover"
            role="tooltip"
            style={{ left: coords.left, top: coords.top, bottom: coords.bottom }}
            onMouseEnter={clearCloseTimer}
            onMouseLeave={closeSoon}
          >
            {text}
          </div>,
          document.body,
        )}
    </span>
  )
}
