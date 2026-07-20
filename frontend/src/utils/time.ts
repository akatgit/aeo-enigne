// "at [timestamp]" contexts (approval/rejection banners) want an absolute
// time, not "2 hours ago" — formatRelativeTime keeps decaying as the page
// sits open, which reads oddly next to "Approved by X at ...".
export function formatAbsoluteTime(isoString: string | null): string {
  if (!isoString) return 'an unknown time'
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) return 'an unknown time'
  return date.toLocaleString(undefined, {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  })
}

export function formatRelativeTime(isoString: string | null): string {
  if (!isoString) return 'unknown time'

  const then = new Date(isoString).getTime()
  if (Number.isNaN(then)) return 'unknown time'

  const diffSeconds = Math.round((Date.now() - then) / 1000)
  if (diffSeconds < 5) return 'just now'
  if (diffSeconds < 60) return `${diffSeconds}s ago`

  const diffMinutes = Math.round(diffSeconds / 60)
  if (diffMinutes < 60) return `${diffMinutes}m ago`

  const diffHours = Math.round(diffMinutes / 60)
  if (diffHours < 24) return `${diffHours}h ago`

  const diffDays = Math.round(diffHours / 24)
  return `${diffDays}d ago`
}
