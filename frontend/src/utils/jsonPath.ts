// Mirrors guardrails/deterministic.py's get_at_path/_parse_field_path — reads
// the value a guardrail violation's field_path points at (e.g.
// "$.additionalProperty[0].value") out of the run's generated_schema.jsonld,
// purely to render the "Original (flagged)" side of the override editor. The
// actual edit is resolved server-side by the same Python logic; this copy
// only needs to be read-only and never needs to diverge from it.
const PATH_TOKEN = /([^.[\]]+)|\[(\d+)\]/g

export function getAtPath(root: unknown, fieldPath: string): unknown {
  const path = fieldPath.startsWith('$') ? fieldPath.slice(1) : fieldPath
  let node: unknown = root

  for (const match of path.matchAll(PATH_TOKEN)) {
    const [, key, index] = match
    const token: string | number = index !== undefined ? Number(index) : key
    if (node == null || typeof node !== 'object') return undefined
    node = (node as Record<string | number, unknown>)[token]
  }

  return node
}

export function stringifyValue(value: unknown): string {
  if (value === undefined) return ''
  if (typeof value === 'string') return value
  return JSON.stringify(value, null, 2)
}
