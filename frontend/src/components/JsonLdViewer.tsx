import { useMemo } from 'react'

interface JsonLdViewerProps {
  jsonld: Record<string, unknown>
}

interface Token {
  text: string
  cls?: 'jk' | 'jv'
}

const STRING_RE = /"(?:[^"\\]|\\.)*"/g

/** A quoted string immediately followed by ":" is a JSON key; every other
 * quoted string is a value. Structural characters (braces, brackets, commas,
 * numbers, booleans, null) are left unstyled — var(--text) already covers
 * "brackets/structural" per UI_DESIGN_SPEC.md's syntax color mapping. */
function tokenizeLine(line: string): Token[] {
  const tokens: Token[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null
  STRING_RE.lastIndex = 0

  while ((match = STRING_RE.exec(line))) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index) })
    }
    const after = line.slice(STRING_RE.lastIndex).trimStart()
    tokens.push({ text: match[0], cls: after.startsWith(':') ? 'jk' : 'jv' })
    lastIndex = STRING_RE.lastIndex
  }
  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex) })
  }
  return tokens
}

export function JsonLdViewer({ jsonld }: JsonLdViewerProps) {
  const lines = useMemo(() => JSON.stringify(jsonld, null, 2).split('\n'), [jsonld])

  return (
    <div className="code-block">
      {lines.map((line, i) => (
        <div key={i}>
          <span className="ln">{i + 1}</span>
          {tokenizeLine(line).map((tok, j) =>
            tok.cls ? (
              <span key={j} className={tok.cls}>
                {tok.text}
              </span>
            ) : (
              tok.text
            ),
          )}
        </div>
      ))}
    </div>
  )
}
