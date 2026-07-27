import type { MultimodalTag } from '../api/types'
import { InfoTooltip } from './InfoTooltip'

const TAGS_TOOLTIP =
  'Style and aesthetic descriptors identified from your design copy and lookbook text. These help ' +
  'AI search engines match your product to style-based queries like "minimalist rain jacket" or ' +
  '"heritage-inspired sneaker." Percentage shows how confidently the tag matches your copy.'

export function AestheticTagsCard({ tags }: { tags: MultimodalTag[] }) {
  const isInferredFromDescription = tags.length > 0 && tags[0].source === 'inferred_from_description'
  const sourceLabel = isInferredFromDescription
    ? 'AI-inferred from product description'
    : 'AI-identified from design copy'

  return (
    <div className="insight-card">
      <div className="card-title">
        <i className="ti ti-tags" style={{ color: 'var(--purple)' }} />
        Aesthetic tags
        <InfoTooltip text={TAGS_TOOLTIP} />
        <span style={{ fontWeight: 400, color: 'var(--text-3)' }}> &middot; {sourceLabel}</span>
      </div>
      {tags.length === 0 ? (
        <div className="tag-cloud-empty">
          No aesthetic tags identified — needs design copy or a product description, and an LLM pass.
        </div>
      ) : (
        <div className="tag-cloud">
          {tags.map((tag) => (
            <span className="tag-pill" key={tag.label}>
              {tag.label} <span className="tag-conf">{Math.round(tag.confidence * 100)}%</span>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
