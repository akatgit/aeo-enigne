import type { ReviewInsights } from './types'

// The exact shape ReviewSynthesizerSkill.postprocess() produces when
// preprocess() got no reviews at all (skills/review_synthesizer_skill.py's
// empty-input branch, llm_output=None) — see
// tests/test_nodes.py::TestNullInputsDoNotCrash for the same values. Used
// as a fallback so the Review insights card always renders one of its 3
// always-present slots, instead of the card vanishing when a run has no
// review_insights yet.
export const EMPTY_REVIEW_INSIGHTS: ReviewInsights = {
  sizing_fit: { direction: 'true_to_size', magnitude: '0.5 sizes', citation_count: 0, confidence: 0.0 },
  comfort_score: 0,
  durability_mentions: 0,
  wear_contexts: [],
  weather_mentions: [],
  sentiment: { positive: 0, neutral: 0, negative: 0 },
  key_praise_themes: [],
  key_concern_themes: [],
  total_reviews_analyzed: 0,
  average_rating: 0,
  flagged_review_claims: [],
}
