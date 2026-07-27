"""
AEO Content Enrichment Engine — Skills package.

Each Skill class implements the deterministic preprocess() / build_llm_context() /
postprocess() pattern described in SYSTEM-PROMPT.md. Code handles parsing, counting,
and mapping; the LLM is only invoked for prose and genuinely ambiguous decisions.
"""
from .seo_migrator_skill import SEOMigratorSkill
from .review_synthesizer_skill import ReviewSynthesizerSkill
from .gap_finder_skill import GapFinderSkill
from .schema_synthesis_skill import SchemaSynthesisSkill
from .multimodal_tagger_skill import MultiModalTaggerSkill
from .scrape_url_skill import ScrapeUrlSkill
from .jsonld_diff_skill import JsonLdDiffSkill

__all__ = [
    "SEOMigratorSkill",
    "ReviewSynthesizerSkill",
    "GapFinderSkill",
    "SchemaSynthesisSkill",
    "MultiModalTaggerSkill",
    "ScrapeUrlSkill",
    "JsonLdDiffSkill",
]
