"""
Scrape URL Skill — LLM-first raw-input extraction from a product page.

This is a PRE-FILL skill for the Ingestion Console's "Scrape URL" tab: given
the raw HTML of a merchant product page, it reconstructs the same raw fields
(product name, brand, SEO meta content, product description, visible
reviews) a merchandiser would otherwise type in by hand. It does not touch
the existing pipeline, nodes, or any other skill — its only output is the
raw ingestion inputs POST /api/scrape-url uses to create a draft Product row.

Every merchant site's HTML structure is different, so — same reasoning as
seo_migrator_skill.py — no fixed parsing rule generalizes across them. The
LLM does 100% of the actual field extraction. The one thing code can do
without any judgment call is pull out <script type="application/ld+json">
blocks already present on the page: that's a pure JSON parse of
already-delimited blocks, not an extraction decision, so it happens in
preprocess() and never touches the LLM. A page can have several such nodes,
nested in more than one shape — separate <script> tags, a single tag holding
a JSON array of nodes, or (very common — e.g. Yoast SEO on WordPress/
WooCommerce) a single tag holding one object with an "@graph" array of nodes
— _iter_jsonld_nodes() flattens all of these into individual nodes before
picking one, since which node is "Product" isn't reliable by position or
shape (confirmed on a real Marks & Spencer page where a BreadcrumbList node
is the only — and therefore first — one present).

raw_html here comes from api/scrape_fetch.py's Playwright render, not a raw
HTTP response — a fully rendered SPA page (Myntra/Flipkart/Amazon.in-style)
can run well past a megabyte of markup once every element's computed
classes/attributes are inlined, with the actual product content positioned
anywhere in the DOM (confirmed on the same Marks & Spencer page: the visible
description text sits about 1% of the way into the plain-text content, but
past the 1,000,000-character mark in the raw markup — nowhere close to fitting
in one LLM call if simply truncated from the start). So preprocess() uses
BeautifulSoup to reduce the page before truncating, not just slice off the
first N characters of the untouched response:
    - <head> is kept close to verbatim (title/meta tag VALUES live in
      attributes, e.g. <meta content="...">, so raw_seo_meta reconstruction
      needs the tags themselves, not just visible text).
    - <body> is reduced to plain visible text via get_text() after removing
      only <script>/<style>/<svg>/<noscript> and HTML comments — content an
      LLM never needs to read. <nav>/<header>/<footer> are deliberately NOT
      stripped: some sites' review-widget markup reuses those tags at the
      component level (a review card's own <footer>, not just the page's),
      so removing them site-wide risks deleting real review content, not
      just chrome — confirmed by testing both ways against a real page.
This shrinks a >1,000,000-character rendered page down to the tens of
thousands of characters of text a human would actually read, which is both
far more likely to fit within one call_llm() prompt AND far more likely to
actually contain the real product content, not just whatever happened to
survive a fixed character cutoff.

On top of that, _extract_targeted_sections() tries a cheaper, more focused
pass first: most e-commerce themes DO use conventional class/id naming for
the product-specific areas of a page (a "product-description"/"pdp" div, a
"review"/"rating" widget, a "spec"/"attribute" table) even though the
overall page LAYOUT varies completely from site to site — that's a genuine,
if imperfect, cross-site convention, unlike full-page structure. When it
finds enough (name + a meaningful amount of description/review/spec text),
that smaller, labeled bundle is sent instead of the full page text — same
LLM, same judgment call, just less irrelevant nav/cross-sell/footer text to
read. The known risk: a "you may also like" recommendation module can reuse
the exact same class names for a DIFFERENT product's blurb, so this is only
trusted when it clearly found real content, not merely non-empty content;
whenever it comes up short, _reduce_for_llm()'s full get_text() pass is the
fallback, exactly as before this existed.
"""
import json
import logging
from typing import Optional

from bs4 import BeautifulSoup, Comment

logger = logging.getLogger(__name__)

_NOISE_TAGS = ("script", "style", "svg", "noscript")

# Sized off plain, tag-stripped text (not raw markup) — a full product
# page's real readable content (description, specs, even a good number of
# written reviews) reliably fits well under this, while staying comfortably
# under common lower-tier LLM per-request token limits (e.g. 30,000 TPM on
# some accounts: ~4 chars/token, so 50,000 chars of body text plus a modest
# head + prompt overhead stays well clear of that ceiling in one call_llm()
# request).
_MAX_BODY_TEXT_CHARS = 50_000
_MAX_HEAD_HTML_CHARS = 8_000


def _iter_jsonld_nodes(parsed):
    """Yields every JSON-LD node (dict) from one parsed <script> payload,
    unwrapping the two nesting shapes real sites commonly use in addition to
    a single bare node: a top-level array of nodes
    (`[{"@type": "Product", ...}, {"@type": "BreadcrumbList", ...}]`), and a
    single object with an "@graph" array (`{"@context": ..., "@graph": [...]}`
    — how e.g. Yoast SEO on WordPress/WooCommerce emits it). Recurses so a
    @graph entry that's itself an array, or nested further, still unwraps;
    anything that's neither a list nor a dict (malformed data) yields
    nothing rather than raising."""
    if isinstance(parsed, list):
        for item in parsed:
            yield from _iter_jsonld_nodes(item)
    elif isinstance(parsed, dict):
        graph = parsed.get("@graph")
        if isinstance(graph, list):
            for item in graph:
                yield from _iter_jsonld_nodes(item)
        else:
            yield parsed


def _all_jsonld_blocks(soup: BeautifulSoup) -> list:
    """Every individual JSON-LD node across all <script
    type="application/ld+json"> blocks on the page, with array- and
    @graph-wrapped payloads flattened into their individual nodes (see
    _iter_jsonld_nodes) so _is_product_jsonld() below always sees a plain
    node dict, never a wrapper it would silently fail to recognize."""
    blocks = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            parsed = json.loads(tag.string or tag.get_text())
        except (json.JSONDecodeError, TypeError):
            continue
        blocks.extend(_iter_jsonld_nodes(parsed))
    return blocks


def _is_product_jsonld(block) -> bool:
    if not isinstance(block, dict):
        return False
    type_ = block.get("@type")
    return type_ == "Product" or (isinstance(type_, list) and "Product" in type_)


def _extract_existing_jsonld(soup: BeautifulSoup) -> Optional[dict]:
    """The Product-typed <script type="application/ld+json"> block if one
    exists, else the first parseable block, else None. See module docstring
    for why @type must be checked rather than just taking whichever block
    comes first in document order."""
    blocks = _all_jsonld_blocks(soup)
    for block in blocks:
        if _is_product_jsonld(block):
            return block
    return blocks[0] if blocks else None


# Generic attribute-CONTAINS CSS selectors (soupsieve, bundled with
# beautifulsoup4) for the product-specific areas of a page — not a
# per-site rule, but common convention across many e-commerce themes.
# Deliberately NOT included: bare abbreviations like "pdp"/"product-detail"
# ("product detail page") — confirmed on a real Marks & Spencer page to be
# reused as a naming prefix for BOTH cross-sell recommendation cards
# (`pdp-brand`, `pdp-link` — many small fragments) AND the page's own
# top-level content wrapper (`product-detail-page` — one element holding
# ~90% of the whole page's text), neither of which is the specific
# description content this selector is meant to isolate. Too vague a
# pattern to trust even with the noise filters in _claim_text below.
_DESCRIPTION_SELECTOR = '[class*="description"], [id*="description"]'
_REVIEW_SELECTOR = '[class*="review"], [class*="rating"], [class*="comment"]'
_SPEC_SELECTOR = 'table, dl, [class*="spec"], [class*="attribute"]'

# Low on purpose — this only gates whether the (always-correct, just
# bigger) full-body fallback gets skipped, so a false positive here just
# means a smaller-than-ideal but still real prompt, never wrong data
# reaching the LLM. See module docstring for the actual correctness risk
# (a recommendation module reusing the same class names).
_MIN_TARGETED_CHARS = 150


# A genuine description/review/spec block is a handful of substantial
# elements, not dozens of short ones — a selector matching a
# recommendation-carousel grid instead of real content looks exactly like
# the latter. Confirmed on a real Marks & Spencer page: `[class*="pdp"]`
# (since removed from _DESCRIPTION_SELECTOR below) matched 160 separate
# "brand name" / "product name" card fragments from a cross-sell carousel,
# each under 40 characters — comfortably over count, comfortably under
# length. Rejecting that shape outright (rather than trusting anything
# merely non-empty) is what lets the fallback take over instead of handing
# the LLM confidently wrong content.
_MAX_TARGETED_ELEMENTS = 20
_MIN_SUBSTANTIAL_ELEMENT_CHARS = 40

# A genuine description/review/spec section is a portion of a page, not
# most of it — a category whose combined text exceeds this fraction of the
# page's own full plain-text length has more likely matched a top-level
# content wrapper than a specific region. Only applied when the page is
# large enough (_MIN_PAGE_CHARS_FOR_FRACTION_GUARD) for that to be a
# meaningful signal at all — on a short/minimal page, a single genuine
# description can legitimately BE most of the page's total text (no
# surrounding nav/cross-sell/footer bulk to dilute the ratio), so applying
# this unconditionally rejects real, correct content on exactly the small
# pages that have the least noise to worry about in the first place.
# NOTE: this guard is a defense-in-depth for a large page matching an
# oversized wrapper somewhere else on some other site — it did NOT catch
# the Marks & Spencer `product-detail-page` case that motivated it (that
# match was ~24% of the page's text, under this threshold either way); that
# case was fixed by removing `[class*="product-detail"]` from
# _DESCRIPTION_SELECTOR outright, not by this ratio check.
_MAX_CATEGORY_FRACTION_OF_PAGE = 0.5
_MIN_PAGE_CHARS_FOR_FRACTION_GUARD = 3_000


def _claim_text(body, selector: str, full_page_chars: int) -> str:
    """Selects `selector`, keeps only the OUTERMOST matches (skips one whose
    ancestor is also in this selector's own results — e.g. a review-list div
    and its nested review-item divs both matching `[class*="review"]` would
    otherwise duplicate the item text). Two shapes get rejected as noise
    rather than trusted (see the constants above): implausibly many
    mostly-short fragments (a recommendation-carousel grid), or — only on a
    large enough page — one (or a few) implausibly large match relative to
    the whole page (a top-level wrapper, not a specific section). Otherwise
    captures each kept element's text, then EXTRACTS it from the tree either
    way — that last step is what keeps this cross-category-safe, not just
    within-category: _extract_targeted_sections calls this
    narrower-selector-first (reviews, then specs, then description last)
    specifically so a spec table nested inside a description div gets
    attributed to SPECIFICATIONS and is physically gone from the tree by
    the time the broader DESCRIPTION selector runs — without this, that
    same table's text would show up under both labels."""
    kept = []
    seen_ids: set = set()
    for el in body.select(selector):
        if any(id(anc) in seen_ids for anc in el.parents):
            continue
        seen_ids.add(id(el))
        kept.append(el)

    element_texts = [el.get_text(separator="\n", strip=True) for el in kept]

    is_noise = False
    if len(kept) > _MAX_TARGETED_ELEMENTS:
        substantial = sum(1 for text in element_texts if len(text) >= _MIN_SUBSTANTIAL_ELEMENT_CHARS)
        is_noise = substantial <= _MAX_TARGETED_ELEMENTS
    if not is_noise and full_page_chars >= _MIN_PAGE_CHARS_FOR_FRACTION_GUARD:
        combined_len = sum(len(text) for text in element_texts)
        is_noise = combined_len > _MAX_CATEGORY_FRACTION_OF_PAGE * full_page_chars

    for el in kept:
        el.extract()
    return "\n\n".join(text for text in element_texts if text) if not is_noise else ""


def _extract_targeted_sections(body, full_page_chars: int) -> dict:
    """Step 1 of the two-step reduction — see module docstring. Must run on
    a body already stripped of _NOISE_TAGS/comments (_reduce_for_llm does
    this before calling in), so a selector can't accidentally sweep up
    leftover <script>/<style> content nested inside a matched element.
    Mutates `body` (via _claim_text's extract() calls) — fine since nothing
    downstream needs this tree afterward. full_page_chars is the whole
    page's own full_body_text length, for _claim_text's oversized-match
    guard."""
    h1 = body.find("h1")
    name_text = h1.get_text(strip=True) if h1 else ""
    if h1:
        h1.extract()

    alt_texts: list = []
    for img in body.find_all("img"):
        alt = (img.get("alt") or "").strip()
        if alt and alt not in alt_texts:
            alt_texts.append(alt)

    # Narrower/more specific categories claim (and remove) their matches
    # before the broadest one (description) runs — see _claim_text.
    review_text = _claim_text(body, _REVIEW_SELECTOR, full_page_chars)
    spec_text = _claim_text(body, _SPEC_SELECTOR, full_page_chars)
    description_text = _claim_text(body, _DESCRIPTION_SELECTOR, full_page_chars)

    return {
        "name_text": name_text,
        "description_text": description_text,
        "review_text": review_text,
        "spec_text": spec_text,
        "alt_text": "\n".join(alt_texts),
    }


def _targeted_content_sufficient(sections: dict) -> bool:
    """Requires a name AND a non-trivial description SPECIFICALLY — not
    combined description+review+spec length. Confirmed as a real bug on a
    real Marks & Spencer page: with an empty description_text but a
    substantial spec_text (a size chart), a combined-length check trusted
    the targeted result anyway, and build_llm_context()'s own instruction
    to fold SPECIFICATIONS into raw_product_description when there's no
    DESCRIPTION section caused the size chart to come back AS the
    description — materially wrong, not just a smaller-than-ideal prompt.
    Anchoring sufficiency on description_text specifically means: if the
    real description wasn't found by the targeted pass, always fall back to
    the full page text (which does have it) rather than ever handing the
    LLM specs/reviews alone to build a description out of."""
    return bool(sections["name_text"]) and len(sections["description_text"]) >= _MIN_TARGETED_CHARS


def _assemble_targeted_text(sections: dict) -> str:
    labeled = [
        ("LIKELY PRODUCT NAME (from page's <h1>)", sections["name_text"]),
        ("DESCRIPTION", sections["description_text"]),
        ("SPECIFICATIONS", sections["spec_text"]),
        ("REVIEWS", sections["review_text"]),
        ("IMAGE ALT TEXT", sections["alt_text"]),
    ]
    return "\n\n".join(f"{label}:\n{text}" for label, text in labeled if text)


def _reduce_for_llm(soup: BeautifulSoup) -> tuple[str, str]:
    """(head_html, body_text) — see module docstring for why head keeps its
    markup while body goes through the targeted-sections pass first,
    falling back to the full get_text() reduction only if that came up
    short."""
    head_html = str(soup.head) if soup.head else ""

    body = soup.body or soup
    for tag in body.find_all(_NOISE_TAGS):
        tag.decompose()
    for comment in body.find_all(string=lambda t: isinstance(t, Comment)):
        comment.extract()

    # Computed BEFORE the targeted pass below: _extract_targeted_sections
    # mutates `body` (its _claim_text calls extract() matched elements so
    # narrower/broader categories don't duplicate each other — see that
    # function). If targeted extraction comes up short, this is the
    # fallback, and it must reflect the FULL page, not whatever's left in
    # the tree after targeted extraction already claimed pieces of it.
    full_body_text = body.get_text(separator="\n", strip=True)

    sections = _extract_targeted_sections(body, len(full_body_text))
    body_text = _assemble_targeted_text(sections) if _targeted_content_sufficient(sections) else full_body_text

    return head_html[:_MAX_HEAD_HTML_CHARS], body_text[:_MAX_BODY_TEXT_CHARS]


class ScrapeUrlSkill:
    """preprocess() does the things code can do without judgment: gate on
    whether there's any HTML at all, pull out an already-present Product
    JSON-LD block verbatim, and reduce the page to what an LLM actually
    needs to read (see module docstring). Everything else — product name,
    brand, SEO meta content, description, and visible reviews — is a
    genuine extraction/judgment call over arbitrary, per-merchant markup,
    so it's 100% the LLM's job in build_llm_context(). postprocess() never
    trusts the LLM output raw."""

    def preprocess(self, raw_html: str) -> dict:
        """Gate on whether there's anything to send the LLM. Empty HTML
        means the fetch produced nothing usable, not malformed input, so
        it's handled without a wasted LLM call."""
        if not raw_html or not raw_html.strip():
            return {"head_html": "", "body_text": "", "existing_jsonld": None, "needs_llm": False}

        soup = BeautifulSoup(raw_html, "html.parser")
        existing_jsonld = _extract_existing_jsonld(soup)
        head_html, body_text = _reduce_for_llm(soup)

        return {
            "head_html": head_html,
            "body_text": body_text,
            "existing_jsonld": existing_jsonld,
            "needs_llm": True,
        }

    def build_llm_context(self, preprocessed: dict) -> Optional[str]:
        if not preprocessed["needs_llm"]:
            return None

        prompt = f"""Extract raw product listing fields from this product page, for a
merchandiser's ingestion form — reconstruct the same plain-text fields they'd
paste in by hand, don't summarize or restructure them. The page content below
may include unrelated navigation, cross-sell, or footer text; ignore anything
that isn't about this one product.

- product_name: the product's title/name, cleaned of site/brand suffixes.
- brand: the manufacturer or store brand name, if present anywhere on the page.
- raw_seo_meta: the relevant SEO tags from the PAGE HEAD section below, AS
  LITERAL HTML MARKUP — not a summary, not a "label: value" list. Copy each
  tag's actual syntax, e.g.:
  <title>Alpine Trail Jacket - Waterproof Hiking Jacket</title>
  <meta name="description" content="Lightweight waterproof jacket for men.">
  <meta property="og:title" content="Alpine Trail Jacket">
  Include title, meta description, meta keywords, and Open Graph (og:*) tags
  that have real content; skip empty or irrelevant ones (viewport, charset,
  tracking ids).
- raw_product_description: the main product description / detail copy, from
  the PAGE BODY TEXT below.
- raw_reviews: any visible customer reviews in the PAGE BODY TEXT, concatenated
  as plain text, each on its own line with rating/author if shown. Empty
  string if none are visible on the page — most product pages have none.

Skip template placeholders (e.g. "{{PRODUCT_NAME}}", "Lorem ipsum") rather
than extracting them as real values. Omit (empty string) any field genuinely
not present rather than inventing one. If the page body text below is
already split into labeled sections (DESCRIPTION, SPECIFICATIONS, REVIEWS,
etc.), use those directly for the corresponding field, folding
SPECIFICATIONS into raw_product_description.

PAGE HEAD (title/meta tags):
{preprocessed['head_html']}

PAGE BODY TEXT (tags stripped):
{preprocessed['body_text']}

Respond with ONLY valid JSON:
{{"product_name": "string", "brand": "string", "raw_seo_meta": "string", "raw_product_description": "string", "raw_reviews": "string"}}"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        llm_output = llm_output if isinstance(llm_output, dict) else {}

        def _clean(key: str) -> str:
            value = llm_output.get(key)
            return value.strip() if isinstance(value, str) else ""

        return {
            "product_name": _clean("product_name"),
            "brand": _clean("brand"),
            "raw_seo_meta": _clean("raw_seo_meta"),
            "raw_product_description": _clean("raw_product_description"),
            "raw_reviews": _clean("raw_reviews"),
            "existing_jsonld": preprocessed.get("existing_jsonld"),
        }
