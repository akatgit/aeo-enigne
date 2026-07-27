"""
Outbound page fetch for the Ingestion Console's "Scrape URL" tab.

Storefronts split roughly into two camps: server-rendered pages (most
Shopify-style stores), where a plain HTTP GET already returns the full
product markup, and SPA storefronts (Myntra, Flipkart, Amazon.in), where
the initial HTML response is a near-empty shell and everything — product
details, structured data, and especially reviews — is injected by
client-side JS after load, some of it only once the page is scrolled (review
widgets on Myntra/Flipkart lazy-load that way). A plain requests.get() sees
none of that on an SPA, so this renders every page in a real headless
browser first, and only falls back to a plain HTTP fetch if the browser
render itself fails (Chromium not installed, navigation timeout/DNS
failure, a site actively blocking automated browsers) — a page that needs
no JS at all still renders fine through Playwright, so trying the heavier
path unconditionally (rather than only for detected SPAs) keeps this single
codepath instead of needing per-site heuristics.

Waiting for Playwright's "networkidle" load state is NOT safe to depend on
by itself: several real storefronts (Myntra confirmed) keep a persistent
background connection open (analytics beacons, websockets, chat widgets)
that never lets the network go fully idle, so a goto(wait_until="networkidle")
call there always times out even though the product content has long since
rendered. _fetch_with_playwright() treats that timeout as informational, not
fatal — it navigates with the (fast, reliable) "domcontentloaded" condition,
then gives networkidle a bounded, best-effort window on top of that.
"""
import logging

import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT_SECONDS = 10
_NAV_TIMEOUT_MS = 15_000
_NETWORK_IDLE_TIMEOUT_MS = 10_000
_USER_AGENT = "Mozilla/5.0 (compatible; AEOContentEngine/1.0)"

# Scroll in viewport-height increments (not one instant jump to the bottom)
# with a short pause between each — closer to how a site that gates
# lazy-loaded content on scroll POSITION (Myntra/Flipkart-style review
# widgets), not just an IntersectionObserver, expects a real user to trigger
# it. Capped at _MAX_SCROLL_STEPS so a very tall page can't blow out the
# request's overall time budget.
_SCROLL_STEP_PAUSE_MS = 300
_MAX_SCROLL_STEPS = 15
_SCROLL_SETTLE_MS = 4_000

_SCROLL_SCRIPT = f"""async () => {{
    const step = window.innerHeight;
    const height = document.body.scrollHeight;
    let steps = 0;
    for (let y = 0; y < height && steps < {_MAX_SCROLL_STEPS}; y += step, steps++) {{
        window.scrollTo(0, y);
        await new Promise((resolve) => setTimeout(resolve, {_SCROLL_STEP_PAUSE_MS}));
    }}
    window.scrollTo(0, document.body.scrollHeight);
}}"""


def _fetch_with_playwright(url: str) -> str:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(user_agent=_USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=_NAV_TIMEOUT_MS)
            try:
                page.wait_for_load_state("networkidle", timeout=_NETWORK_IDLE_TIMEOUT_MS)
            except PlaywrightTimeoutError:
                logger.info(
                    "networkidle wait timed out for url=%s (site likely keeps a persistent "
                    "background connection open); continuing with whatever has rendered.", url,
                )

            page.evaluate(_SCROLL_SCRIPT)
            page.wait_for_timeout(_SCROLL_SETTLE_MS)
            return page.content()
        finally:
            browser.close()


def _fetch_with_requests(url: str) -> str:
    response = requests.get(url, timeout=_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    return response.text


def fetch_html(url: str) -> str:
    """The rendered HTML for `url` — Playwright first, falling back to a
    plain HTTP GET if the browser render fails for any reason (Chromium
    missing, goto() itself timing out/DNS failure, a site blocking
    automated browsers outright). Raises requests.RequestException (from
    the fallback) if BOTH fail; the caller maps that to a 400, same as when
    this endpoint only had the plain fetch."""
    try:
        return _fetch_with_playwright(url)
    except Exception:
        logger.warning(
            "Playwright render failed for url=%s; falling back to a plain HTTP fetch.", url, exc_info=True,
        )
        return _fetch_with_requests(url)
