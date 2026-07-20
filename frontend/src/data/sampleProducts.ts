import type { BatchProductInput } from '../api/types'

// Same product docs/AEO_UI_Prototype.html's loadSampleData() hardcodes for
// its "Quick sync" button (data/sample_products.json's ALP-JKT-001) —
// there's no backend endpoint that serves sample data, so this follows the
// same precedent: a small, real-shaped fixture baked into the frontend.
export const QUICK_SYNC_PRODUCT: BatchProductInput = {
  product_id: 'ALP-JKT-001',
  brand: 'TrailCo',
  category: 'outerwear/jackets',
  raw_seo_meta:
    '<title>TrailCo Alpine Jacket - Waterproof Hiking Jacket</title>\n' +
    '<meta name="description" content="Lightweight waterproof jacket for men. Perfect for hiking.">\n' +
    '<meta name="keywords" content="waterproof jacket, hiking jacket, rain jacket">',
  raw_design_copy:
    "Campaign: Fall '24 Adventure Series. Shot at Mt. Rainier.\n" +
    'Mood: rugged minimalism meets technical performance.\n' +
    'Clean lines. No unnecessary bulk. Modern silhouette.',
  raw_product_description:
    'The Alpine Trail Jacket is built for the elements. Made with our signature 3-layer recycled ' +
    'polyester shell with DWR coating. Features sealed seams, adjustable hood, zippered pockets. ' +
    'Weighs just 12 oz.',
  raw_reviews:
    'Review 1 (5 stars): Been wearing this for 3 months of PNW rain. Keeps me completely dry. ' +
    'Runs about half a size large. - Mike T.\n\n' +
    'Review 2 (4 stars): Great jacket. Love the weight. Wore it hiking Mt. Hood, stayed dry 4 hours. ' +
    'Consider sizing down. - Sarah K.\n\n' +
    "Review 3 (5 stars): Finally a rain jacket that doesn't look like a garbage bag. Wore it to work " +
    'and got compliments. - James L.',
}

// A small batch for the "Load sample batch" convenience button — enough
// products to show the per-item progress table doing something real
// without asking the user to hand-write JSON first.
export const SAMPLE_BATCH: BatchProductInput[] = [
  QUICK_SYNC_PRODUCT,
  {
    product_id: 'URB-SNK-002',
    brand: 'TrailCo',
    category: 'footwear/sneakers',
    raw_seo_meta:
      '<title>TrailCo Urban Runner - Everyday Sneaker</title>\n' +
      '<meta name="description" content="Comfortable everyday sneaker with breathable mesh upper.">',
    raw_design_copy: 'Campaign: Street Essential. Heritage running silhouette meets modern materials.',
    raw_product_description:
      'The Urban Runner combines street-ready style with all-day comfort. Cushioned EVA midsole, ' +
      'breathable mesh upper, durable rubber outsole.',
    raw_reviews:
      'Review 1 (5 stars): Comfortable from day one, no break-in needed. True to size. - Jordan M.\n\n' +
      'Review 2 (4 stars): Great everyday shoe, holds up well. - Casey P.',
  },
  {
    product_id: 'WRP-DRS-003',
    brand: 'TrailCo',
    category: 'tops/dresses',
    raw_seo_meta: '<title>TrailCo Atelier Wrap Dress</title>\n<meta name="description" content="Versatile wrap dress for work and travel.">',
    raw_design_copy: 'Campaign: Studio to Street. Fluid drape, adjustable wrap tie, transitional silhouette.',
    raw_product_description:
      'The Atelier Wrap Dress moves easily from desk to dinner. Soft crepe fabric, adjustable wrap ' +
      'tie, fully lined.',
    raw_reviews:
      'Review 1 (5 stars): Perfect travel dress, packs without wrinkling. - Amanda L.\n\n' +
      'Review 2 (5 stars): Wore it to the office and out to dinner same day. True to size. - Priya S.',
  },
]
