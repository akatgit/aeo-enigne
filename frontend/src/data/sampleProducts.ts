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
    "Review 1 (5 stars, verified): Been wearing this jacket for 3 months of PNW rain and it's held up " +
    "perfectly. Keeps me completely dry even in heavy downpours. I'm 6'0 185lbs and the medium fits " +
    'perfectly with a light layer underneath. - Mike T.\n\n' +
    'Review 2 (4 stars, verified): Great jacket overall. Love the weight and packability. Only complaint ' +
    'is the pockets could be slightly deeper. Wore it hiking Mt. Hood and stayed dry through 4 hours of ' +
    'steady rain. Runs about half a size large so consider sizing down. - Sarah K.\n\n' +
    "Review 3 (5 stars, verified): Finally a rain jacket that doesn't look like a garbage bag. Wore it to " +
    'work with a button-down and got compliments. Then wore it on a weekend hike. Very versatile. - James L.\n\n' +
    'Review 4 (4 stars, verified): Good quality for the price. The DWR coating works great for light rain ' +
    "but I noticed some wetting out after about 2 hours in heavy rain. Reapplied DWR spray and it's fine " +
    "now. True to size for me at 5'10 170lbs in a medium. - Alex R.\n\n" +
    "Review 5 (3 stars, verified): Decent jacket but zipper feels a bit flimsy. Worried about long-term " +
    "durability. That said, it's kept me dry on my daily commute for a month now. Fits well with room for " +
    'a hoodie underneath. - Pat D.\n\n' +
    'Review 6 (5 stars, verified): Wore this during a week-long trip to Iceland. Rain, wind, even some ' +
    'sleet — this jacket handled it all. Packability is incredible. Worth every penny. - Morgan W.\n\n' +
    "Review 7 (4 stars, verified): I'm 5'5 140lbs and the small fits great. Not too boxy. Works for both " +
    'hiking and everyday wear. Stayed dry in Seattle rain for my entire 5-day visit. - Nina C.\n\n' +
    "Review 8 (5 stars, verified): Third TrailCo jacket I've owned. This is their best one yet. The " +
    'recycled materials are a nice bonus. My partner bought one too after seeing mine. - Devon R.\n\n' +
    'Review 9 (4 stars, verified): Solid rain protection. I mainly use it for my bike commute and it ' +
    "breathes well enough that I don't overheat. Wish it came in more colors though. Runs slightly large. " +
    '- Chris M.\n\n' +
    'Review 10 (5 stars, verified): Perfect for Pacific Northwest weather. Light enough to throw in my bag ' +
    'and forget about until I need it. The hood adjusts well and stays put in wind. Highly recommend. ' +
    '- Taylor B.',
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
