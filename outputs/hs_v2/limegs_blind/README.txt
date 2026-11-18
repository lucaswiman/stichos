LimeGS blind tile set (150 tiles, 000.png - 149.png, random order)

Source: official Vesuvius Challenge Scroll 1 (PHerc. Paris. 4) ink-detection maps,
June-2026 w010-w100 panel series (2.4 um volume, "new_canon_autoresearch_recipe"
prediction), ds8 JPEG product.

Physical scale: each tile is a 512 x 512 px window of the ds8 map
(ds8 of 2.4 um => ~19.2 um per map pixel), i.e. about 9.8 mm x 9.8 mm (~1 cm square)
of papyrus surface, upsampled to 640 x 640 px (~15.4 um per tile pixel).
Note: this is about HALF the side length of the earlier labeler tiles (which were
~2 cm squares), so letters look roughly 2x larger here: expect letters ~2-4 mm tall,
i.e. roughly 130-260 tile pixels, and 1-3 text lines per tile.

Rendering: same convention as outputs/labeler/tiles: white = ink, intensity
clip(p / 0.9, 0, 1) where p is the map value / 255; pure black = off-segment.
No other processing.
