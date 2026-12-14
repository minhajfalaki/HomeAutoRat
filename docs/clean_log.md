
## Clean (Blender, tools/03b_clean.py)

- faces 793481 -> 625261: removed 60279 zero-area and 106 duplicate faces
- vertices (Blender mesh data) 1310920 -> 419941 after merging duplicates (1 micron)
- closed solids with inward winding flipped outward: 2 islands (160 faces)
- closed solids with mixed/inconsistent winding left untouched: 21 islands (tiny hardware boxes; flagged, not guessed)
- decimated (decorative only): [('Apartment_106', 165900, 58065)]
- open single-sided surfaces (walls etc.) deliberately not re-oriented; hidden-face culling limited to exact duplicates (no occlusion test)
