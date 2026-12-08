# Dataset Inspection Report

Dataset root: `C:\Viz\InspectAI\AI_sample_CAD`

## TestCase1

### Files

| Role | File | Size (WxH) | Channels |
|---|---|---|---|
| CAD | FG_00.png | 4032x3024 | 4 |
| Mask | Mask_00_00.bmp | 4032x3024 | 3 |
| Real | BG_00.png | 4032x3024 | 4 (fully opaque) |
| Real | BG_00_TestImage.png | 4032x3024 | 4 (fully opaque) |
| Real | BG_00_TestImage2.png | 4032x3024 | 4 (has transparency) |
| Real | BG_00_TestImage3.png | 4032x3024 | 4 (fully opaque) |

### JSON

- Root key: `Mask_00_00.bmp` - matches mask filename: **True**
- Entries: 32; fields: NodeId, Name, StencilValue; NodeIds: [0]

### Mask encoding

- Channels carrying data: ['R'] -> mode `single:R`
- Unique stencil values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 32]
- In mask but not in JSON: none
- In JSON but absent from mask (CAD-data issue): [29, 30, 31]
- Visibility classes: {'VISIBLE': 14, 'FRINGE_ONLY': 15, 'EMPTY': 3}

### Components

| ID | Name | Family | Visibility | Pixels | Regions | Largest region | BBox |
|---|---|---|---|---|---|---|---|
| 1 | side_cover | side_cover | FRINGE_ONLY | 4333 | 925 | 181 | [1254, 192, 1821, 1929] |
| 2 | box | box | VISIBLE | 2672169 | 1 | 2672169 | [1254, 193, 1821, 1928] |
| 3 | slanted_plate | slanted_plate | FRINGE_ONLY | 358 | 262 | 12 | [1404, 918, 1379, 1139] |
| 4 | small_washer_2 | small_washer | FRINGE_ONLY | 700 | 404 | 23 | [1405, 878, 1531, 1180] |
| 5 | small_washer_1 | small_washer | FRINGE_ONLY | 531 | 291 | 28 | [1517, 633, 1266, 1424] |
| 6 | large_washer_5 | large_washer | VISIBLE | 14443 | 334 | 13905 | [1517, 1897, 234, 159] |
| 7 | large_washer_4 | large_washer | VISIBLE | 25535 | 166 | 25289 | [1405, 919, 284, 257] |
| 8 | large_washer_3 | large_washer | VISIBLE | 12775 | 153 | 12537 | [2553, 1851, 229, 174] |
| 9 | large_washer_2 | large_washer | VISIBLE | 17200 | 71 | 17071 | [2040, 1433, 251, 209] |
| 10 | large_washer_1 | large_washer | VISIBLE | 23418 | 1 | 23418 | [2658, 879, 277, 255] |
| 11 | M10_nuts_5 | m10_nuts | FRINGE_ONLY | 291 | 199 | 17 | [1450, 961, 1387, 1096] |
| 12 | M10_nuts_4 | m10_nuts | FRINGE_ONLY | 211 | 157 | 10 | [2079, 633, 674, 1409] |
| 13 | M10_nuts_3 | m10_nuts | FRINGE_ONLY | 199 | 130 | 27 | [1243, 890, 1674, 1098] |
| 14 | M10_nuts_2 | m10_nuts | FRINGE_ONLY | 72 | 52 | 4 | [1261, 888, 445, 1204] |
| 15 | M10_nuts_1 | m10_nuts | FRINGE_ONLY | 105 | 66 | 4 | [2589, 1883, 173, 143] |
| 16 | M8_nuts_3 | m8_nuts | VISIBLE | 6916 | 225 | 6480 | [2576, 634, 72, 111] |
| 17 | M8_nuts_6 | m8_nuts | FRINGE_ONLY | 267 | 156 | 7 | [2494, 659, 423, 1383] |
| 18 | M8_nuts_5 | m8_nuts | FRINGE_ONLY | 114 | 93 | 5 | [2143, 1104, 725, 914] |
| 19 | M8_nuts_4 | m8_nuts | FRINGE_ONLY | 84 | 69 | 3 | [2080, 1470, 180, 158] |
| 20 | M8_nuts_1 | m8_nuts | FRINGE_ONLY | 394 | 256 | 24 | [1244, 659, 1672, 1432] |
| 21 | M8_nuts_2 | m8_nuts | FRINGE_ONLY | 109 | 62 | 3 | [1261, 889, 451, 1164] |
| 22 | hex nut style 1 gradeab_iso-7_BRep_1.019 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 20258 | 1 | 20258 | [2589, 1883, 173, 159] |
| 23 | hex nut style 1 gradeab_iso-7_BRep_1.020 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 24811 | 1 | 24811 | [2080, 1471, 180, 182] |
| 24 | hex nut style 1 gradeab_iso-7_BRep_1.021 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 30763 | 54 | 30683 | [2698, 931, 218, 193] |
| 25 | hex nut style 1 gradeab_iso-7_BRep_1.017 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 31493 | 1 | 31493 | [1450, 962, 191, 213] |
| 26 | hex nut style 1 gradeab_iso-7_BRep_1.018 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 20102 | 1 | 20102 | [1555, 1931, 157, 160] |
| 27 | hex nut style 1 gradeab_iso-7_BRep_1.003 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 3107 | 1 | 3107 | [1244, 889, 36, 131] |
| 28 | hex nut style 1 gradeab_iso-7_BRep_1.004 | hex_nut_style_1_gradeab_iso_7 | FRINGE_ONLY | 18 | 10 | 4 | [2575, 659, 16, 63] |
| 29 | hex nut style 1 gradeab_iso-7_BRep_1.001 | hex_nut_style_1_gradeab_iso_7 | EMPTY | 0 | 0 | 0 | None |
| 30 | hex nut style 1 gradeab_iso-7_BRep_1.002 | hex_nut_style_1_gradeab_iso_7 | EMPTY | 0 | 0 | 0 | None |
| 31 | hex nut style 1 gradeab_iso-7_BRep_1.027 | hex_nut_style_1_gradeab_iso_7 | EMPTY | 0 | 0 | 0 | None |
| 32 | hex nut style 1 gradeab_iso-7_BRep_1.028 | hex_nut_style_1_gradeab_iso_7 | VISIBLE | 5565 | 1 | 5565 | [2494, 660, 97, 64] |

### CAD vs photo perspective

- Same resolution: True
- CAD silhouette edge support with no transform: 0.787 (chance 0.6778) -> CAD and photo are not aligned; registration required

### Real-image variants vs baseline

- **BG_00_TestImage.png**: 27819 changed px (0.228%), 5 region(s), bounding box [2648, 876, 301, 260]
- **BG_00_TestImage2.png**: 24575 changed px (0.202%), 9 region(s), bounding box [2633, 858, 316, 292]
- **BG_00_TestImage3.png**: 6508 changed px (0.053%), 1 region(s), bounding box [1521, 985, 115, 112]

## TestCase2

### Files

| Role | File | Size (WxH) | Channels |
|---|---|---|---|
| CAD | FG_00.png | 2902x2176 | 4 |
| Mask | Mask_00_00.bmp | 2902x2176 | 3 |
| Real | BG_00.png | 2902x2176 | 4 (fully opaque) |

### JSON

- Root key: `0000_00.bmp` - matches mask filename: **False**
- Entries: 32; fields: NodeId, Name, StencilValue; NodeIds: [0]

### Mask encoding

- Channels carrying data: ['R'] -> mode `single:R`
- Unique stencil values: [0, 2, 4, 5, 7, 8, 9, 11, 14, 15, 16, 17, 19, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32]
- In mask but not in JSON: none
- In JSON but absent from mask (CAD-data issue): [1, 3, 6, 10, 12, 13, 18, 20, 26, 27]
- Visibility classes: {'VISIBLE': 8, 'FRINGE_ONLY': 14, 'EMPTY': 10}

### Components

| ID | Name | Family | Visibility | Pixels | Regions | Largest region | BBox |
|---|---|---|---|---|---|---|---|
| 1 | Side cover 2 | side_cover | EMPTY | 0 | 0 | 0 | None |
| 2 | Side cover-1 | side_cover | VISIBLE | 543870 | 1 | 543870 | [1038, 622, 877, 698] |
| 3 | Large_washer-2 | large_washer | EMPTY | 0 | 0 | 0 | None |
| 4 | Large_washer-3 | large_washer | FRINGE_ONLY | 40 | 19 | 10 | [547, 1337, 39, 132] |
| 5 | Large_washer-4 | large_washer | FRINGE_ONLY | 37 | 24 | 5 | [504, 435, 38, 125] |
| 6 | Large_washer-5 | large_washer | EMPTY | 0 | 0 | 0 | None |
| 7 | Large_washer-1 | large_washer | FRINGE_ONLY | 58 | 29 | 11 | [547, 1332, 27, 136] |
| 8 | Small_Washer_2 | small_washer | FRINGE_ONLY | 1513 | 263 | 30 | [534, 288, 1839, 1324] |
| 9 | Small_Washer_1 | small_washer | FRINGE_ONLY | 1000 | 265 | 32 | [504, 413, 1411, 907] |
| 10 | Nuts_M10_5 | nuts_m10 | EMPTY | 0 | 0 | 0 | None |
| 11 | Nuts_M10_4 | nuts_m10 | FRINGE_ONLY | 24 | 16 | 3 | [547, 1359, 28, 109] |
| 12 | Nuts_M10_3 | nuts_m10 | EMPTY | 0 | 0 | 0 | None |
| 13 | Nuts_M10_2 | nuts_m10 | EMPTY | 0 | 0 | 0 | None |
| 14 | Nuts_M10_1 | nuts_m10 | FRINGE_ONLY | 60 | 26 | 17 | [504, 413, 41, 147] |
| 15 | Bolts_M10_5 | bolts_m10 | VISIBLE | 4292 | 138 | 4079 | [548, 1332, 37, 136] |
| 16 | Bolts_M10_4 | bolts_m10 | FRINGE_ONLY | 1746 | 366 | 16 | [534, 288, 1838, 1324] |
| 17 | Bolts_M10_3 | bolts_m10 | FRINGE_ONLY | 787 | 98 | 25 | [539, 413, 1377, 908] |
| 18 | Bolts_M10_2 | bolts_m10 | EMPTY | 0 | 0 | 0 | None |
| 19 | Bolts_M10_1 | bolts_m10 | VISIBLE | 4752 | 7 | 4715 | [505, 413, 41, 147] |
| 20 | Nuts_M8_6 | nuts_m8 | EMPTY | 0 | 0 | 0 | None |
| 21 | Nuts_M8_5 | nuts_m8 | FRINGE_ONLY | 66 | 50 | 10 | [1080, 1167, 116, 134] |
| 22 | Nuts_M8_4 | nuts_m8 | FRINGE_ONLY | 122 | 58 | 9 | [539, 414, 1333, 881] |
| 23 | Nuts_M8_3 | nuts_m8 | FRINGE_ONLY | 129 | 56 | 40 | [580, 650, 613, 812] |
| 24 | Nuts_M8_2 | nuts_m8 | FRINGE_ONLY | 2267 | 366 | 26 | [535, 288, 1837, 1324] |
| 25 | Nuts_M8_1 | nuts_m8 | FRINGE_ONLY | 30 | 6 | 5 | [540, 429, 6, 119] |
| 26 | Bolts_M8_6 | bolts_m8 | EMPTY | 0 | 0 | 0 | None |
| 27 | Bolts_M8_5 | bolts_m8 | EMPTY | 0 | 0 | 0 | None |
| 28 | Bolts_M8_4 | bolts_m8 | VISIBLE | 11937 | 7 | 11900 | [1080, 1167, 116, 135] |
| 29 | Bolts_M8_3 | bolts_m8 | VISIBLE | 11617 | 7 | 11580 | [1753, 1164, 119, 131] |
| 30 | Bolts_M8_2 | bolts_m8 | VISIBLE | 12172 | 1 | 12172 | [1073, 651, 120, 136] |
| 31 | Bolts_M8_1 | bolts_m8 | VISIBLE | 12333 | 1 | 12333 | [1766, 658, 123, 134] |
| 32 | Box | box | VISIBLE | 1683406 | 1 | 1683406 | [535, 288, 1837, 1324] |

### CAD vs photo perspective

- Same resolution: True
- CAD silhouette edge support with no transform: 0.8429 (chance 0.3325) -> CAD silhouette aligns with photo edges without any transform

### Warnings

- JSON root key '0000_00.bmp' does not match mask filename 'Mask_00_00.bmp'; mask resolved from directory contents.
