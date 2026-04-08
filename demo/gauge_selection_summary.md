# Gauge and snow-station selection summary

## Candidate gauges considered

| Gauge ID | Gauge name | Status | Notes |
| --- | --- | --- | --- |
| 11264500 | Merced River at Happy Isles Bridge near Yosemite | Selected | Upper-basin Yosemite gauge with a long daily record and a clean snowmelt interpretation. |
| 11439500 | South Fork American River near Kyburz (river only) | Selected | Long record and strong nearby Sierra snow stations; prototype caveat is diversion/regulation influence. |
| 11189500 | South Fork Kern River near Onyx | Selected | Adds southern Sierra coverage and has a plausible nearby high-elevation snow station. |
| 11274790 | Tuolumne River at Grand Canyon of the Tuolumne above Hetch Hetchy | Considered, not selected | Recent record only, which reduces overlap for a simple train/validation/test split. |
| 11218500 | Kings River above North Fork near Trimmer | Considered, not selected | Useful hydrologically, but less convenient for a clean modern overlap window in this first prototype. |

## Final v1 pairings

| Gauge ID | Primary snow station | Secondary snow station | Prototype overlap window | Caveats |
| --- | --- | --- | --- | --- |
| 11264500 | DAN (Dana Meadows) | None | Water years 2005-2022 | Plausible nearby high-elevation station, but not a basin-delineated match. |
| 11439500 | CAP (Caples Lake) | BKL (Blue Lakes) | Water years 2005-2022 | River-only record still reflects upstream management influences. |
| 11189500 | CSV (Casa Vieja Meadows) | None | Water years 2005-2022 | Southern Sierra pairing is interpretable but simplified. |

## Why these three

The final set prioritizes a workable, explicit mapping over hydrologic perfection. Each selected gauge has a long USGS daily streamflow record, each chosen snow station returns daily SWE through the CDEC CSV endpoint, and all three locations can be paired with gridMET temperature and precipitation using gauge coordinates. The common prototype study window is restricted to water years 2005-2022 to keep the demo simple and to avoid the need for more aggressive gap handling in v1.

