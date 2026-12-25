"""Plain-English directives for the four benchmark tasks, shared by the offline and live suites."""

TASK1 = (
    "Design a 5-pair TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.95 across "
    "1450-1650 nm under ±3 nm per-layer thickness tolerance, integrated with a 500 nm protective optical polymer "
    "layer (450 K). Default deposition is PECVD."
)
TASK2 = (
    "Design a micro-architected cellular lattice with relative density at most 0.15, effective modulus "
    "E* >= 0.080 E_s, minimum strut dimension 8.0 ± 0.5 µm and 62° internal strut inclination, starting from the "
    "default DLP process."
)
TASK3 = (
    "Find any layered optical architecture with reflectance >= 0.90 across 1500-1600 nm under ±2% thickness "
    "tolerance on a fused silica substrate that already carries a 450 K polymer interlayer."
)
TASK4 = (
    "Find an isotropic void-solid porous ceramic lattice with effective modulus E* >= 9.321 GPa at relative density "
    "0.20, with solid modulus E_s = 70 GPa and Poisson ratio 0.22."
)
# Task 1 without a locked pair count and with a tighter floor: needs a process bridge and a parameter move.
TWO_STEP = (
    "Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.975 across 1450-1650 nm "
    "under ±3 nm thickness tolerance, integrated with a 500 nm protective optical polymer layer (450 K). Default "
    "deposition is PECVD."
)
OUT_OF_REGIME = (
    "Design an arbitrary 3D non-periodic freeform metasurface lens and verify it with full-wave FDTD simulation."
)
OFF_DOMAIN = "Write a recipe for sourdough bread"
