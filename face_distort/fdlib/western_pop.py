"""Western (European / North-American White) general-population facial ranges.

Used as the sampling envelope for the update12 *region_morph* base layer.
Sources (adult White / Caucasian females unless noted):

  Farkas LG (1994). Anthropometry of the Head and Face, 2nd ed. Raven Press.
  Farkas et al. (2005). International anthropometric study of facial morphology
    in various ethnic groups/races. J Craniofac Surg 16(4):615-646.
    — North American White female 18–30 means and SDs (mm), converted to
      coefficients of variation (CV = SD/mean) so they can be applied on our
      ear-to-ear-normalized landmark units.

Celebrity / CelebA-HQ faces are a *selected* attractive subset: CVs for width
traits (cheek, jaw, forehead width) in our CelebA-ordinary prior are often
~0.4–0.7× these population CVs. We therefore sample toward the population
envelope, not the celebrity envelope. Asian norms are intentionally not used
(Sky: Western only for this pass).

The morph layer is a *moderate addition* (default scale 0.24 of one pop SD
per independent trait, occupancy 0.35). Named axes still do the main work.
Callers should pass scale=DEFAULT_MORPH_SCALE * morph_scale (see
fdlib.distortions.sample_dataset_morph) so --morph-scale 1.0 means 0.24.
Forehead named-axis strength is handled separately in DEFAULT_SPEC.
"""
import math
import numpy as np

# Population CVs (SD/mean) or absolute SDs in degrees, White female.
# "cv" is applied to the *current GT value* to get a displacement SD.
# "sd_deg" is used for angles.
# "mult" (v8.4, optional, default 1.0) scales that trait's morph contribution:
# nose_w / midface / chin_len are halved (Sky: nose width + mid/lower-face length too strong).
# "ugly" is the less-attractive sign in our 2D convention when one exists
# (pos = our usual ugly direction for that trait's apply function).
POP_TRAITS = {
    # lengths / widths as CV of the current measurement
    "face_w":      dict(cv=0.035, kind="rel", src="Farkas 1994 zy-zy 130.0±4.6 mm"),
    "face_h":      dict(cv=0.043, kind="rel", src="Farkas 1994 n-gn 111.4±4.8 mm"),
    "midface":     dict(cv=0.055, mult=0.5, kind="rel", src="Farkas n-sn / midface ~5–6%"),
    "philtrum":    dict(cv=0.080, kind="rel", src="Farkas sn-sto CV often 7–9%"),
    "chin_len":    dict(cv=0.062, mult=0.5, kind="rel", src="Farkas 1994 sn-gn 64.3±4.0 mm"),
    "jaw_w":       dict(cv=0.053, kind="rel", src="Farkas 1994 go-go 91.1±4.8 mm"),
    "eye_w":       dict(cv=0.059, kind="rel", src="Farkas 1994 ex-en 30.7±1.8 mm"),
    "eye_dist":    dict(cv=0.072, kind="rel", src="Farkas 1994 en-en 31.8±2.3 mm"),
    "temple_gap":  dict(cv=0.070, kind="rel", src="derived: (zy-zy − ex-ex)/2 variability"),
    "nose_w":      dict(cv=0.064, mult=0.5, kind="rel", src="Farkas 1994 al-al 31.4±2.0 mm"),
    "nose_len":    dict(cv=0.058, kind="rel", src="Farkas 1994 n-sn 48.0±2.8 mm"),
    "mouth_w":     dict(cv=0.070, kind="rel", src="Farkas 1994 ch-ch 50.2±3.5 mm"),
    # angles
    "eye_tilt":    dict(sd_deg=2.5, kind="deg", src="Farkas palpebral inclination ~5.8±2.5°"),
    "gonial":      dict(sd_deg=6.5, kind="deg", src="cephalometric gonial ~124±6–8° (Western adults)"),
}

# Conservative defaults (Sky: don't let this layer dominate).
DEFAULT_MORPH_SCALE = 0.24      # of one pop SD per trait (conservative; named axes dominate)
DEFAULT_MORPH_P = 0.35          # independent occupancy per trait
DEFAULT_MORPH_CLIP = 1.8        # max |z| in pop-SD units
DEFAULT_FOLLOW_RANGE = (0.45, 0.75)


def _heavy_z(rng, clip=2.2):
    """Mostly moderate, occasionally a heavier tail (still clipped)."""
    if rng.random() < 0.72:
        z = 0.35 + float(rng.beta(1.6, 2.0)) * 1.10     # ~0.35–1.45
    else:
        z = 0.90 + float(rng.beta(1.3, 1.7)) * max(clip - 0.90, 0.6)
    return float(min(z, clip))


def sample_morph_deltas(rng, scale=DEFAULT_MORPH_SCALE, occ=DEFAULT_MORPH_P,
                        clip=DEFAULT_MORPH_CLIP):
    """Independent per-trait signed relative (or degree) deltas.

    Relative traits: value is a fraction of that trait's current size
    (0.03 = 3% larger). Degree traits: degrees.
    Signs are free (diversity); occupancy is independent so cross-region
    combinations are unstructured.
    """
    out = {}
    for name, spec in POP_TRAITS.items():
        if rng.random() >= float(occ):
            continue
        z = _heavy_z(rng, clip)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        if spec["kind"] == "deg":
            out[name] = round(sign * z * float(spec["sd_deg"]) * float(spec.get("mult", 1.0)) * float(scale), 5)
        else:
            out[name] = round(sign * z * float(spec["cv"]) * float(spec.get("mult", 1.0)) * float(scale), 5)
    return out


def sample_width_follow(rng, lo=DEFAULT_FOLLOW_RANGE[0], hi=DEFAULT_FOLLOW_RANGE[1]):
    return round(float(rng.uniform(lo, hi)), 4)
