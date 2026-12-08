"""Per-GT-image processing: detect -> align -> K distorted variants (+ identity pairs) -> files."""
import hashlib
import json
import os

import cv2
import numpy as np

from . import distortions as D
from .degrade import apply_degradation, sample_degradation
from .landmarks import FaceMesh, alignment_matrix, yaw_ratio
from . import pose3d as P3

INTERP = {"lanczos4": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC}
_MESH = None


def init_worker(model_path):
    global _MESH
    cv2.setNumThreads(1)
    _MESH = FaceMesh(model_path, with_pose=bool((_CFG or {}).get("pose3d")))


def _imwrite(path, img, fmt):
    if fmt == "jpg":
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def stable_seed(gt_id):
    """64-bit seed from the GT id (NOT from its position in the file list), so adding/removing/
    reordering images or using --limit / --resume / a gender filter never changes another
    image's samples. Requires gt_id to be unique and stable (it is the file stem)."""
    return int.from_bytes(hashlib.sha256(str(gt_id).encode("utf-8")).digest()[:8], "big")


def realized_width(dfield, lm_y, size):
    """Outward zygoma push actually present in the final field, per subject side, as a fraction of
    face width (after realism clip / tier scale / Jacobian shrink). Logged for QA of the tiers."""
    fw = abs(lm_y[D.IDX["L_EAR"], 0] - lm_y[D.IDX["R_EAR"], 0])
    dr = D.sample_field(dfield, lm_y[[50, 280]], size)
    return round(float(-dr[0, 0] / fw), 4), round(float(dr[1, 0] / fw), 4)   # (right, left)


def _r2(a):
    return np.round(np.asarray(a, np.float64), 2).tolist()


def load_and_align(path, cfg, mesh=None):
    """Returns dict(crop_ws, crop, lm_y, M, yaw, pad[, pts3_y, yaw_deg]) or a skip reason."""
    mesh = mesh or _MESH
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return "read_error"
    use3d = bool(cfg.get("pose3d"))
    if use3d:
        faces3 = mesh.detect3d(img)
        faces = [f["pts"][:, :2] for f in faces3]
    else:
        faces = mesh.detect(img)
    if len(faces) == 0:
        return "no_face"
    if len(faces) > 1:
        return "multiple_faces"
    lm = faces[0]
    size, ss = cfg["size"], cfg["supersample"]
    W = size * ss
    yr = yaw_ratio(lm)
    yaw_deg = 0.0
    if use3d:
        yaw_deg = P3.symmetry_frame(faces3[0]["pts"])["yaw_deg"]
        lo = float(cfg.get("min_yaw_deg") or 0.0)
        hi = float(cfg.get("max_yaw_deg") if cfg.get("max_yaw_deg") is not None else 45.0)
        if abs(yaw_deg) > hi:
            return "yaw_too_large"
        if abs(yaw_deg) < lo:
            return "yaw_too_small"
    elif abs(yr) > cfg["max_yaw"]:
        return "non_frontal"
    M, s = alignment_matrix(lm, W, cfg["eye_dist"], cfg["eye_y"], yaw_deg=yaw_deg)
    # pre-shrink with INTER_AREA when strongly downscaling (avoids aliasing), then one affine warp
    f = min(1.0, 2.0 * s)
    src = img if f >= 1.0 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    M3 = np.vstack([M, [0, 0, 1]])
    if f < 1.0:
        M3 = M3 @ np.linalg.inv(np.diag([f, f, 1.0]))
    Mw = M3[:2]
    crop_ws = cv2.warpAffine(src, Mw, (W, W), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    ones = np.full(src.shape[:2], 255, np.uint8)
    inside = cv2.warpAffine(ones, Mw, (W, W), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pad = float(1.0 - (inside > 0).mean())
    if pad > cfg["max_pad"]:
        return "too_much_padding"
    crop = crop_ws if ss == 1 else cv2.resize(crop_ws, (size, size), interpolation=cv2.INTER_AREA)
    if use3d:
        f2 = mesh.detect3d(crop)
        if len(f2) != 1:
            return "no_face_after_align" if len(f2) == 0 else "multiple_faces_after_align"
        pts3 = f2[0]["pts"]
        fr = P3.symmetry_frame(pts3)
        return dict(crop_ws=crop_ws, crop=crop, lm_y=pts3[:, :2].copy(), M=M, yaw=yr, pad=pad, scale=s,
                    pts3_y=pts3, yaw_deg=fr["yaw_deg"], frame=fr)
    faces2 = mesh.detect(crop)
    if len(faces2) != 1:
        return "no_face_after_align" if len(faces2) == 0 else "multiple_faces_after_align"
    return dict(crop_ws=crop_ws, crop=crop, lm_y=faces2[0], M=M, yaw=yr, pad=pad, scale=s)


def pull_back(d_c, al, dn, cfg, mode="foreshorten"):
    """Canonical field -> image field. mode 'v84' = update10 behaviour (visibility damping only);
    'foreshorten' = v8.4y: additionally scale the horizontal component on the far side."""
    size = cfg["size"]
    return P3.pullback_field(d_c, al["frame"], dn, size, damp=not cfg.get("no_far_damp"),
                             far_mode=mode, pts3=al["pts3_y"])


def build_field_3d(al, P, cfg):
    """update10: canonicalise (undo yaw), build the update9 grouped-clipped field on the
    frontal canonical landmarks, then pull it back through the z-buffered depth map with
    far-side damping. Returns (d_img, rscale, rinfo, extra)."""
    size, G = cfg["size"], cfg["grid"]
    fr = al["frame"]
    Lc, _ = P3.canonical_landmarks(al["pts3_y"], fr)
    gc = D.face_geometry(Lc)
    d_c, rscale, rinfo = D.build_and_clip_grouped(
        gc, P, Lc, size, G, cfg["fh_factor"], float(cfg.get("realism_clip", 1.5) or 0),
        prior=cfg.get("clip_prior"))
    dn = P3.depth_and_normals(al["pts3_y"], fr, size, G, Lc)
    d_img = pull_back(d_c, al, dn, cfg, cfg.get("far_side_mode", "foreshorten"))
    return d_img, rscale, rinfo, dict(canon_mean_disp=float(np.linalg.norm(d_c, axis=-1).mean()))


def _resample_jitter(crop_ws, lm_y, cfg, rng):
    """Option A: tiny smooth random sub-pixel warp (face region only) = same remap/interp as x."""
    size, ss = cfg["size"], cfg["supersample"]
    G = cfg["grid"]
    u = D.jitter_field(rng, lm_y, size, G, cfg["gt_jitter_px"])
    return D.apply_pull_map(crop_ws, u, size, ss, INTERP[cfg["interp"]])


def process_one(job):
    """job = (gt_index, path, gt_id, identity_id[, gender]). Returns (rows, skip_or_None)."""
    gi, path, gt_id, ident = job[:4]
    gender = job[4] if len(job) > 4 else ""
    cfg = _CFG
    rng = np.random.default_rng([int(cfg["seed"]), stable_seed(gt_id)])
    al = load_and_align(path, cfg)
    if isinstance(al, str):
        return [], (path, al)
    size, ss, G = cfg["size"], cfg["supersample"], cfg["grid"]
    interp = INTERP[cfg["interp"]]
    out, fmt = cfg["out"], cfg["format"]
    crop_ws, crop, lm_y = al["crop_ws"], al["crop"], al["lm_y"]
    geom = D.face_geometry(lm_y)
    sev_fn = D.parse_severity(cfg["severity"])

    # ---- GT image (Option A: resampling-matched GT)
    if cfg["gt_resample"]:
        y_img = _resample_jitter(crop_ws, lm_y, cfg, rng)
    else:
        y_img = crop
    ypath = os.path.join("gt", f"{gt_id}.{fmt}")
    _imwrite(os.path.join(out, ypath), y_img, fmt)

    rows = []
    skip = None
    base_meta = dict(gt_id=gt_id, identity_id=ident, src_path=path, size=size, supersample=ss,
                     interp=cfg["interp"], align_matrix=_r2(al["M"]), yaw_ratio=round(al["yaw"], 4),
                     pad_fraction=round(al["pad"], 4), gt_resampled=bool(cfg["gt_resample"]),
                     gt_jitter_px=cfg["gt_jitter_px"] if cfg["gt_resample"] else 0.0,
                     dataset_version=D.DATASET_VERSION,
                     landmarks_y=_r2(lm_y), seed=cfg["seed"], gt_index=gi, y_path=ypath,
                     gender=gender or "",
                     pose3d=bool(cfg.get("pose3d")),
                     yaw_deg=round(float(al.get("yaw_deg", 0.0)), 2) if cfg.get("pose3d") else None)

    # decide number of identity pairs so that they are ~id_fraction of ALL pairs
    K = cfg["k"]
    exp_id = cfg["id_fraction"] * K / max(1e-9, 1 - cfg["id_fraction"]) if cfg["id_fraction"] < 1 else K
    n_id = int(np.floor(exp_id)) + int(rng.random() < exp_id - np.floor(exp_id))
    plan = [("distort", k) for k in range(K)] + [("identity", j) for j in range(n_id)]

    for kind, k in plan:
        sid = f"{gt_id}_{'d' if kind == 'distort' else 'i'}{k:02d}"
        meta = dict(base_meta, sample_id=sid, kind=kind, k=k)
        flow_path = ""
        if kind == "distort":
            sev = sev_fn(rng)
            job_spec = D.spec_for_gender(gender, cfg["spec"]) if gender in ("male", "female") else cfg["spec"]
            force_sign = cfg.get("force_sign") or {}
            if cfg.get("use_direction_prior"):
                job_spec, _ = __import__("fdlib.directions", fromlist=["apply_direction_prior"]).apply_direction_prior(
                    job_spec, gender=gender or cfg.get("gender") or "all",
                    force_sign=force_sign, prior_path=cfg.get("direction_prior"), warn=False)
            P = D.sample_params(rng, job_spec, sev, cfg["p_scale"],
                min_active=cfg.get("min_active", 2), max_active=cfg.get("max_active", 6),
                peak_active=cfg.get("peak_active"), gender=gender,
                reverse_frac=float(cfg.get("reverse_frac") or 0.0),
                reverse_scale=float(cfg.get("reverse_scale") or 0.5),
                force_sign=force_sign,
                sample_all=bool(cfg.get("sample_all")),
                sigma_scale=float(cfg.get("sigma_scale") or 1.0),
                morph_scale=float(cfg.get("morph_scale", 1.0)),
                width_asym_prob=float(cfg.get("width_asym_prob", 0.18)),
                width_asym_tier_probs=cfg.get("width_asym_tier_probs"))
            fscale, dfield, u, resid, jmin = 1.0, None, None, 0.0, 0.0
            n_sigma = float(cfg.get("realism_clip", 1.5) or 0)
            if cfg.get("pose3d"):
                d_full, rscale, rinfo, _x3 = build_field_3d(al, P, cfg)
            else:
                d_full, rscale, rinfo = D.build_and_clip_grouped(
                    geom, P, lm_y, size, G, cfg["fh_factor"], n_sigma,
                    prior=cfg.get("clip_prior"))
            # update8: scale the already-clipped update7 field by a per-sample
            # global tier. strong ≈ 1.0 leaves the field unchanged.
            tier_redrawn = False
            if cfg.get("use_tiers"):
                tname, tscale = D.sample_severity_tier(
                    rng, cfg.get("tier_probs"), cfg.get("tier_scales"))
                # v8: an asymmetric-width sample in the "almost" tier would be ~12-28% of the
                # asymmetry (invisible). Redraw its tier among the visible ones (slight/strong).
                if P.get("width_asym_tier", "none") != "none" and tname == "almost":
                    tier_redrawn = True
                    pr = list(D.parse_tier_probs(cfg.get("tier_probs")))
                    pr[0] = 0.0
                    if sum(pr) <= 0:
                        pr = [0.0, 0.5, 0.5]
                    tname, tscale = D.sample_severity_tier(rng, pr, cfg.get("tier_scales"))
                d_full = (d_full * tscale).astype(np.float32)
            else:
                tname, tscale = None, 1.0
            P["severity_tier"] = tname
            P["tier_scale"] = round(float(tscale), 4)
            P["tier_redrawn_for_asym"] = tier_redrawn
            # v8.1: same Jacobian clamp as v7 (no protected_zone / BG_MIN_JAC). That clamp is
            # global, so loosening it would also let nose/eyes/forehead through less damped.
            dfield, fscale, jmin = D.scale_field_to_jac(
                d_full, size, min_jac=float(cfg["min_jac"]))
            if jmin <= float(cfg["min_jac"]):
                skip = (path, "jacobian_failed")
                continue          # drop only this variant, keep the other K-1
            Jm = D.jacobian_det(dfield, size)
            face = D.face_mask(lm_y, size, G) > 0.5
            jmin_face = float(Jm[face].min()) if face.any() else float(jmin)
            u, resid = D.invert_flow(dfield, size)
            x_img = D.apply_pull_map(crop_ws, u, size, ss, interp)
            lm_x = lm_y + D.sample_field(dfield, lm_y, size)
            mag = np.linalg.norm(dfield, axis=-1)
            wdx_r, wdx_l = realized_width(dfield, lm_y, size)
            meta.update(realized_width_right=wdx_r, realized_width_left=wdx_l,
                        realism_group_scales={k: rinfo.get(k) for k in
                                              ("rscale_core", "rscale_length", "rscale_emph",
                                               "rscale_width", "rscale_ratio")},
                        jacobian_min_face=round(jmin_face, 4), jac_scale=round(float(fscale), 4),
                        params=P, field_scale=round(fscale * rscale * tscale, 3),
                        realism_scale=round(float(rscale), 3),
                        realism_zmax=rinfo.get("zmax"),
                        severity_tier=tname,
                        tier_scale=round(float(tscale), 4),
                        jacobian_min=round(jmin, 4),
                        inverse_residual_px=round(resid, 4), max_disp_px=round(float(mag.max()), 3),
                        mean_disp_px_in_face=round(float(mag[D.face_mask(lm_y, size, G) > 0.5].mean()), 3))
        else:
            dfield = np.zeros((G, G, 2), np.float32)
            lm_x = lm_y.copy()
            x_img = _resample_jitter(crop_ws, lm_y, cfg, rng) if cfg["gt_resample"] else y_img.copy()
            meta.update(params=None, severity_tier="identity", tier_scale=0.0,
                        realized_width_right=0.0, realized_width_left=0.0)
        # ---- Option B: input-only degradations
        if cfg["degrade"]:
            deg = sample_degradation(rng, cfg["degrade_strength"])
            x_img = apply_degradation(x_img, deg, rng)
        else:
            deg = {}
        meta["degradation"] = deg
        meta["landmarks_x"] = _r2(lm_x)
        xpath = os.path.join("x", f"{sid}.{fmt}")
        _imwrite(os.path.join(out, xpath), x_img, fmt)
        if cfg["save_flow"]:
            fr = cfg["flow_res"]
            fl = cv2.resize(dfield, (fr, fr), interpolation=cv2.INTER_AREA if fr < G else cv2.INTER_CUBIC)
            flow_path = os.path.join("flow", f"{sid}.npy")
            np.save(os.path.join(out, flow_path), fl.astype(np.float16))
        meta.update(x_path=xpath, flow_path=flow_path)
        mpath = os.path.join("meta", f"{sid}.json")
        with open(os.path.join(out, mpath), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        rows.append(dict(sample_id=sid, gt_id=gt_id, identity_id=ident, kind=kind, k=k, x_path=xpath,
                         y_path=ypath, meta_path=mpath, flow_path=flow_path,
                         active="|".join(meta["params"]["active"]) if meta["params"] else "",
                         severity=meta["params"]["severity"] if meta["params"] else 0, split="",
                         gender=gender or "",
                         severity_tier=meta.get("severity_tier") or "",
                         tier_scale=meta.get("tier_scale", ""),
                         yaw_deg=meta.get("yaw_deg") if meta.get("yaw_deg") is not None else "",
                         dataset_version=D.DATASET_VERSION,
                         face_width=(meta["params"] or {}).get("face_width", "") if meta["params"] else "",
                         width_asym_tier=(meta["params"] or {}).get("width_asym_tier", "") if meta["params"] else "",
                         width_asym_weak_mul=(meta["params"] or {}).get("width_asym_weak_mul", "") if meta["params"] else "",
                         width_asym_side=(meta["params"] or {}).get("width_asym_side", "") if meta["params"] else "",
                         realized_width_right=meta.get("realized_width_right", ""),
                         realized_width_left=meta.get("realized_width_left", ""),
                         inverse_residual_px=meta.get("inverse_residual_px", ""),
                         jacobian_min_face=meta.get("jacobian_min_face", ""),
                         field_scale=meta.get("field_scale", ""), jac_scale=meta.get("jac_scale", "")))
    return rows, skip


_CFG = None


def set_cfg(cfg):
    global _CFG
    _CFG = cfg


def init_worker_cfg(model_path, cfg):
    set_cfg(cfg)
    init_worker(model_path)
