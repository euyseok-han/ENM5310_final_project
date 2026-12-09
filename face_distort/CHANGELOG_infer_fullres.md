# infer.py --full-res (opt-in, default behaviour unchanged)

`python face_distort\train\infer.py ... --full-res` additionally writes
`<stem>_fullres.png` and `<stem>_full_before_after_fullres.png`; every existing output is
still written exactly as before.

How: the predicted crop-space flow (after --strength / --adapt, and the same
`flow_validity_weight` attenuation as before) is multiplied by the same face-feather mask
paste_back uses (so displacement -> 0 outside the face; no image blending, no ghosting),
sampled into ORIGINAL-photo pixels through `al["M"]` (cubic), converted to an original-space
vector with A^-1 (A = linear part of M), and the ORIGINAL photo is remapped ONCE with
cv2.remap (cubic, BORDER_REFLECT). The 256px output and the refine head are not used on this
path (geometry only, like --no-refine). Zero flow == the original photo bit-identically.

Files: train/infer.py (new `fullres_alpha`, `fullres_warp`, flag `--full-res`),
tests/test_infer_fullres.py.
