import sys, glob, os, numpy as np
root = sys.argv[1]
pairs = [("one/sampled", "many/sampled_0"), ("one/repeat", "many/repeat_1")]
ok = 0; n = 0
for a, b in pairs:
    for fa in sorted(glob.glob(f"{root}/{a}/record/episodes/*.npz")):
        fb = f"{root}/{b}/record/episodes/{os.path.basename(fa)}"
        za, zb = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
        same = sorted(za.files) == sorted(zb.files) and all(
            za[k].shape == zb[k].shape and za[k].dtype == zb[k].dtype and za[k].tobytes() == zb[k].tobytes() for k in za.files)
        acts = [k for k in za.files if "action" in k]
        print(os.path.basename(fa), a, "same" if same else "DIFF", {k: za[k].shape for k in acts})
        n += 1; ok += same
print(f"{ok}/{n} identical byte for byte, all arrays")
