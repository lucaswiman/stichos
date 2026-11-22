"""Register the historical screenshots to native Fragment 3 CT coordinates."""
import json

import cv2
import numpy as np
import tifffile

from crackle_data import CACHE, FIGURES, OUT, PLANES


def enhance(image):
    lo, hi = np.percentile(image[image > 0], (1, 99))
    scaled = ((image.astype(np.float32) - lo) * (255 / (hi - lo))).clip(0, 255).astype("uint8")
    return cv2.createCLAHE(2.0, (12, 12)).apply(scaled)


def main():
    cv2.setNumThreads(3)
    cv2.setRNGSeed(294)
    detector = cv2.SIFT_create(nfeatures=20000, contrastThreshold=.02)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=60))
    sources = {}
    for name in FIGURES:
        im = cv2.imread(str(CACHE / "handmer" / f"{name}.png"), 0)
        kp, des = detector.detectAndCompute(enhance(im), None)
        sources[name] = (im.shape, np.float32([p.pt for p in kp]), des)
    best = {}
    for z in PLANES:
        im = tifffile.imread(CACHE / "3" / f"{z:02}.tif")
        for scale in (.25, .5):
            small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            kp, des = detector.detectAndCompute(enhance(small), None)
            target = np.float32([p.pt for p in kp])
            for name, (shape, points, ref) in sources.items():
                hits = [a for a, b in matcher.knnMatch(ref, des, k=2) if a.distance < .77 * b.distance]
                if len(hits) < 6:
                    continue
                xy = points[[h.queryIdx for h in hits]]
                uv = target[[h.trainIdx for h in hits]]
                matrix, ok = cv2.estimateAffinePartial2D(xy, uv, method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.5)
                if matrix is None:
                    continue
                ok = ok.ravel().astype(bool)
                if ok.sum() <= best.get(name, {}).get("inliers", 0):
                    continue
                native = matrix / scale
                h, w = shape
                bounds = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                errors = np.linalg.norm(xy[ok] @ matrix[:, :2].T + matrix[:, 2] - uv[ok], axis=1)
                best[name] = dict(inliers=int(ok.sum()), plane=z, native_affine=native.tolist(),
                                  median_error_native_px=float(np.median(errors)/scale),
                                  corners_native_xy=(bounds @ native[:, :2].T + native[:, 2]).tolist(),
                                  inlier_span_fraction=(np.ptp(xy[ok],axis=0)/[w,h]).tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "registration.json").write_text(json.dumps(best, indent=2) + "\n")
    print({k:(v["inliers"],v["plane"],v["corners_native_xy"][0]) for k,v in best.items()})


if __name__ == "__main__":
    main()
