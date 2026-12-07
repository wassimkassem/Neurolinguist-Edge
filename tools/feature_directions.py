"""Which way does each marker lean in the trained model?

For the cookie-theft ensemble (the task the device runs), every numeric feature is
moved to +1 SD and -1 SD of the training distribution with all others held at the
training mean; the change in the averaged P(dementia) across the four models gives the
direction. Features where the models disagree (2 of 4 or fewer) or the effect is tiny
(|dP| < 0.02) are marked 0 (no consistent direction). The result is pasted into
firmware/display.py as DIRECTION, so the device can colour each marker without any
backend change.

    python tools/feature_directions.py     (needs scikit-learn 1.8, xgboost 2.0.3)
"""
import json
import os
import warnings

import joblib
import numpy as np

warnings.filterwarnings("ignore")
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "classifier", "app", "models")
cfg = json.load(open(os.path.join(MODELS, "config.json")))
feats, num = cfg["cookie_features"], cfg["cookie_numeric"]
models = [joblib.load(os.path.join(MODELS, "cookie_{}.joblib".format(n)))
          for n in ("lr", "rf", "svm", "xgboost")]
base = np.zeros((1, len(feats)))


def probs(X):
    return np.array([m.predict_proba(X)[0, 1] for m in models])


out = {}
for j, f in enumerate(num):
    hi, lo = base.copy(), base.copy()
    hi[0, j], lo[0, j] = 1.0, -1.0
    ph, pl = probs(hi), probs(lo)
    d = ph.mean() - pl.mean()
    agree = int(np.sum(np.sign(ph - pl) == np.sign(d)))
    out[f] = 0 if (agree <= 2 or abs(d) < 0.02) else (1 if d > 0 else -1)
    print("{:34s} dP={:+.3f} agree {}/4 -> {:+d}".format(f, d, agree, out[f]))
print()
print("DIRECTION = {")
for f, v in out.items():
    print('    "{}": {},'.format(f, v))
print("}")
