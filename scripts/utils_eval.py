import numpy as np, cv2

def hist_mae(img_a, img_b, bins=64):
    ha = cv2.calcHist([img_a],[0],None,[bins],[0,255]).ravel()
    hb = cv2.calcHist([img_b],[0],None,[bins],[0,255]).ravel()
    ha = ha / (ha.sum()+1e-8)
    hb = hb / (hb.sum()+1e-8)
    return np.mean(np.abs(ha - hb))

def bg_level(img, k=5):
    # avg of k darkest percentile
    vals = np.sort(img.ravel())
    n = max(1, len(vals)//k)
    return np.mean(vals[:n])

def score_pair(img_gen, img_real):
    g = cv2.cvtColor(img_gen, cv2.COLOR_RGB2GRAY)
    r = cv2.cvtColor(img_real, cv2.COLOR_RGB2GRAY)
    h = hist_mae(g, r, bins=64)
    b = abs(bg_level(g) - bg_level(r)) / 255.0
    return h + b
