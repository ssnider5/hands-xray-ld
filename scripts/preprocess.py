import os, cv2, pandas as pd, numpy as np
from tqdm import tqdm

SRC = "data/metadata.csv"
OUT_DIR = "data/images_512"
os.makedirs(OUT_DIR, exist_ok=True)

def to_square_pad(img):
    h, w = img.shape[:2]
    m = max(h, w)
    top = (m - h) // 2
    bottom = m - h - top
    left = (m - w) // 2
    right = m - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REPLICATE)

def process_row(row):
    src_path = row["filepath"]
    img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(src_path)

    # convert to grayscale, then tile to 3ch (SD expects 3ch)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = to_square_pad(img)
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    img = np.stack([img, img, img], axis=2)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    out_rel = os.path.splitext(os.path.basename(src_path))[0] + "_512.png"
    out_path = os.path.join(OUT_DIR, out_rel)
    cv2.imwrite(out_path, img)
    return f"data/images_512/{out_rel}"

def main():
    df = pd.read_csv(SRC)
    out_paths = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        out_paths.append(process_row(r))
    df["preproc_path"] = out_paths
    df.to_csv(SRC, index=False)
    print("Saved:", SRC)

if __name__ == "__main__":
    main()
