import os, pandas as pd

# path to YOUR csv (the one you showed)
SRC = "data/data.csv"   # <- change to your file name
IMG_ROOT = "data/images_raw"     # folder containing the JPGs
DST = "data/metadata.csv"

df = pd.read_csv(SRC)

# sanity checks / column rename
assert {"image_filename","score_avg","split"}.issubset(df.columns), \
    f"Missing required cols in {SRC}"

# build the filepath column the pipeline expects
df["filepath"] = df["image_filename"].apply(lambda fn: os.path.join(IMG_ROOT, fn))

# rename to pipeline schema
out = pd.DataFrame({
    "filepath": df["filepath"],
    "score": df["score_avg"],   # float/int score is fine
    "patient_id": df.get("exam_number", df.index),  # fallback if no patient id
    "split": df["split"].str.lower(),               # ensure lowercase
})

# optional: round scores for prompt stability (keep as float if you prefer)
# out["score"] = out["score"].round(1)

# write the metadata the rest of the scripts use
out.to_csv(DST, index=False)
print(f"Wrote {DST} with {len(out)} rows.")
missing = out[~out["filepath"].apply(os.path.exists)]
if len(missing):
    print("WARNING: Missing image files, first few:")
    print(missing.head())
