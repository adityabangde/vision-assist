import os, json, time, statistics as stats
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import Counter

# -----------------------
# Config
# -----------------------
MODEL_PATH = "best_model.keras"        # or final_model.keras
NORM_PATH  = "normalization.json"
CSV_PATH   = "carpet_hp.csv"           # example file

WARMUP_STEPS = 20      # warm-up iterations to stabilize timing
ITERATIONS   = 200     # number of windows to time (cap if you have fewer windows)
USE_PREDICT  = False   # False uses model(x, training=False) which is a bit leaner than model.predict

# Optional: set TF threading to control CPU parallelism (helps reproducibility)
tf.config.threading.set_intra_op_parallelism_threads(0)  # 0 lets TF decide
tf.config.threading.set_inter_op_parallelism_threads(0)
tf.config.run_functions_eagerly(False)

# -----------------------
# Load model & normalization (time it)
# -----------------------
t0 = time.perf_counter()
model = tf.keras.models.load_model(MODEL_PATH)
load_time = (time.perf_counter() - t0) * 1000.0  # ms

with open(NORM_PATH, "r") as f:
    norm = json.load(f)

mean = np.array(norm["mean"]).reshape(1,1,-1)
std  = np.array(norm["std"]).reshape(1,1,-1)
win_size = int(norm["win_size"])
stride   = int(norm["stride"])
classes  = norm["classes"]
channels = norm["channels"]

def zscore_apply(X):
    return (X - mean) / (std + 1e-8)

def make_windows(arr, win_size=200, stride=100):
    idxs = range(0, max(0, arr.shape[0] - win_size + 1), stride)
    return np.stack([arr[i:i+win_size] for i in idxs if i+win_size <= arr.shape[0]], axis=0)

# -----------------------
# Preprocess (time it)
# -----------------------
t0 = time.perf_counter()
df = pd.read_csv(CSV_PATH)
X = df[channels].to_numpy(dtype=np.float32)
Xw = make_windows(X, win_size, stride)   # (N,200,C)
Xw = zscore_apply(Xw)
prep_time = (time.perf_counter() - t0) * 1000.0  # ms

num_windows = Xw.shape[0]
input_shape = Xw.shape[1:]
print(f"Model loaded in {load_time:.2f} ms")
print(f"Preprocessing done in {prep_time:.2f} ms → windows: {num_windows}, shape per window: {input_shape}")

if num_windows == 0:
    raise RuntimeError("No windows available. Check CSV length vs win/stride.")

# -----------------------
# Batch inference timing
# -----------------------
# Warm-up (batch)
_ = model(Xw[:min(num_windows, 8)], training=False)
if USE_PREDICT:
    _ = model.predict(Xw[:min(num_windows, 8)], verbose=0)

t0 = time.perf_counter()
if USE_PREDICT:
    probs = model.predict(Xw, batch_size=256, verbose=0)
else:
    probs = model(Xw, training=False).numpy()
batch_time = (time.perf_counter() - t0) * 1000.0  # ms
y_pred = probs.argmax(axis=1)
pred_labels = [classes[i] for i in y_pred]
maj = Counter(pred_labels).most_common(1)[0]

throughput_wps = (num_windows / (batch_time / 1000.0))  # windows per second
print(f"\nBATCH inference:")
print(f"  Time: {batch_time:.2f} ms for {num_windows} windows")
print(f"  Throughput: {throughput_wps:.1f} windows/sec")
print(f"  Majority class for {os.path.basename(CSV_PATH)}: {maj[0]} ({maj[1]} windows)")

# -----------------------
# Per-window latency timing
# -----------------------
# Cap how many we time to keep it quick
n_bench = min(num_windows, ITERATIONS)

# Warm-up (single-window)
x0 = np.expand_dims(Xw[0], 0)
for _ in range(WARMUP_STEPS):
    if USE_PREDICT:
        _ = model.predict(x0, verbose=0)
    else:
        _ = model(x0, training=False)

# Timed loop
lat_ms = []
for i in range(n_bench):
    x = np.expand_dims(Xw[i], 0)  # (1,200,C)
    t0 = time.perf_counter()
    if USE_PREDICT:
        _ = model.predict(x, verbose=0)
    else:
        _ = model(x, training=False)
    lat_ms.append((time.perf_counter() - t0) * 1000.0)

# Stats
def percentile(a, p): 
    return float(np.percentile(a, p)) if len(a) else float('nan')

print(f"\nPER-WINDOW latency over {n_bench} windows (after {WARMUP_STEPS} warm-ups):")
print(f"  mean: {np.mean(lat_ms):.3f} ms  |  std: {np.std(lat_ms):.3f} ms")
print(f"  p50 : {percentile(lat_ms, 50):.3f} ms")
print(f"  p90 : {percentile(lat_ms, 90):.3f} ms")
print(f"  p95 : {percentile(lat_ms, 95):.3f} ms")
print(f"  p99 : {percentile(lat_ms, 99):.3f} ms")
print(f"  max : {np.max(lat_ms):.3f} ms  |  min: {np.min(lat_ms):.3f} ms")

# -----------------------
# Real-time budget check (optional)
# -----------------------
FS = 200  # Hz (your sampling rate)
window_seconds = win_size / FS
print(f"\nReal-time budget for 1 window ({win_size} samples @ {FS} Hz): {window_seconds*1000:.1f} ms")
print("Meets real-time? ", "YES" if np.mean(lat_ms) < window_seconds*1000 else "NO")
