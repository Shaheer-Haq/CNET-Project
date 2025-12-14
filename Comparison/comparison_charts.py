import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------- CONFIG --------------------

# Paths to history CSVs exported by your training scripts
BASELINE_HISTORY = Path("baseline_history.csv")
IMPROVED_HISTORY = Path("improved_history.csv")


BASELINE_VAL_ACC = 0.713936448097229 
BASELINE_TEST_ACC = 0.644536018371582

IMPROVED_VAL_ACC = 0.8520782589912415    
IMPROVED_TEST_ACC = 0.906593382358551   

OUTPUT_DIR = Path("comparison_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------- LOAD HISTORIES --------------------

def load_history(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"History file not found: {path}")
    df = pd.read_csv(path)
    if "epoch" not in df.columns:
        df.insert(0, "epoch", range(1, len(df) + 1))
    return df

baseline_hist = load_history(BASELINE_HISTORY)
improved_hist = load_history(IMPROVED_HISTORY)

# -------------------- BASIC STATS --------------------

def summarize_history(df: pd.DataFrame, name: str) -> dict:
    best_val_idx = df["val_accuracy"].idxmax()
    return {
        "name": name,
        "best_epoch": int(df.loc[best_val_idx, "epoch"]),
        "best_val_acc": float(df.loc[best_val_idx, "val_accuracy"]),
        "final_train_acc": float(df["accuracy"].iloc[-1]),
        "final_val_acc": float(df["val_accuracy"].iloc[-1]),
        "final_train_loss": float(df["loss"].iloc[-1]),
        "final_val_loss": float(df["val_loss"].iloc[-1]),
    }

baseline_summary = summarize_history(baseline_hist, "Baseline CNN")
improved_summary = summarize_history(improved_hist, "Improved CNN++")

# Attach test/val metrics from logs
baseline_summary["reported_val_acc"] = BASELINE_VAL_ACC
baseline_summary["reported_test_acc"] = BASELINE_TEST_ACC
improved_summary["reported_val_acc"] = IMPROVED_VAL_ACC
improved_summary["reported_test_acc"] = IMPROVED_TEST_ACC

summary_df = pd.DataFrame([baseline_summary, improved_summary])
summary_path = OUTPUT_DIR / "model_comparison_summary.csv"
summary_df.to_csv(summary_path, index=False)
print("Saved comparison table to:", summary_path)

# -------------------- PLOTS --------------------

# Accuracy curves
plt.figure(figsize=(8, 4))
plt.plot(baseline_hist["epoch"], baseline_hist["accuracy"], label="Baseline train_acc", alpha=0.7)
plt.plot(baseline_hist["epoch"], baseline_hist["val_accuracy"], label="Baseline val_acc", alpha=0.7)
plt.plot(improved_hist["epoch"], improved_hist["accuracy"], label="Improved train_acc", alpha=0.9)
plt.plot(improved_hist["epoch"], improved_hist["val_accuracy"], label="Improved val_acc", alpha=0.9)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Baseline vs Improved – Accuracy")
plt.legend()
plt.tight_layout()
acc_plot = OUTPUT_DIR / "baseline_vs_improved_accuracy.png"
plt.savefig(acc_plot, dpi=150)
plt.close()
print("Saved accuracy comparison plot to:", acc_plot)

# Loss curves
plt.figure(figsize=(8, 4))
plt.plot(baseline_hist["epoch"], baseline_hist["loss"], label="Baseline train_loss", alpha=0.7)
plt.plot(baseline_hist["epoch"], baseline_hist["val_loss"], label="Baseline val_loss", alpha=0.7)
plt.plot(improved_hist["epoch"], improved_hist["loss"], label="Improved train_loss", alpha=0.9)
plt.plot(improved_hist["epoch"], improved_hist["val_loss"], label="Improved val_loss", alpha=0.9)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Baseline vs Improved – Loss")
plt.legend()
plt.tight_layout()
loss_plot = OUTPUT_DIR / "baseline_vs_improved_loss.png"
plt.savefig(loss_plot, dpi=150)
plt.close()
print("Saved loss comparison plot to:", loss_plot)

# -------------------- PRINT SHORT SUMMARY --------------------

print("\n=== COMPARISON SUMMARY ===")
print(summary_df.to_string(index=False))
print("\nInterpretation:")
print("- Look at best_val_acc and reported_test_acc to show the improvement.")
print("  'The improved CNN++ architecture increases validation accuracy from "
      f"{BASELINE_VAL_ACC:.3f} to {IMPROVED_VAL_ACC:.3f} (+{(IMPROVED_VAL_ACC-BASELINE_VAL_ACC)*100:.1f} percentage points)'.")
print("  'The test accuracy improves from "
      f"{BASELINE_TEST_ACC:.3f} to {IMPROVED_TEST_ACC:.3f} (+{(IMPROVED_TEST_ACC-BASELINE_TEST_ACC)*100:.1f} percentage points)'.")