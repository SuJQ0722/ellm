import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["STIXGeneral"]
plt.rcParams["mathtext.fontset"] = "stix"

ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "vpp_24h15min_data.csv"
OUTPUT_PATH = ROOT_DIR / "docs" / "vpp_week_data.pdf"


def main():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.set_index("Datetime")

    start = df.index[0]
    end = start + pd.Timedelta(days=7)
    week = df[(df.index >= start) & (df.index < end)]

    week = week.resample("15min").mean()

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(week.index, week["Price_CNY_kWh"], color="#e74c3c", linewidth=0.8, marker=".", markersize=1.5)
    axes[0].set_ylabel("Price (CNY/kWh)", fontsize=11)
    axes[0].set_title("Electricity Price", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(week.index, week["PV_kW"], color="#f39c12", linewidth=0.8, marker=".", markersize=1.5)
    axes[1].set_ylabel("Power (kW)", fontsize=11)
    axes[1].set_title("PV Generation", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(week.index, week["Load_kW"], color="#3498db", linewidth=0.8, marker=".", markersize=1.5)
    axes[2].set_ylabel("Power (kW)", fontsize=11)
    axes[2].set_title("Load Demand", fontsize=12)
    axes[2].grid(True, alpha=0.3)

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[2].xaxis.set_major_locator(mdates.DayLocator())
    axes[2].set_xlabel("Date", fontsize=11)
    axes[2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
