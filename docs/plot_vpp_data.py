import json
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOPO = ROOT / "data" / "33bus_topology_dataset.json"
SEED = ROOT / "data" / "output" / "realtime_sim_seed.csv"
OUTPUT_PDF = ROOT / "docs" / "vpp_data_visualization.pdf"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.sans-serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "legend.framealpha": 0.85,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "load": "#E63946",
    "local_gen": "#2A9D8F",
    "renewable": "#6DB65B",
    "dispatchable": "#F4A261",
    "slack": "#457B9D",
    "net_load": "#264653",
    "pv_node": "#FF9F1C",
    "wind15": "#3A86FF",
    "wind27": "#7209B7",
    "diesel23": "#D62828",
    "diesel24": "#F77F00",
    "chp30": "#06D6A0",
    "storage16": "#118AB2",
    "storage29": "#8338EC",
    "price": "#E76F51",
    "price_da": "#A8DADC",
    "reactive": "#9B2226",
    "soc": "#023E8A",
    "da_load": "#E63946",
    "da_gen": "#2A9D8F",
    "da_renew": "#6DB65B",
    "seed_load": "#E63946",
    "seed_pv": "#2A9D8F",
    "seed_price": "#E76F51",
}


def load_topology():
    with open(TOPO, "r", encoding="utf-8") as f:
        return json.load(f)


def load_seed():
    rows = []
    with open(SEED, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def fmt_time(hours):
    h = int(hours)
    m = int((hours - h) * 60)
    return f"{h:02d}:{m:02d}"


def make_hour_formatter():
    def _fmt(x, _):
        h = int(x) % 24
        return f"{h:02d}:00"
    return ticker.FuncFormatter(_fmt)


def plot_system_overview(ax, series, hours):
    ax.fill_between(hours, 0, [s["totalLoadKw"] for s in series],
                     alpha=0.12, color=COLORS["load"])
    ax.plot(hours, [s["totalLoadKw"] for s in series],
            color=COLORS["load"], label="Total Load")
    ax.plot(hours, [s["localGenerationKw"] for s in series],
            color=COLORS["local_gen"], label="Local Generation")
    ax.plot(hours, [s["renewableGenerationKw"] for s in series],
            color=COLORS["renewable"], label="Renewable Gen", ls="--")
    ax.plot(hours, [s["dispatchableGenerationKw"] for s in series],
            color=COLORS["dispatchable"], label="Dispatchable Gen", ls="-.")
    ax.plot(hours, [s["netLoadKw"] for s in series],
            color=COLORS["net_load"], label="Net Load (Grid Import)", lw=1.6)
    ax.set_ylabel("Power (kW)")
    ax.set_title("(a) System Power Balance — 24h Profile")
    ax.legend(loc="upper left", ncol=2)
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_renewable_detail(ax, topo, hours):
    nodes_by_id = {n["id"]: n for n in topo["nodes"]}

    n21 = nodes_by_id[21]["series"]["generationKw"]
    n15 = nodes_by_id[15]["series"]["generationKw"]
    n27 = nodes_by_id[27]["series"]["generationKw"]

    ax.plot(hours, n21, color=COLORS["pv_node"], label="Node 21 — PV (465 kW)")
    ax.plot(hours, n15, color=COLORS["wind15"], label="Node 15 — Wind (251 kW)")
    ax.plot(hours, n27, color=COLORS["wind27"], label="Node 27 — Wind (375 kW)")
    ax.fill_between(hours, 0, n21, alpha=0.10, color=COLORS["pv_node"])
    ax.set_ylabel("Power (kW)")
    ax.set_title("(b) Renewable Generation by Node")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_dispatchable_detail(ax, topo, hours):
    nodes_by_id = {n["id"]: n for n in topo["nodes"]}

    n23 = nodes_by_id[23]["series"]["generationKw"]
    n24 = nodes_by_id[24]["series"]["generationKw"]
    n30 = nodes_by_id[30]["series"]["generationKw"]

    ax.plot(hours, n23, color=COLORS["diesel23"], label="Node 23 — Diesel (225 kW)")
    ax.plot(hours, n24, color=COLORS["diesel24"], label="Node 24 — Diesel (237 kW)")
    ax.plot(hours, n30, color=COLORS["chp30"], label="Node 30 — CHP (392 kW)")
    ax.set_ylabel("Power (kW)")
    ax.set_title("(c) Dispatchable Generation by Node")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_storage_soc(ax, topo, hours):
    nodes_by_id = {n["id"]: n for n in topo["nodes"]}

    soc16 = nodes_by_id[16]["series"]["socPct"]
    soc29 = nodes_by_id[29]["series"]["socPct"]

    ax.plot(hours, soc16, color=COLORS["storage16"], label="Node 16 — Storage A (720 kWh)", lw=1.8)
    ax.plot(hours, soc29, color=COLORS["storage29"], label="Node 29 — Storage B (880 kWh)", lw=1.8)
    ax.axhline(y=10, color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.axhline(y=95, color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.annotate("SOC min=10%", xy=(23.5, 12), fontsize=6.5, color="gray", ha="right")
    ax.annotate("SOC max=95%", xy=(23.5, 92), fontsize=6.5, color="gray", ha="right")
    ax.set_ylabel("SOC (%)")
    ax.set_title("(d) Energy Storage State of Charge")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_price(ax, series, hours):
    prices = [s["priceYuanPerKWh"] for s in series]
    da_prices = [s["dayAheadPriceYuanPerKWh"] for s in series]

    ax.fill_between(hours, 0, prices, alpha=0.15, color=COLORS["price"])
    ax.plot(hours, prices, color=COLORS["price"], label="Real-time Price", lw=1.6)
    ax.plot(hours, da_prices, color=COLORS["price_da"], label="Day-ahead Forecast", ls="--")

    peak_start, peak_end = 18, 22
    ax.axvspan(peak_start, peak_end, alpha=0.06, color="red")
    ax.annotate("Peak", xy=(20, max(prices)*0.95), fontsize=7, color="#c1121f",
                ha="center", style="italic")
    valley_start, valley_end = 0, 6
    ax.axvspan(valley_start, valley_end, alpha=0.06, color="blue")
    ax.annotate("Valley", xy=(3, min(prices)*1.1), fontsize=7, color="#1d3557",
                ha="center", style="italic")

    ax.set_ylabel("Price (CNY/kWh)")
    ax.set_title("(e) Electricity Price — Real-time vs Day-ahead")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_reactive_power(ax, series, hours):
    reactive_load = [s["totalReactiveLoadKvar"] for s in series]
    reactive_gen = [s["totalReactiveGenerationKvar"] for s in series]

    ax.plot(hours, reactive_load, color=COLORS["reactive"], label="Reactive Load (kvar)")
    ax.plot(hours, reactive_gen, color=COLORS["local_gen"], label="Reactive Generation (kvar)")
    ax.fill_between(hours, reactive_gen, reactive_load, alpha=0.10, color=COLORS["reactive"])
    ax.set_ylabel("Reactive Power (kvar)")
    ax.set_title("(f) Reactive Power Balance")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_forecast_vs_actual(ax, series, hours):
    actual_load = [s["totalLoadKw"] for s in series]
    da_load = [s["dayAheadTotalLoadKw"] for s in series]
    actual_gen = [s["localGenerationKw"] for s in series]
    da_gen = [s["dayAheadLocalGenerationKw"] for s in series]

    ax.plot(hours, actual_load, color=COLORS["load"], label="Actual Load", lw=1.4)
    ax.plot(hours, da_load, color=COLORS["load"], label="DA Forecast Load", ls="--", alpha=0.7)
    ax.plot(hours, actual_gen, color=COLORS["local_gen"], label="Actual Local Gen", lw=1.4)
    ax.plot(hours, da_gen, color=COLORS["local_gen"], label="DA Forecast Gen", ls="--", alpha=0.7)
    ax.set_ylabel("Power (kW)")
    ax.set_title("(g) Day-ahead Forecast vs Actual")
    ax.legend(loc="upper left", ncol=2)
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def plot_load_composition(ax, topo, hours):
    nodes_by_id = {n["id"]: n for n in topo["nodes"]}
    res_ids = [2,3,4,8,9,11,12,17,18,19,20,28,33]
    com_ids = [6,10,14,22,26]
    ind_ids = [7,13,25,31]
    ev_ids = [5]

    def agg(ids):
        return [sum(nodes_by_id[n]["series"]["loadKw"][t] for n in ids if n in nodes_by_id)
                for t in range(len(hours))]

    res = agg(res_ids)
    com = agg(com_ids)
    ind = agg(ind_ids)
    ev = agg(ev_ids)

    ax.stackplot(hours, ev, ind, com, res,
                 labels=["EV Charging", "Industrial", "Commercial", "Residential"],
                 colors=["#F72585", "#7209B7", "#4361EE", "#4CC9F0"],
                 alpha=0.75)
    ax.set_ylabel("Power (kW)")
    ax.set_title("(h) Load Composition by Type")
    ax.legend(loc="upper left", ncol=2)
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_formatter(make_hour_formatter())
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))


def main():
    topo = load_topology()
    series = topo["systemSeries"]
    hours = [s["hour"] for s in series]

    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    fig.suptitle("Virtual Power Plant — 33-Bus System Simulation Data Overview",
                 fontsize=14, fontweight="bold", y=0.995)

    plot_system_overview(axes[0, 0], series, hours)
    plot_renewable_detail(axes[0, 1], topo, hours)
    plot_dispatchable_detail(axes[1, 0], topo, hours)
    plot_storage_soc(axes[1, 1], topo, hours)
    plot_price(axes[2, 0], series, hours)
    plot_reactive_power(axes[2, 1], series, hours)
    plot_forecast_vs_actual(axes[3, 0], series, hours)
    plot_load_composition(axes[3, 1], topo, hours)

    for ax in axes.flat:
        ax.set_xlabel("Time of Day")

    fig.tight_layout(rect=[0, 0, 1, 0.985], h_pad=2.8, w_pad=2.5)

    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(OUTPUT_PDF)) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    print(f"PDF saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
