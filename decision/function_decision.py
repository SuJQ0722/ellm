import csv
import json
import math
import os
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.csv_writer import write_data_csv


@dataclass
class DecisionStats:
    horizon_hours: float
    step_minutes: int
    steps: int
    window_hours: float
    window_rows: int
    capacity_kwh: float
    soc_initial_kwh: float
    soc_final_kwh: float
    p_max_kw: float
    objective: str


@dataclass
class DecisionOutput:
    ok: bool
    message: str
    filename: str = ""
    csv_text: str = ""
    warnings: List[str] = field(default_factory=list)
    stats: Optional[DecisionStats] = None


@dataclass
class MicrogridConfig:
    mg_id: str
    node_ids: List[int]
    storage_node_id: Optional[int]
    storage_capacity_kwh: float
    storage_rated_power_kw: float
    renewable_node_ids: List[int]
    dispatchable_node_ids: List[int]
    load_node_ids: List[int]
    tie_lines: List[Tuple[str, int, int]]


@dataclass
class MicrogridTimeSeries:
    mg_id: str
    steps: int
    dt_h: float
    datetimes: List[str]
    total_load_kw: List[float]
    renewable_gen_kw: List[float]
    dispatchable_gen_kw: List[float]
    price: List[float]
    net_load_kw: List[float]
    soc_initial_kwh: float


@dataclass
class MicrogridDecision:
    mg_id: str
    battery_power_kw: List[float]
    soc_kwh: List[float]
    grid_power_kw: List[float]
    exchange_kw: List[float]
    local_cost: float


@dataclass
class MultiMGDecisionOutput:
    ok: bool
    message: str
    mg_decisions: List[MicrogridDecision] = field(default_factory=list)
    exchanges: Dict[str, List[float]] = field(default_factory=dict)
    system_pcc_kw: List[float] = field(default_factory=list)
    filenames: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Optional[Dict] = None


def _safe_float(value: object) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [row for row in reader if row]


def _extract_hour_value(row: Dict[str, str]) -> Optional[float]:
    hour = _safe_float(row.get("Hour") or row.get("时间_小时"))
    if hour is not None:
        return hour
    period = _safe_float(row.get("Period") or row.get("时间_时段"))
    if period is not None:
        return period - 1.0
    return None


def _infer_history_step_minutes(rows: List[Dict[str, str]]) -> int:
    diffs: List[float] = []
    prev: Optional[float] = None
    for row in rows[-256:]:
        hour = _extract_hour_value(row)
        if hour is None:
            continue
        if prev is not None:
            diff_h = hour - prev
            if diff_h > 0:
                diffs.append(diff_h * 60.0)
        prev = hour
    if not diffs:
        return 1
    diffs.sort()
    return max(1, int(round(diffs[len(diffs) // 2])))


def _resample_history_rows(rows: List[Dict[str, str]], target_step_minutes: int) -> List[Dict[str, str]]:
    if not rows:
        return rows
    actual_step = _infer_history_step_minutes(rows)
    if actual_step >= target_step_minutes:
        return rows
    if target_step_minutes % actual_step != 0:
        return rows

    group_size = int(round(target_step_minutes / actual_step))
    if group_size <= 1:
        return rows

    usable = len(rows) - (len(rows) % group_size)
    if usable <= 0:
        return rows

    result: List[Dict[str, str]] = []
    for start in range(0, usable, group_size):
        chunk = rows[start : start + group_size]
        last = chunk[-1]

        def _avg(key: str) -> str:
            values = [_safe_float(item.get(key)) for item in chunk]
            clean = [float(v) for v in values if v is not None]
            if not clean:
                return ""
            avg = sum(clean) / len(clean)
            return f"{avg:.6f}".rstrip("0").rstrip(".")

        result.append(
            {
                "Datetime": str(last.get("Datetime", "")),
                "Hour": str(last.get("Hour") or last.get("时间_小时", "")),
                "Period": str(last.get("Period") or last.get("时间_时段", "")),
                "PV_kW": _avg("PV_kW") or _avg("光伏出力_kW"),
                "Load_kW": _avg("Load_kW") or _avg("负荷消耗_kW"),
                "Price_CNY_kWh": _avg("Price_CNY_kWh") or _avg("实时电价_元/kWh"),
            }
        )
    return result


def _parse_hour(text: str) -> Optional[float]:
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None
    if s.replace(".", "", 1).isdigit():
        return float(s)
    if ":" in s:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M"):
            try:
                dt = datetime.strptime(s, fmt)
                return float(dt.hour) + float(dt.minute) / 60.0
            except ValueError:
                continue
        parts = s.split(":")
        if len(parts) == 2:
            h = _safe_float(parts[0])
            m = _safe_float(parts[1])
            if h is None or m is None:
                return None
            return float(h) + float(m) / 60.0
    return None


def _build_time_of_day_price_map(history_rows: List[Dict[str, str]]) -> Tuple[Dict[float, float], List[str]]:
    warnings: List[str] = []
    buckets: Dict[float, List[float]] = {}

    for r in history_rows:
        hour = _extract_hour_value(r)
        if hour is None:
            continue
        hour = float(hour) % 24.0
        price = _safe_float(r.get("Price_CNY_kWh") or r.get("实时电价_元/kWh"))
        if price is None:
            continue
        buckets.setdefault(float(hour), []).append(float(price))

    if not buckets:
        warnings.append("Historical data missing Price_CNY_kWh, price defaults to 0")
        return {}, warnings

    price_map = {k: (sum(v) / len(v)) for k, v in buckets.items() if v}
    return price_map, warnings


def _nearest_lookup(map_: Dict[float, float], hour: float, default: float = 0.0) -> float:
    if not map_:
        return default
    keys = list(map_.keys())
    nearest = min(keys, key=lambda k: abs(k - hour))
    return float(map_.get(nearest, default))


def _format_num(x: float, digits: int = 6) -> str:
    return f"{x:.{digits}f}".rstrip("0").rstrip(".")


def _normalize_objective(objective: Optional[str]) -> str:
    normalized = str(objective or "economic").strip().lower()
    if normalized in {"economic", "economy", "cost", "经济优先"}:
        return "economic"
    if normalized in {"low_carbon", "carbon", "低碳优先"}:
        return "low_carbon"
    if normalized in {"load_priority", "reliability", "满足负荷优先"}:
        return "load_priority"
    return "economic"


def _objective_label(objective: str) -> str:
    labels = {
        "economic": "economic priority",
        "low_carbon": "low carbon priority",
        "load_priority": "load priority",
    }
    return labels.get(objective, objective)


def _dp_optimize_storage(
    *,
    load_kw: List[float],
    pv_kw: List[float],
    price: List[float],
    dt_h: float,
    soc_min_kwh: float,
    soc_max_kwh: float,
    soc0_kwh: float,
    socT_kwh: float,
    p_max_kw: float,
    soc_step_kwh: float,
    objective: str = "economic",
    power_step_kw: float = 1.0,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Minimize total grid cost: sum(grid_kW * price * dt_h)
    where grid_kW = (load - pv) - p_batt (p_batt>0 discharge).
    """
    steps = min(len(load_kw), len(pv_kw), len(price))
    if steps <= 0:
        return [], [], []

    soc_step = soc_step_kwh
    if soc_step <= 0:
        raise ValueError("invalid soc step")

    def to_idx(soc: float) -> int:
        return int(round((soc - soc_min_kwh) / soc_step))

    n_states = int(round((soc_max_kwh - soc_min_kwh) / soc_step)) + 1
    if n_states <= 1:
        raise ValueError("invalid soc bounds")

    # DP over SOC states: cost[t][i] = min cost up to time t with SOC index i
    inf = 1e30
    cost = [inf] * n_states
    prev_idx: List[List[int]] = [[-1] * n_states for _ in range(steps)]
    prev_p: List[List[float]] = [[0.0] * n_states for _ in range(steps)]

    i0 = max(0, min(n_states - 1, to_idx(soc0_kwh)))
    cost[i0] = 0.0

    for t in range(steps):
        next_cost = [inf] * n_states
        net = float(load_kw[t]) - float(pv_kw[t])
        pr = float(price[t])

        for i in range(n_states):
            base = cost[i]
            if base >= inf / 2:
                continue
            soc = soc_min_kwh + i * soc_step

            # Feasible power bounds from SOC + power limit
            p_min = max(-p_max_kw, -(soc_max_kwh - soc) / dt_h)
            p_max = min(p_max_kw, (soc - soc_min_kwh) / dt_h)

            p = math.ceil(p_min / power_step_kw) * power_step_kw
            while p <= p_max + 1e-9:
                soc_next = soc - p * dt_h
                j = int(round((soc_next - soc_min_kwh) / soc_step))
                if 0 <= j < n_states:
                    grid = net - p
                    import_grid = max(grid, 0.0)
                    export_grid = max(-grid, 0.0)
                    if objective == "low_carbon":
                        step_cost = (
                            import_grid * dt_h * 1.0
                            + export_grid * dt_h * 0.04
                            + abs(p) * dt_h * 0.012
                            + pr * import_grid * dt_h * 0.15
                        )
                    elif objective == "load_priority":
                        step_cost = (
                            (import_grid ** 2) * dt_h * 0.012
                            + import_grid * dt_h * 0.08
                            + abs(p) * dt_h * 0.01
                            - min(export_grid, 40.0) * dt_h * 0.004
                        )
                    else:
                        step_cost = grid * pr * dt_h + abs(p) * dt_h * 0.003
                    cand = base + step_cost
                    if cand < next_cost[j]:
                        next_cost[j] = cand
                        prev_idx[t][j] = i
                        prev_p[t][j] = float(p)
                p += power_step_kw

        cost = next_cost

    iT = max(0, min(n_states - 1, to_idx(socT_kwh)))
    if cost[iT] >= inf / 2:
        # If exact terminal SOC isn't reachable due to discretization, pick nearest.
        best_i = min(range(n_states), key=lambda i: cost[i])
    else:
        best_i = iT

    # Backtrack
    p_schedule: List[float] = [0.0] * steps
    soc_schedule: List[float] = [0.0] * steps
    grid_schedule: List[float] = [0.0] * steps

    j = best_i
    soc = soc_min_kwh + j * soc_step
    for t in range(steps - 1, -1, -1):
        i = prev_idx[t][j]
        p = prev_p[t][j]
        if i < 0:
            i = j
            p = 0.0
        soc_prev = soc_min_kwh + i * soc_step
        # Forwards definition: soc_next = soc_prev - p*dt
        p_schedule[t] = float(p)
        soc_schedule[t] = float(soc_prev - p * dt_h)
        grid_schedule[t] = (float(load_kw[t]) - float(pv_kw[t])) - float(p)
        j = i
        soc = soc_prev

    return p_schedule, soc_schedule, grid_schedule


def build_market_decision_12h(
    *,
    data_dir: str,
    history_file: str = "vpp_24h15min_data.csv",
    load_forecast_file: str = "output/Load_forecast_12h.csv",
    pv_forecast_file: str = "output/PV_forecast_12h.csv",
    output_file: str = "output/Market_decision_12h.csv",
    horizon_hours: float = 12.0,
    step_minutes: int = 15,
    window_hours: float = 24.0,
    capacity_kwh: float = 200.0,
    soc_initial_kwh: Optional[float] = None,
    soc_final_kwh: Optional[float] = None,
    p_max_kw: float = 100.0,
    objective: str = "economic",
) -> DecisionOutput:
    warnings: List[str] = []
    objective = _normalize_objective(objective)
    if step_minutes <= 0 or 60 % step_minutes != 0:
        return DecisionOutput(ok=False, message="step_minutes must divide 60 evenly (e.g. 15)")
    if horizon_hours <= 0:
        return DecisionOutput(ok=False, message="horizon_hours must be > 0")
    if capacity_kwh <= 0:
        return DecisionOutput(ok=False, message="capacity_kwh must be > 0")
    if p_max_kw <= 0:
        return DecisionOutput(ok=False, message="p_max_kw must be > 0")

    dt_h = step_minutes / 60.0
    steps = int(round(horizon_hours / dt_h))
    history_path = os.path.join(data_dir, history_file)
    if not os.path.exists(history_path):
        return DecisionOutput(ok=False, message=f"History file not found: {history_file}")

    load_path = os.path.join(data_dir, load_forecast_file)
    pv_path = os.path.join(data_dir, pv_forecast_file)
    if not os.path.exists(load_path):
        return DecisionOutput(ok=False, message=f"Load forecast not found: {load_forecast_file}")
    if not os.path.exists(pv_path):
        return DecisionOutput(ok=False, message=f"PV forecast not found: {pv_forecast_file}")

    try:
        history_rows_all = _read_csv_rows(history_path)
        history_step_minutes = _infer_history_step_minutes(history_rows_all)
        raw_window_rows = int(round(window_hours * 60.0 / history_step_minutes))
        history_rows_raw = history_rows_all[-raw_window_rows:] if len(history_rows_all) > raw_window_rows else history_rows_all
        history_rows = _resample_history_rows(history_rows_raw, step_minutes)
    except OSError as exc:
        return DecisionOutput(ok=False, message=f"History read failed: {exc}")

    if not history_rows:
        return DecisionOutput(ok=False, message="History data is empty")

    price_map, price_warnings = _build_time_of_day_price_map(history_rows)
    warnings.extend(price_warnings)

    # Determine last hour from history (time axis base)
    last = history_rows[-1]
    last_hour = _extract_hour_value(last)
    if last_hour is None:
        return DecisionOutput(ok=False, message="Cannot parse last time point from history (Hour/Period)")

    # Forecast series
    load_rows = _read_csv_rows(load_path)
    pv_rows = _read_csv_rows(pv_path)
    if not load_rows or not pv_rows:
        return DecisionOutput(ok=False, message="Forecast file is empty")

    aligned = min(steps, len(load_rows), len(pv_rows))
    if aligned <= 0:
        return DecisionOutput(ok=False, message="Forecast length insufficient")

    dts: List[str] = []
    load_kw: List[float] = []
    pv_kw: List[float] = []
    price: List[float] = []

    for i in range(aligned):
        dt_text = str(load_rows[i].get("Datetime", "")).strip()
        if not dt_text:
            dt_text = str(pv_rows[i].get("Datetime", "")).strip()
        dts.append(dt_text)

        lv = _safe_float(load_rows[i].get("Load_Forecast"))
        pv = _safe_float(pv_rows[i].get("PV_Forecast"))
        load_kw.append(float(lv or 0.0))
        pv_kw.append(float(pv or 0.0))

        h = _parse_hour(dt_text)
        if h is None:
            # fallback: use last_hour + step
            h = float(last_hour) + dt_h * (i + 1)
        tod = float(h) % 24.0
        price.append(_nearest_lookup(price_map, tod, default=0.0))

    default_soc = {
        "economic": capacity_kwh * 0.5,
        "low_carbon": capacity_kwh * 0.45,
        "load_priority": capacity_kwh * 0.72,
    }[objective]
    soc0 = float(soc_initial_kwh) if soc_initial_kwh is not None else default_soc
    socT = float(soc_final_kwh) if soc_final_kwh is not None else default_soc
    soc0 = min(max(soc0, 0.0), capacity_kwh)
    socT = min(max(socT, 0.0), capacity_kwh)

    p_schedule, soc_schedule, grid_schedule = _dp_optimize_storage(
        load_kw=load_kw,
        pv_kw=pv_kw,
        price=price,
        dt_h=dt_h,
        soc_min_kwh=0.0,
        soc_max_kwh=capacity_kwh,
        soc0_kwh=soc0,
        socT_kwh=socT,
        p_max_kw=p_max_kw,
        objective=objective,
        soc_step_kwh=1.0 if step_minutes <= 5 else 0.5,
        power_step_kw=5.0 if step_minutes <= 5 else 2.0,
    )

    # Build CSV
    headers = [
        "Datetime",
        "Load_Forecast_kW",
        "PV_Forecast_kW",
        "Price_yuan_per_kWh",
        "Net_Load_kW",
        "Battery_Power_kW",
        "SOC_kWh",
        "Grid_Power_kW",
        "Grid_Cost_yuan",
    ]
    lines = [",".join(headers)]
    for i in range(aligned):
        net = load_kw[i] - pv_kw[i]
        p = p_schedule[i]
        soc = soc_schedule[i]
        grid = grid_schedule[i]
        cost = grid * price[i] * dt_h
        lines.append(
            ",".join(
                [
                    dts[i],
                    _format_num(load_kw[i], 4),
                    _format_num(pv_kw[i], 4),
                    _format_num(price[i], 6),
                    _format_num(net, 4),
                    _format_num(p, 4),
                    _format_num(soc, 4),
                    _format_num(grid, 4),
                    _format_num(cost, 6),
                ]
            )
        )
    csv_text = "\n".join(lines)

    stats = DecisionStats(
        horizon_hours=horizon_hours,
        step_minutes=step_minutes,
        steps=aligned,
        window_hours=window_hours,
        window_rows=len(history_rows),
        capacity_kwh=capacity_kwh,
        soc_initial_kwh=soc0,
        soc_final_kwh=socT,
        p_max_kw=p_max_kw,
        objective=_objective_label(objective),
    )
    return DecisionOutput(ok=True, message="ok", filename=output_file, csv_text=csv_text, warnings=warnings, stats=stats)


def write_market_decision_12h(**kwargs) -> DecisionOutput:
    data_dir = kwargs.get("data_dir")
    if not data_dir:
        return DecisionOutput(ok=False, message="data_dir is required")
    result = build_market_decision_12h(**kwargs)
    if not result.ok:
        return result
    wr = write_data_csv(result.filename, result.csv_text, data_dir)
    if not wr.ok:
        return DecisionOutput(ok=False, message=wr.message, warnings=result.warnings, stats=result.stats)
    result.filename = wr.filename
    return result


# ---------------------------------------------------------------------------
# Multi-Microgrid Functions
# ---------------------------------------------------------------------------

_STORAGE_TYPES = {"StorageNode", "储能节点"}
_RENEWABLE_TYPES = {"PVNode", "WindNode", "光伏节点", "风电节点"}
_DISPATCHABLE_TYPES = {"DieselNode", "CHPNode", "柴油机节点", "CHP节点"}


def partition_topology(
    topology_path: str,
    cut_edges: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[MicrogridConfig], dict, List[str]]:
    if cut_edges is None:
        cut_edges = [(5, 6), (6, 26)]

    with open(topology_path, "r", encoding="utf-8") as f:
        topo = json.load(f)

    nodes_by_id: Dict[int, dict] = {n["id"]: n for n in topo["nodes"]}

    adj: Dict[int, List[int]] = {}
    cut_set = {(a, b) for a, b in cut_edges} | {(b, a) for a, b in cut_edges}
    for e in topo["edges"]:
        if e.get("isSwitch", False):
            continue
        s, t = int(e["source"]), int(e["target"])
        if (s, t) in cut_set:
            continue
        adj.setdefault(s, []).append(t)
        adj.setdefault(t, []).append(s)

    visited: set = set()
    components: List[List[int]] = []
    pcc_node = 1

    for start in sorted(nodes_by_id.keys()):
        if start == pcc_node or start in visited:
            continue
        queue = deque([start])
        comp: List[int] = []
        while queue:
            n = queue.popleft()
            if n in visited or n == pcc_node:
                continue
            visited.add(n)
            comp.append(n)
            for nb in adj.get(n, []):
                if nb not in visited and nb != pcc_node:
                    queue.append(nb)
        if comp:
            components.append(sorted(comp))

    labels = "ABCDEFGH"
    mg_configs: List[MicrogridConfig] = []
    mg_id_by_node: Dict[int, str] = {}

    for idx, comp in enumerate(components):
        mg_id = f"MG-{labels[idx]}" if idx < len(labels) else f"MG-{idx}"
        for nid in comp:
            mg_id_by_node[nid] = mg_id

    for idx, comp in enumerate(components):
        mg_id = f"MG-{labels[idx]}" if idx < len(labels) else f"MG-{idx}"
        storage_id: Optional[int] = None
        storage_cap = 0.0
        storage_power = 0.0
        renewable: List[int] = []
        dispatchable: List[int] = []
        load: List[int] = []

        for nid in comp:
            nd = nodes_by_id[nid]
            nt = nd.get("nodeType", "")
            if nt in _STORAGE_TYPES:
                storage_id = nid
                storage_cap = float(nd.get("storageCapacityKWh", 0))
                storage_power = float(nd.get("storageRatedPowerKw", 0))
            elif nt in _RENEWABLE_TYPES:
                renewable.append(nid)
            elif nt in _DISPATCHABLE_TYPES:
                dispatchable.append(nid)
            else:
                load.append(nid)

        ties: List[Tuple[str, int, int]] = []
        for a, b in cut_edges:
            if a in mg_id_by_node and b in mg_id_by_node:
                if mg_id_by_node[a] == mg_id and mg_id_by_node[b] != mg_id:
                    ties.append((mg_id_by_node[b], a, b))
                elif mg_id_by_node[b] == mg_id and mg_id_by_node[a] != mg_id:
                    ties.append((mg_id_by_node[a], b, a))

        mg_configs.append(MicrogridConfig(
            mg_id=mg_id,
            node_ids=comp,
            storage_node_id=storage_id,
            storage_capacity_kwh=storage_cap,
            storage_rated_power_kw=storage_power,
            renewable_node_ids=renewable,
            dispatchable_node_ids=dispatchable,
            load_node_ids=load,
            tie_lines=ties,
        ))

    return mg_configs, topo, []


def aggregate_mg_series(
    mg: MicrogridConfig,
    topo: dict,
    horizon_steps: int,
    step_minutes: int = 15,
    use_forecast: bool = True,
) -> MicrogridTimeSeries:
    nodes_by_id: Dict[int, dict] = {n["id"]: n for n in topo["nodes"]}
    system_series = topo.get("systemSeries", [])
    total_time_points = len(system_series)
    dt_h = step_minutes / 60.0
    steps = min(horizon_steps, total_time_points)

    datetimes: List[str] = []
    total_load: List[float] = [0.0] * steps
    renewable_gen: List[float] = [0.0] * steps
    dispatchable_gen: List[float] = [0.0] * steps
    price: List[float] = [0.0] * steps

    for t in range(steps):
        if t < len(system_series):
            ss = system_series[t]
            datetimes.append(str(ss.get("datetime", ss.get("time", ""))))
            price[t] = float(ss.get("priceYuanPerKWh", 0))
        else:
            datetimes.append("")

    all_data_nodes = mg.load_node_ids + mg.renewable_node_ids + mg.dispatchable_node_ids
    if mg.storage_node_id is not None:
        all_data_nodes.append(mg.storage_node_id)

    for nid in all_data_nodes:
        nd = nodes_by_id.get(nid)
        if nd is None:
            continue
        series = nd.get("series", {})
        forecast = series.get("dayAheadForecast", {})
        nt = nd.get("nodeType", "")

        if use_forecast and forecast:
            load_arr = forecast.get("loadKw", series.get("loadKw", []))
            gen_arr = forecast.get("generationKw", series.get("generationKw", []))
        else:
            load_arr = series.get("loadKw", [])
            gen_arr = series.get("generationKw", [])

        for t in range(steps):
            lv = float(load_arr[t]) if t < len(load_arr) else 0.0
            gv = float(gen_arr[t]) if t < len(gen_arr) else 0.0

            if nt in _STORAGE_TYPES:
                pass
            elif nt in _RENEWABLE_TYPES:
                renewable_gen[t] += gv
            elif nt in _DISPATCHABLE_TYPES:
                dispatchable_gen[t] += gv
            else:
                total_load[t] += lv

    net_load = [total_load[t] - renewable_gen[t] - dispatchable_gen[t] for t in range(steps)]

    soc_init_kwh = 0.0
    if mg.storage_node_id is not None:
        nd = nodes_by_id.get(mg.storage_node_id)
        if nd:
            soc_pct_arr = nd.get("series", {}).get("socPct", [])
            if soc_pct_arr and soc_pct_arr[0] is not None:
                soc_init_kwh = float(soc_pct_arr[0]) / 100.0 * mg.storage_capacity_kwh

    return MicrogridTimeSeries(
        mg_id=mg.mg_id,
        steps=steps,
        dt_h=dt_h,
        datetimes=datetimes,
        total_load_kw=total_load,
        renewable_gen_kw=renewable_gen,
        dispatchable_gen_kw=dispatchable_gen,
        price=price,
        net_load_kw=net_load,
        soc_initial_kwh=soc_init_kwh,
    )


def _coordinate_exchange(
    mg_decisions: List[MicrogridDecision],
    mg_configs: List[MicrogridConfig],
    steps: int,
    tie_capacity_kw: float,
    price: List[float],
    dt_h: float,
) -> Tuple[Dict[str, List[float]], List[float]]:
    mg_map = {d.mg_id: d for d in mg_decisions}
    cfg_map = {c.mg_id: c for c in mg_configs}

    tie_pairs: List[Tuple[str, str]] = []
    seen: set = set()
    for cfg in mg_configs:
        for neighbor_id, _, _ in cfg.tie_lines:
            pair = tuple(sorted([cfg.mg_id, neighbor_id]))
            if pair not in seen:
                seen.add(pair)
                tie_pairs.append(pair)

    exchanges: Dict[str, List[float]] = {}
    for a, b in tie_pairs:
        key = f"{a}_to_{b}"
        exchanges[key] = [0.0] * steps

    for d in mg_decisions:
        d.exchange_kw = [0.0] * steps

    for t in range(steps):
        for a, b in tie_pairs:
            da = mg_map.get(a)
            db = mg_map.get(b)
            if da is None or db is None:
                continue
            residual_a = da.grid_power_kw[t] - da.exchange_kw[t]
            residual_b = db.grid_power_kw[t] - db.exchange_kw[t]

            # a has surplus (residual < 0), b has deficit (residual > 0) or vice versa
            if residual_a < -1e-6 and residual_b > 1e-6:
                flow = min(abs(residual_a), residual_b, tie_capacity_kw)
                exchanges[f"{a}_to_{b}"][t] = flow
                da.exchange_kw[t] += flow
                db.exchange_kw[t] -= flow
            elif residual_b < -1e-6 and residual_a > 1e-6:
                flow = min(abs(residual_b), residual_a, tie_capacity_kw)
                exchanges[f"{a}_to_{b}"][t] = -flow
                da.exchange_kw[t] -= flow
                db.exchange_kw[t] += flow

    pcc = [0.0] * steps
    for t in range(steps):
        total = 0.0
        for d in mg_decisions:
            total += d.grid_power_kw[t] - d.exchange_kw[t]
        pcc[t] = total

    for d in mg_decisions:
        cost = 0.0
        for t in range(steps):
            net_grid = d.grid_power_kw[t] - d.exchange_kw[t]
            cost += max(net_grid, 0.0) * price[t] * dt_h
            cost -= max(-net_grid, 0.0) * price[t] * dt_h * 0.5
        d.local_cost = cost

    return exchanges, pcc


def build_multi_mg_decision_12h(
    *,
    data_dir: str,
    topology_file: str = "33bus_topology_dataset.json",
    horizon_hours: float = 12.0,
    step_minutes: int = 15,
    objective: str = "economic",
    cut_edges: Optional[List[Tuple[int, int]]] = None,
    tie_capacity_kw: float = 500.0,
    use_forecast: bool = True,
    output_prefix: str = "output/MG_decision_12h",
) -> MultiMGDecisionOutput:
    warnings: List[str] = []
    objective = _normalize_objective(objective)

    if step_minutes <= 0 or 60 % step_minutes != 0:
        return MultiMGDecisionOutput(ok=False, message="step_minutes must divide 60 evenly")
    if horizon_hours <= 0:
        return MultiMGDecisionOutput(ok=False, message="horizon_hours must be > 0")

    dt_h = step_minutes / 60.0
    horizon_steps = int(round(horizon_hours / dt_h))

    topo_path = os.path.join(data_dir, topology_file)
    if not os.path.exists(topo_path):
        return MultiMGDecisionOutput(ok=False, message=f"Topology file not found: {topology_file}")

    mg_configs, topo, part_warnings = partition_topology(topo_path, cut_edges)
    warnings.extend(part_warnings)

    if not mg_configs:
        return MultiMGDecisionOutput(ok=False, message="Topology partition failed: no microgrids found")

    mg_series_list: List[MicrogridTimeSeries] = []
    for cfg in mg_configs:
        ts = aggregate_mg_series(cfg, topo, horizon_steps, step_minutes, use_forecast)
        mg_series_list.append(ts)

    mg_decisions: List[MicrogridDecision] = []
    steps = min(ts.steps for ts in mg_series_list)

    for cfg, ts in zip(mg_configs, mg_series_list):
        if cfg.storage_capacity_kwh > 0 and cfg.storage_rated_power_kw > 0:
            soc0 = ts.soc_initial_kwh
            default_soc = {
                "economic": cfg.storage_capacity_kwh * 0.5,
                "low_carbon": cfg.storage_capacity_kwh * 0.45,
                "load_priority": cfg.storage_capacity_kwh * 0.72,
            }[objective]
            if soc0 <= 0:
                soc0 = default_soc
            socT = default_soc

            p_sched, soc_sched, grid_sched = _dp_optimize_storage(
                load_kw=ts.net_load_kw[:steps],
                pv_kw=[0.0] * steps,
                price=ts.price[:steps],
                dt_h=dt_h,
                soc_min_kwh=0.0,
                soc_max_kwh=cfg.storage_capacity_kwh,
                soc0_kwh=soc0,
                socT_kwh=socT,
                p_max_kw=cfg.storage_rated_power_kw,
                objective=objective,
                soc_step_kwh=max(1.0, cfg.storage_capacity_kwh / 800),
                power_step_kw=max(2.0, cfg.storage_rated_power_kw / 40),
            )

            mg_decisions.append(MicrogridDecision(
                mg_id=cfg.mg_id,
                battery_power_kw=p_sched,
                soc_kwh=soc_sched,
                grid_power_kw=grid_sched,
                exchange_kw=[0.0] * steps,
                local_cost=0.0,
            ))
        else:
            mg_decisions.append(MicrogridDecision(
                mg_id=cfg.mg_id,
                battery_power_kw=[0.0] * steps,
                soc_kwh=[0.0] * steps,
                grid_power_kw=ts.net_load_kw[:steps],
                exchange_kw=[0.0] * steps,
                local_cost=0.0,
            ))

    price_vec = mg_series_list[0].price[:steps]
    exchanges, pcc = _coordinate_exchange(
        mg_decisions, mg_configs, steps, tie_capacity_kw, price_vec, dt_h,
    )

    filenames: List[str] = []
    ts_map = {ts.mg_id: ts for ts in mg_series_list}

    for d in mg_decisions:
        ts = ts_map[d.mg_id]
        headers = [
            "Datetime", "Load_kW", "Renewable_kW", "Dispatchable_kW",
            "Net_Load_kW", "Battery_Power_kW", "SOC_kWh",
            "Exchange_kW", "Grid_Power_kW", "Grid_Cost_yuan",
        ]
        lines = [",".join(headers)]
        for t in range(steps):
            net_grid = d.grid_power_kw[t] - d.exchange_kw[t]
            cost_t = net_grid * price_vec[t] * dt_h
            lines.append(",".join([
                ts.datetimes[t],
                _format_num(ts.total_load_kw[t], 4),
                _format_num(ts.renewable_gen_kw[t], 4),
                _format_num(ts.dispatchable_gen_kw[t], 4),
                _format_num(ts.net_load_kw[t], 4),
                _format_num(d.battery_power_kw[t], 4),
                _format_num(d.soc_kwh[t], 4),
                _format_num(d.exchange_kw[t], 4),
                _format_num(net_grid, 4),
                _format_num(cost_t, 6),
            ]))
        csv_text = "\n".join(lines)
        fname = f"{output_prefix}_{d.mg_id.replace('-', '')}.csv"
        filenames.append((fname, csv_text))

    sys_headers = ["Datetime", "Price_yuan_per_kWh"]
    for d in mg_decisions:
        sys_headers.append(f"{d.mg_id}_Grid_kW")
    ex_keys = sorted(exchanges.keys())
    sys_headers.extend(ex_keys)
    sys_headers.extend(["PCC_Import_kW", "Total_Cost_yuan"])

    sys_lines = [",".join(sys_headers)]
    total_cost = 0.0
    for t in range(steps):
        row = [mg_series_list[0].datetimes[t], _format_num(price_vec[t], 6)]
        for d in mg_decisions:
            row.append(_format_num(d.grid_power_kw[t] - d.exchange_kw[t], 4))
        for ek in ex_keys:
            row.append(_format_num(exchanges[ek][t], 4))
        row.append(_format_num(pcc[t], 4))
        step_cost = max(pcc[t], 0.0) * price_vec[t] * dt_h
        total_cost += step_cost
        row.append(_format_num(step_cost, 6))
        sys_lines.append(",".join(row))

    sys_fname = f"{output_prefix}_system.csv"
    filenames.append((sys_fname, "\n".join(sys_lines)))

    total_exchange_kwh = 0.0
    for ek in ex_keys:
        total_exchange_kwh += sum(abs(v) * dt_h for v in exchanges[ek])

    stats = {
        "microgrids": len(mg_configs),
        "horizon_hours": horizon_hours,
        "step_minutes": step_minutes,
        "steps": steps,
        "objective": _objective_label(objective),
        "total_grid_cost_yuan": round(total_cost, 2),
        "total_exchange_kwh": round(total_exchange_kwh, 2),
        "pcc_peak_import_kw": round(max(pcc), 2) if pcc else 0,
        "per_mg": [
            {
                "mg_id": d.mg_id,
                "nodes": cfg.node_ids,
                "storage_kwh": cfg.storage_capacity_kwh,
                "local_cost_yuan": round(d.local_cost, 2),
            }
            for d, cfg in zip(mg_decisions, mg_configs)
        ],
    }

    return MultiMGDecisionOutput(
        ok=True,
        message="ok",
        mg_decisions=mg_decisions,
        exchanges=exchanges,
        system_pcc_kw=pcc,
        filenames=[f for f, _ in filenames],
        warnings=warnings,
        stats=stats,
    ), filenames


def write_multi_mg_decision_12h(**kwargs) -> MultiMGDecisionOutput:
    data_dir = kwargs.pop("data_dir", None)
    if not data_dir:
        return MultiMGDecisionOutput(ok=False, message="data_dir is required")
    result_tuple = build_multi_mg_decision_12h(data_dir=data_dir, **kwargs)
    if isinstance(result_tuple, tuple):
        result, file_pairs = result_tuple
    else:
        return result_tuple
    if not result.ok:
        return result

    written_files: List[str] = []
    for fname, csv_text in file_pairs:
        wr = write_data_csv(fname, csv_text, data_dir)
        if not wr.ok:
            result.warnings.append(f"Write failed: {fname}: {wr.message}")
        else:
            written_files.append(wr.filename)
    result.filenames = written_files
    return result
