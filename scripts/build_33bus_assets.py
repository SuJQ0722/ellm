import csv
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import xml.etree.ElementTree as ET


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "拓扑数据" / "拓扑数据"
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "output"
SYSTEM_CSV = DATA_DIR / "vpp_24h15min_data.csv"
TOPOLOGY_DATASET = DATA_DIR / "33bus_topology_dataset.json"
SUMMARY_JSON = DATA_DIR / "33bus_system_summary.json"
LOAD_FORECAST_CSV = OUTPUT_DIR / "Load_forecast_12h.csv"
PV_FORECAST_CSV = OUTPUT_DIR / "PV_forecast_12h.csv"
DECISION_CSV = OUTPUT_DIR / "Market_decision_12h.csv"

XLSX_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
PPT_NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def col_ref_to_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    value = 0
    for ch in letters:
        value = value * 26 + (ord(ch) - ord("A") + 1)
    return max(0, value - 1)


def parse_xlsx_tables(path: Path) -> Dict[str, List[Dict[str, str]]]:
    with zipfile.ZipFile(path) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", XLSX_NS):
                shared_strings.append("".join(node.text or "" for node in si.findall(".//main:t", XLSX_NS)))

        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels.findall("rel:Relationship", XLSX_NS)
        }

        tables: Dict[str, List[Dict[str, str]]] = {}
        for sheet in workbook.find("main:sheets", XLSX_NS):
            name = sheet.attrib["name"]
            rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = "xl/" + rel_map[rel_id]
            xml_root = ET.fromstring(zf.read(target))
            rows = xml_root.find("main:sheetData", XLSX_NS)
            raw_rows: List[List[str]] = []

            for row in rows.findall("main:row", XLSX_NS):
                values: Dict[int, str] = {}
                max_index = -1
                for cell in row.findall("main:c", XLSX_NS):
                    cell_ref = cell.attrib.get("r", "")
                    col_index = col_ref_to_index(cell_ref)
                    max_index = max(max_index, col_index)
                    cell_type = cell.attrib.get("t")
                    value_node = cell.find("main:v", XLSX_NS)
                    value = value_node.text if value_node is not None and value_node.text is not None else ""
                    if cell_type == "s" and value:
                        value = shared_strings[int(value)]
                    values[col_index] = value

                if max_index < 0:
                    continue
                row_values = [values.get(index, "") for index in range(max_index + 1)]
                raw_rows.append(row_values)

            if not raw_rows:
                tables[name] = []
                continue

            header = raw_rows[0]
            last_non_empty = -1
            for index, value in enumerate(header):
                if str(value).strip():
                    last_non_empty = index
            header = header[: last_non_empty + 1]
            rows_as_dicts: List[Dict[str, str]] = []
            for row_values in raw_rows[1:]:
                trimmed = row_values[: len(header)] + [""] * max(0, len(header) - len(row_values))
                row_dict = {header[index]: trimmed[index] for index in range(len(header))}
                if any(str(value).strip() for value in row_dict.values()):
                    rows_as_dicts.append(row_dict)
            tables[name] = rows_as_dicts
        return tables


def parse_ppt_node_positions(path: Path) -> Dict[int, Dict[str, float]]:
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("ppt/slides/slide1.xml"))
    shapes = root.find(".//p:spTree", PPT_NS)
    points: Dict[int, Tuple[int, int]] = {}

    for shape in shapes.findall("p:sp", PPT_NS):
        text = "".join(node.text or "" for node in shape.findall(".//a:t", PPT_NS)).strip()
        if not re.fullmatch(r"\d{1,2}", text):
            continue
        node_id = int(text)
        xfrm = shape.find(".//a:xfrm", PPT_NS)
        if xfrm is None:
            continue
        offset = xfrm.find("a:off", PPT_NS)
        extent = xfrm.find("a:ext", PPT_NS)
        if offset is None:
            continue
        x = int(offset.attrib.get("x", 0)) + int(extent.attrib.get("cx", 0)) // 2 if extent is not None else int(offset.attrib.get("x", 0))
        y = int(offset.attrib.get("y", 0)) + int(extent.attrib.get("cy", 0)) // 2 if extent is not None else int(offset.attrib.get("y", 0))
        points[node_id] = (x, y)

    xs = [point[0] for point in points.values()]
    ys = [point[1] for point in points.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    normalized: Dict[int, Dict[str, float]] = {}
    for node_id, (x, y) in points.items():
        normalized[node_id] = {
            "x": (x - min_x) / max(1, max_x - min_x),
            "y": (y - min_y) / max(1, max_y - min_y),
        }
    return normalized


def to_int(value: object) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0


def to_float(value: object) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def build_price_series(system_rows: List[Dict[str, object]]) -> List[float]:
    net_values = [float(row["netLoadKw"]) for row in system_rows]
    renewable_values = [float(row["renewableGenerationKw"]) for row in system_rows]
    min_net = min(net_values)
    max_net = max(net_values)
    max_renewable = max(renewable_values) or 1.0
    prices: List[float] = []
    for row in system_rows:
        hour = float(row["hour"])
        norm_net = (float(row["netLoadKw"]) - min_net) / max(1e-9, max_net - min_net)
        renewable_relief = float(row["renewableGenerationKw"]) / max_renewable
        peak_bonus = 0.0
        if 7 <= hour < 10:
            peak_bonus = 0.09
        if 18 <= hour < 22:
            peak_bonus = 0.22
        if 0 <= hour < 6:
            peak_bonus = -0.05
        price = 0.38 + 0.44 * norm_net + peak_bonus - 0.08 * renewable_relief
        prices.append(round(clamp(price, 0.28, 1.18), 3))
    return prices


def create_day_ahead_series(series: List[float], amplitude: float, phase: float, floor: float = 0.0) -> List[float]:
    if not series:
        return []
    size = len(series)
    result: List[float] = []
    for index, value in enumerate(series):
        prev_value = float(series[index - 1 if index > 0 else size - 1])
        next_value = float(series[(index + 1) % size])
        trend = (prev_value + value + next_value) / 3.0
        modulation = 1.0 + amplitude * math.sin((2.0 * math.pi * index / size) + phase)
        correction = 1.0 + amplitude * 0.45 * math.cos((4.0 * math.pi * index / size) + phase * 0.6)
        forecast = trend * 0.72 * modulation + value * 0.28 * correction
        result.append(round(max(floor, forecast), 2))
    return result


def format_number(value: object, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    text = f"{float(value):.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def node_series(table: List[Dict[str, str]], node_id: int) -> List[float]:
    key = f"节点{node_id}"
    return [to_float(row.get(key, 0)) for row in table]


def build_assets() -> Dict[str, object]:
    xlsx_path = next(RAW_DIR.glob("*.xlsx"))
    json_path = next(RAW_DIR.glob("*.json"))
    pptx_path = next(RAW_DIR.glob("*.pptx"))

    tables = parse_xlsx_tables(xlsx_path)
    topology = json.loads(json_path.read_text(encoding="utf-8"))
    positions = parse_ppt_node_positions(pptx_path)

    node_params_rows = tables["节点参数"]
    load_kw_rows = tables["节点有功负荷_kW"]
    load_kvar_rows = tables["节点无功负荷_kvar"]
    gen_kw_rows = tables["节点有功发电_kW"]
    gen_kvar_rows = tables["节点无功发电_kvar"]
    soc_rows = tables["储能SOC_%"]

    time_labels = [row["时间"] for row in load_kw_rows]
    base_date = datetime(2026, 4, 21, 0, 0, 0)
    timestamps = [base_date + timedelta(minutes=index * 15) for index in range(len(time_labels))]
    soc_maps: Dict[int, List[Optional[float]]] = defaultdict(list)
    for row in soc_rows:
        for key, value in row.items():
            if key.startswith("节点"):
                soc_maps[to_int(key.replace("节点", ""))].append(to_float(value))

    node_meta_by_id: Dict[int, Dict[str, object]] = {}
    for row in node_params_rows:
        node_id = to_int(row.get("节点编号"))
        node_meta_by_id[node_id] = {
            "id": node_id,
            "name": f"节点{node_id}",
            "electricType": row.get("电气节点类型", ""),
            "nodeType": row.get("功能节点类型", ""),
            "curveType": row.get("典型曲线类型", ""),
            "peakLoadKw": to_float(row.get("峰值有功负荷/kW")),
            "peakReactiveLoadKvar": to_float(row.get("峰值无功负荷/kvar")),
            "peakGenerationKw": to_float(row.get("峰值有功发电/kW")),
            "peakReactiveGenerationKvar": to_float(row.get("峰值无功发电/kvar")),
            "storageRatedPowerKw": to_float(row.get("储能额定功率/kW")),
            "storageCapacityKWh": to_float(row.get("储能容量/kWh")),
        }

    topology_nodes = topology["节点"]
    topology_branches = topology["支路"]
    nodes: List[Dict[str, object]] = []
    renewable_ids: List[int] = []
    dispatchable_ids: List[int] = []
    storage_ids: List[int] = []

    actual_load_by_node: Dict[int, List[float]] = {}
    actual_generation_by_node: Dict[int, List[float]] = {}
    forecast_load_by_node: Dict[int, List[float]] = {}
    forecast_generation_by_node: Dict[int, List[float]] = {}

    for item in topology_nodes:
        node_id = to_int(item.get("节点编号"))
        meta = node_meta_by_id.get(node_id, {})
        node_type = str(item.get("节点类型", meta.get("nodeType", "")))
        if "PV" in node_type or "Wind" in node_type or "光伏" in node_type or "风电" in node_type:
            renewable_ids.append(node_id)
        if "Diesel" in node_type or "CHP" in node_type or "柴油" in node_type:
            dispatchable_ids.append(node_id)
        if "Storage" in node_type or "储能" in node_type:
            storage_ids.append(node_id)

        point = positions.get(node_id, {"x": 0.5, "y": 0.5})
        actual_load = [round(value, 2) for value in node_series(load_kw_rows, node_id)]
        actual_generation = [round(value, 2) for value in node_series(gen_kw_rows, node_id)]
        forecast_load = create_day_ahead_series(actual_load, 0.07, 0.18 * (node_id % 7), 0.0)
        generation_amplitude = 0.1 if ("PV" in node_type or "Wind" in node_type or "光伏" in node_type or "风电" in node_type) else 0.06
        forecast_generation = create_day_ahead_series(actual_generation, generation_amplitude, 0.22 * (node_id % 9), 0.0)
        actual_load_by_node[node_id] = actual_load
        actual_generation_by_node[node_id] = actual_generation
        forecast_load_by_node[node_id] = forecast_load
        forecast_generation_by_node[node_id] = forecast_generation
        nodes.append(
            {
                **meta,
                "electricType": item.get("节点电气类型", meta.get("electricType", "")),
                "nodeType": node_type,
                "x": round(point["x"], 4),
                "y": round(point["y"], 4),
                "series": {
                    "loadKw": actual_load,
                    "reactiveLoadKvar": [round(value, 2) for value in node_series(load_kvar_rows, node_id)],
                    "generationKw": actual_generation,
                    "reactiveGenerationKvar": [round(value, 2) for value in node_series(gen_kvar_rows, node_id)],
                    "socPct": [
                        round(value, 2) if value is not None else None
                        for value in soc_maps.get(node_id, [None] * len(time_labels))
                    ],
                    "dayAheadForecast": {
                        "loadKw": forecast_load,
                        "generationKw": forecast_generation,
                        "solarKw": forecast_generation if ("PV" in node_type or "光伏" in node_type) else [0.0] * len(time_labels),
                        "windKw": forecast_generation if ("Wind" in node_type or "风电" in node_type) else [0.0] * len(time_labels),
                    },
                },
            }
        )

    node_map = {int(node["id"]): node for node in nodes}

    forecast_system_load = [
        round(sum(forecast_load_by_node[node_id][index] for node_id in forecast_load_by_node), 2)
        for index in range(len(time_labels))
    ]
    forecast_system_generation = [
        round(sum(forecast_generation_by_node[node_id][index] for node_id in forecast_generation_by_node if node_id != 1), 2)
        for index in range(len(time_labels))
    ]
    forecast_system_renewable = [
        round(sum(forecast_generation_by_node[node_id][index] for node_id in renewable_ids), 2)
        for index in range(len(time_labels))
    ]

    system_rows: List[Dict[str, object]] = []
    for index, label in enumerate(time_labels):
        total_load = sum(float(node_map[node_id]["series"]["loadKw"][index]) for node_id in node_map)
        total_reactive_load = sum(float(node_map[node_id]["series"]["reactiveLoadKvar"][index]) for node_id in node_map)
        slack_generation = float(node_map[1]["series"]["generationKw"][index]) if 1 in node_map else 0.0
        local_generation = sum(
            float(node_map[node_id]["series"]["generationKw"][index])
            for node_id in node_map
            if node_id != 1
        )
        renewable_generation = sum(float(node_map[node_id]["series"]["generationKw"][index]) for node_id in renewable_ids)
        dispatchable_generation = sum(float(node_map[node_id]["series"]["generationKw"][index]) for node_id in dispatchable_ids)
        total_reactive_generation = sum(float(node_map[node_id]["series"]["reactiveGenerationKvar"][index]) for node_id in node_map if node_id != 1)
        average_soc_values = [
            value
            for node_id in storage_ids
            for value in [node_map[node_id]["series"]["socPct"][index]]
            if value is not None
        ]
        system_rows.append(
            {
                "time": label,
                "datetime": timestamps[index].strftime("%Y-%m-%d %H:%M:%S"),
                "hour": round(index * 0.25, 2),
                "period": index + 1,
                "totalLoadKw": round(total_load, 2),
                "totalReactiveLoadKvar": round(total_reactive_load, 2),
                "localGenerationKw": round(local_generation, 2),
                "renewableGenerationKw": round(renewable_generation, 2),
                "dispatchableGenerationKw": round(dispatchable_generation, 2),
                "slackGenerationKw": round(slack_generation, 2),
                "totalReactiveGenerationKvar": round(total_reactive_generation, 2),
                "netLoadKw": round(total_load - local_generation, 2),
                "storageAverageSocPct": round(sum(average_soc_values) / len(average_soc_values), 2) if average_soc_values else None,
                "dayAheadTotalLoadKw": forecast_system_load[index],
                "dayAheadLocalGenerationKw": forecast_system_generation[index],
                "dayAheadRenewableGenerationKw": forecast_system_renewable[index],
                "dayAheadNetLoadKw": round(forecast_system_load[index] - forecast_system_generation[index], 2),
            }
        )

    price_series = build_price_series(system_rows)
    forecast_price_series = build_price_series([
        {
            **row,
            "netLoadKw": row["dayAheadNetLoadKw"],
            "renewableGenerationKw": row["dayAheadRenewableGenerationKw"],
        }
        for row in system_rows
    ])
    for index, price in enumerate(price_series):
        system_rows[index]["priceYuanPerKWh"] = price
        system_rows[index]["dayAheadPriceYuanPerKWh"] = forecast_price_series[index]

    system_csv_rows = [
        {
            "Datetime": row["datetime"],
            "Hour": format_number(row["hour"], 2),
            "Period": row["period"],
            "Load_kW": format_number(row["totalLoadKw"], 2),
            "PV_kW": format_number(row["localGenerationKw"], 2),
            "Price_CNY_kWh": format_number(row["priceYuanPerKWh"], 3),
        }
        for row in system_rows
    ]

    edges = [
        {
            "id": to_int(branch.get("支路编号")),
            "source": to_int(branch.get("起点节点")),
            "target": to_int(branch.get("终点节点")),
            "resistance": to_float(branch.get("电阻R")),
            "reactance": to_float(branch.get("电抗X")),
            "currentLimitA": to_float(branch.get("电流上限")),
            "status": to_int(branch.get("状态")),
            "isSwitch": bool(branch.get("是否开关")),
        }
        for branch in topology_branches
    ]

    total_storage_capacity = sum(float(node_map[node_id].get("storageCapacityKWh", 0)) for node_id in storage_ids)
    summary = {
        "nodeCount": len(nodes),
        "edgeCount": len(edges),
        "switchCount": sum(1 for edge in edges if edge["isSwitch"]),
        "storageNodeCount": len(storage_ids),
        "renewableNodeCount": len(renewable_ids),
        "dispatchableNodeCount": len(dispatchable_ids),
        "timePointCount": len(time_labels),
        "totalPeakLoadKw": round(max(float(row["totalLoadKw"]) for row in system_rows), 2),
        "totalPeakLocalGenerationKw": round(max(float(row["localGenerationKw"]) for row in system_rows), 2),
        "totalStorageCapacityKWh": round(total_storage_capacity, 2),
    }

    dataset = {
        "name": "33节点配电系统",
        "generatedAt": datetime.now().isoformat(),
        "sourceFiles": {
            "excel": str(xlsx_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "topologyJson": str(json_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "pptx": str(pptx_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        },
        "summary": summary,
        "timeLabels": time_labels,
        "systemSeries": system_rows,
        "nodes": nodes,
        "edges": edges,
    }

    return {
        "dataset": dataset,
        "summary": summary,
        "systemCsvRows": system_csv_rows,
        "systemRows": system_rows,
    }


def write_forecast_seed(system_rows: List[Dict[str, object]]) -> None:
    load_rows: List[Dict[str, object]] = []
    generation_rows: List[Dict[str, object]] = []
    for step in range(48):
        source = system_rows[step]
        dt = datetime.strptime(str(system_rows[-1]["datetime"]), "%Y-%m-%d %H:%M:%S") + timedelta(minutes=15 * (step + 1))
        load_rows.append(
            {
                "Datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Load_Forecast": format_number(source["totalLoadKw"], 2),
            }
        )
        generation_rows.append(
            {
                "Datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "PV_Forecast": format_number(source["localGenerationKw"], 2),
            }
        )

    write_csv(LOAD_FORECAST_CSV, ["Datetime", "Load_Forecast"], load_rows)
    write_csv(PV_FORECAST_CSV, ["Datetime", "PV_Forecast"], generation_rows)


def write_decision_seed() -> None:
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from decision.function_decision import write_market_decision_12h

    write_market_decision_12h(
        data_dir=str(DATA_DIR),
        history_file="vpp_24h15min_data.csv",
        load_forecast_file="output/Load_forecast_12h.csv",
        pv_forecast_file="output/PV_forecast_12h.csv",
        output_file="output/Market_decision_12h.csv",
        horizon_hours=12,
        step_minutes=15,
        window_hours=24,
        capacity_kwh=1600.0,
        p_max_kw=400.0,
    )


def main() -> None:
    assets = build_assets()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    TOPOLOGY_DATASET.write_text(json.dumps(assets["dataset"], ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(assets["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        SYSTEM_CSV,
        ["Datetime", "Hour", "Period", "Load_kW", "PV_kW", "Price_CNY_kWh"],
        assets["systemCsvRows"],
    )
    write_forecast_seed(assets["systemRows"])
    write_decision_seed()

    print(f"Wrote {TOPOLOGY_DATASET}")
    print(f"Wrote {SUMMARY_JSON}")
    print(f"Wrote {SYSTEM_CSV}")
    print(f"Wrote {LOAD_FORECAST_CSV}")
    print(f"Wrote {PV_FORECAST_CSV}")
    print(f"Wrote {DECISION_CSV}")


if __name__ == "__main__":
    main()
