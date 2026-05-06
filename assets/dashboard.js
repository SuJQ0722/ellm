/* global Papa, echarts */

const DATASET_FILE = 'data/33bus_topology_dataset.json';
const FORECAST_TYPES = [
  {
    key: 'load',
    label: '系统负荷',
    file: 'data/output/Load_forecast_12h.csv',
    agentFile: 'data/output/Load_forecast_12h_agent.csv',
    valueKey: 'Load_Forecast',
    color: '#5ca8ff',
    agentColor: '#9fc6ff',
  },
  {
    key: 'generation',
    label: '本地发电',
    file: 'data/output/PV_forecast_12h.csv',
    agentFile: 'data/output/PV_forecast_12h_agent.csv',
    valueKey: 'PV_Forecast',
    color: '#ffd166',
    agentColor: '#ffe29a',
  },
];
const MAIN_METRICS = [
  { key: 'totalLoadKw', forecastKey: 'dayAheadTotalLoadKw', label: '系统总负荷 (kW)', color: '#5ca8ff' },
  { key: 'localGenerationKw', forecastKey: 'dayAheadLocalGenerationKw', label: '本地发电 (kW)', color: '#ffd166' },
  { key: 'netLoadKw', forecastKey: 'dayAheadNetLoadKw', label: '净负荷 (kW)', color: '#29d3ae' },
  { key: 'renewableGenerationKw', forecastKey: 'dayAheadRenewableGenerationKw', label: '可再生出力 (kW)', color: '#9be15d' },
  { key: 'priceYuanPerKWh', forecastKey: 'dayAheadPriceYuanPerKWh', label: '边际电价代理 (元/kWh)', color: '#ff7a90' },
];
const DECISION_OBJECTIVES = [
  { key: 'economic', label: '经济优先' },
  { key: 'low_carbon', label: '低碳优先' },
  { key: 'load_priority', label: '满足负荷优先' },
];
const POWER_FLOW_ROOT_NODE_ID = 1;
const POWER_FLOW_BASE_KV = 12.66;
const POWER_FLOW_MAX_ITERATIONS = 10;
function resolveAssistantApiRoot() {
  const fromGlobal = typeof window.ASSISTANT_API_ROOT === 'string' ? window.ASSISTANT_API_ROOT : '';
  const fromStorage = typeof window.localStorage?.getItem === 'function'
    ? window.localStorage.getItem('assistant.apiRoot')
    : '';
  const fromQuery = (() => {
    try {
      const params = new URLSearchParams(window.location?.search || '');
      return params.get('api') || '';
    } catch (error) {
      return '';
    }
  })();

  const candidate = String(fromGlobal || fromStorage || fromQuery || '').trim();
  if (candidate) {
    return candidate.replace(/\/$/, '');
  }

  const protocol = window.location?.protocol || 'http:';
  const hostname = window.location?.hostname || '127.0.0.1';
  return `${protocol}//${hostname}:8000`;
}

const ASSISTANT_API_ROOT = resolveAssistantApiRoot();
const ASSISTANT_PREDICT12H = `${ASSISTANT_API_ROOT}/predict12h`;
const ASSISTANT_DECISION12H = `${ASSISTANT_API_ROOT}/decision12h`;
const TYPE_COLORS = {
  GridBalancer: '#ff6b6b',
  ResidentialLoad: '#5ca8ff',
  CommercialLoad: '#ffb347',
  IndustrialLoad: '#2ec4b6',
  EVLoad: '#ff7a90',
  StorageNode: '#9b5de5',
  PVNode: '#ffd166',
  WindNode: '#9be15d',
  DieselNode: '#f77f00',
  CHPNode: '#fb5607',
};

function $(id) {
  return document.getElementById(id);
}

function fmt(num, digits = 2) {
  if (num == null || Number.isNaN(Number(num))) return '-';
  return Number(num).toFixed(digits);
}

function fmtSigned(num, digits = 2) {
  if (num == null || Number.isNaN(Number(num))) return '-';
  const value = Number(num);
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

function stat(values) {
  const xs = values.map(Number).filter((value) => Number.isFinite(value));
  if (!xs.length) return { min: NaN, max: NaN, avg: NaN };
  let min = xs[0];
  let max = xs[0];
  let sum = 0;
  for (const value of xs) {
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
  }
  return { min, max, avg: sum / xs.length };
}

function compactLabel(text) {
  const raw = String(text || '');
  const parts = raw.split(' ');
  if (parts.length !== 2) return raw;
  return `${parts[0].slice(5).replace(/-/g, '/')} ${parts[1].slice(0, 5)}`;
}

function buildCsv(rows, columns) {
  const header = columns.join(',');
  const lines = rows.map((row) => columns.map((column) => {
    const value = row[column];
    if (value == null) return '';
    const text = String(value);
    if (/[,"\n]/.test(text)) return `"${text.replace(/"/g, '""')}"`;
    return text;
  }).join(','));
  return [header, ...lines].join('\n');
}

function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function setLastUpdated(value) {
  $('last-updated').textContent = value || '-';
}

async function loadJson(file) {
  const response = await fetch(encodeURI(`./${file}`), { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`读取 ${file} 失败：HTTP ${response.status}`);
  }
  return response.json();
}

async function loadCsv(file) {
  const response = await fetch(encodeURI(`./${file}`), { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`读取 ${file} 失败：HTTP ${response.status}`);
  }
  const text = await response.text();
  const parsed = Papa.parse(text, {
    header: true,
    skipEmptyLines: true,
    dynamicTyping: true,
  });
  return parsed.data;
}

async function loadCsvOptional(file) {
  try {
    return await loadCsv(file);
  } catch (error) {
    return null;
  }
}

function chartBase(title, xAxisData) {
  return {
    backgroundColor: 'transparent',
    animationDuration: 420,
    title: {
      text: title,
      left: 10,
      top: 10,
      textStyle: { color: 'rgba(244,247,255,0.86)', fontSize: 13, fontWeight: 600 },
    },
    legend: {
      right: 12,
      top: 10,
      textStyle: { color: 'rgba(209,220,241,0.72)' },
    },
    tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
    grid: { left: 54, right: 20, top: 48, bottom: 42 },
    xAxis: {
      type: 'category',
      data: xAxisData,
      axisLabel: {
        color: 'rgba(209,220,241,0.64)',
        formatter: (value) => compactLabel(value),
      },
      axisLine: { lineStyle: { color: 'rgba(182,197,226,0.18)' } },
    },
    yAxis: {
      type: 'value',
      axisLabel: { color: 'rgba(209,220,241,0.64)' },
      splitLine: { lineStyle: { color: 'rgba(182,197,226,0.08)' } },
    },
    dataZoom: [
      { type: 'inside', throttle: 40 },
      {
        type: 'slider',
        bottom: 10,
        height: 16,
        borderColor: 'rgba(182,197,226,0.12)',
        textStyle: { color: 'rgba(209,220,241,0.56)' },
      },
    ],
  };
}

function lineSeries(name, data, color, extra = {}) {
  return {
    name,
    type: 'line',
    smooth: true,
    showSymbol: false,
    data,
    yAxisIndex: extra.yAxisIndex || 0,
    lineStyle: {
      width: extra.width || 2.2,
      type: extra.type || 'solid',
      color,
    },
    areaStyle: extra.areaStyle || undefined,
    emphasis: { focus: 'series' },
  };
}

function complex(re = 0, im = 0) {
  return { re, im };
}

function cAdd(a, b) {
  return { re: a.re + b.re, im: a.im + b.im };
}

function cSub(a, b) {
  return { re: a.re - b.re, im: a.im - b.im };
}

function cMul(a, b) {
  return {
    re: a.re * b.re - a.im * b.im,
    im: a.re * b.im + a.im * b.re,
  };
}

function cDiv(a, b) {
  const denom = (b.re * b.re) + (b.im * b.im) || 1e-9;
  return {
    re: ((a.re * b.re) + (a.im * b.im)) / denom,
    im: ((a.im * b.re) - (a.re * b.im)) / denom,
  };
}

function cConj(a) {
  return { re: a.re, im: -a.im };
}

function cAbs(a) {
  return Math.hypot(a.re, a.im);
}

function getVoltageSeverityColor(voltagePu) {
  if (!Number.isFinite(voltagePu)) return '#8a99b5';
  if (voltagePu < 0.95) return '#ff6b6b';
  if (voltagePu < 0.98) return '#ffb347';
  return '#54d2a2';
}

function getLoadingSeverityColor(loadingPct, edge) {
  if (edge?.isSwitch && Number(edge?.status) !== 1) return '#ffb347';
  if (!Number.isFinite(loadingPct)) return 'rgba(198,210,233,0.78)';
  if (loadingPct >= 90) return '#ff6b6b';
  if (loadingPct >= 70) return '#ffb347';
  return '#54d2a2';
}

function getNodeTypeColor(type) {
  return TYPE_COLORS[type] || '#8a99b5';
}

function getForecastConfig(key) {
  return FORECAST_TYPES.find((item) => item.key === key) || FORECAST_TYPES[0];
}

function getObjectiveLabel(key) {
  return (DECISION_OBJECTIVES.find((item) => item.key === key) || DECISION_OBJECTIVES[0]).label;
}

function initSelect(select, options, valueKey = 'key', labelKey = 'label') {
  select.innerHTML = options.map((item) => `<option value="${item[valueKey]}">${item[labelKey]}</option>`).join('');
}

function buildTopologyLegend(types) {
  $('topology-legend').innerHTML = types.map((type) => `
    <div class="legend-pill">
      <span class="legend-pill__dot" style="background:${getNodeTypeColor(type)}"></span>
      <span>${type}</span>
    </div>
  `).join('');
}

function renderNodeTable(table, rows) {
  const columns = ['节点', '类型', '负荷(kW)', '发电(kW)', '净负荷(kW)', 'SOC(%)'];
  table.innerHTML = `
    <thead><tr>${columns.map((column) => `<th>${column}</th>`).join('')}</tr></thead>
    <tbody>
      ${rows.map((row) => `
        <tr>
          <td>${row.name}</td>
          <td>${row.nodeType}</td>
          <td>${fmt(row.loadKw)}</td>
          <td>${fmt(row.generationKw)}</td>
          <td>${fmt(row.netLoadKw)}</td>
          <td>${row.socPct == null ? '-' : fmt(row.socPct)}</td>
        </tr>
      `).join('')}
    </tbody>
  `;
}

function renderSystemTable(table, rows) {
  const columns = ['Datetime', '总负荷(kW)', '日前负荷(kW)', '本地发电(kW)', '日前发电(kW)', '净负荷(kW)', '价格(元/kWh)'];
  table.innerHTML = `
    <thead><tr>${columns.map((column) => `<th>${column}</th>`).join('')}</tr></thead>
    <tbody>
      ${rows.map((row) => `
        <tr>
          <td>${row.datetime}</td>
          <td>${fmt(row.totalLoadKw)}</td>
          <td>${fmt(row.dayAheadTotalLoadKw)}</td>
          <td>${fmt(row.localGenerationKw)}</td>
          <td>${fmt(row.dayAheadLocalGenerationKw)}</td>
          <td>${fmt(row.netLoadKw)}</td>
          <td>${fmt(row.priceYuanPerKWh, 3)}</td>
        </tr>
      `).join('')}
    </tbody>
  `;
}

function attachResize(charts) {
  const resize = () => charts.forEach((chart) => chart.resize());
  const observer = new ResizeObserver(resize);
  observer.observe(document.body);
  window.addEventListener('resize', resize);
}

function initAssistant(bridge) {
  if (!window.AssistantRuntime || typeof window.AssistantRuntime.createRuntime !== 'function') return null;
  window.DashboardAssistantBridge = bridge;
  return window.AssistantRuntime.createRuntime({ bridge });
}

function buildNodeForecastOptions(node) {
  const options = [{ key: 'loadKw', label: '负荷预测' }];
  const nodeType = String(node.nodeType || '');
  const peakGeneration = Number(node.peakGenerationKw || 0);
  if (nodeType.includes('光伏')) {
    options.push({ key: 'solarKw', label: '光伏预测' });
  }
  if (nodeType.includes('风电')) {
    options.push({ key: 'windKw', label: '风电预测' });
  }
  if (peakGeneration > 0) {
    options.push({ key: 'generationKw', label: '发电预测' });
  }
  return options;
}

function getNodeGenerationSeries(node) {
  if (Array.isArray(node?.series?.generationKw)) return node.series.generationKw;
  return Array.isArray(node?.series?.loadKw) ? node.series.loadKw.map(() => 0) : [];
}

function getNodeForecastBundle(node) {
  const loadSeries = Array.isArray(node?.series?.loadKw) ? node.series.loadKw : [];
  const generationSeries = getNodeGenerationSeries(node);
  const bundle = node?.series?.dayAheadForecast;
  if (bundle && typeof bundle === 'object') {
    return {
      loadKw: Array.isArray(bundle.loadKw) ? bundle.loadKw : loadSeries.map((value) => Number(value || 0)),
      generationKw: Array.isArray(bundle.generationKw) ? bundle.generationKw : generationSeries.map((value) => Number(value || 0)),
      solarKw: Array.isArray(bundle.solarKw) ? bundle.solarKw : generationSeries.map(() => 0),
      windKw: Array.isArray(bundle.windKw) ? bundle.windKw : generationSeries.map(() => 0),
    };
  }
  return {
    loadKw: loadSeries.map((value) => Number(value || 0)),
    generationKw: generationSeries.map((value) => Number(value || 0)),
    solarKw: generationSeries.map(() => 0),
    windKw: generationSeries.map(() => 0),
  };
}

async function main() {
  if (typeof Papa === 'undefined' || typeof echarts === 'undefined') {
    throw new Error('依赖加载失败，请检查 jsdelivr CDN 是否可访问。');
  }

  const dataset = await loadJson(DATASET_FILE);
  const systemRows = (dataset.systemSeries || []).map((row) => ({
    ...row,
    _ts: new Date(row.datetime).getTime(),
  }));
  const nodes = dataset.nodes || [];
  const edges = dataset.edges || [];
  const nodeMap = new Map(nodes.map((node) => [Number(node.id), node]));
  const nodeTypes = [...new Set(nodes.map((node) => node.nodeType))];
  const preferredNode = nodes.find((node) => node.nodeType.includes('储能')) || nodes.find((node) => node.nodeType.includes('光伏')) || nodes[0];

  const state = {
    filteredStart: 0,
    filteredEnd: systemRows.length - 1,
    metricKey: 'totalLoadKw',
    topologyFilter: 'all',
    topologyIndex: Math.min(systemRows.length - 1, Math.max(0, Math.floor(systemRows.length * 0.7))),
    selectedNodeId: preferredNode ? Number(preferredNode.id) : 1,
    nodeForecastMetric: 'loadKw',
    decisionObjective: 'economic',
  };

  const startEl = $('start');
  const endEl = $('end');
  const metricEl = $('metric');
  const topologyFilterEl = $('topology-filter');
  const topologyTimeEl = $('topology-time');
  const forecastTypeEl = $('forecast-type');
  const nodeForecastMetricEl = $('node-forecast-metric');
  const decisionObjectiveEl = $('decision-objective');
  const decisionToolsEl = document.querySelector('.card__tools--decision');
  const legacyDecisionGroup = decisionObjectiveEl ? decisionObjectiveEl.closest('.toolbar__group') : null;

  function mountDecisionObjectiveControl() {
    if (!decisionObjectiveEl || !decisionToolsEl) return;
    const decisionRunButton = $('decision-run');
    const decisionBadge = $('decision-objective-badge');

    decisionObjectiveEl.classList.add('decision-objective-select');
    decisionObjectiveEl.setAttribute('aria-label', '调度目标');

    if (decisionRunButton && decisionObjectiveEl.parentElement !== decisionToolsEl) {
      decisionToolsEl.insertBefore(decisionObjectiveEl, decisionRunButton);
    }
    if (decisionBadge) decisionBadge.remove();
    if (legacyDecisionGroup) legacyDecisionGroup.remove();
  }

  mountDecisionObjectiveControl();

  initSelect(metricEl, MAIN_METRICS);
  initSelect(forecastTypeEl, FORECAST_TYPES);
  topologyFilterEl.innerHTML = ['<option value="all">全部节点</option>', ...nodeTypes.map((type) => `<option value="${type}">${type}</option>`)].join('');

  const timeOptions = systemRows.map((row, index) => `<option value="${index}">${compactLabel(row.datetime)}</option>`).join('');
  startEl.innerHTML = timeOptions;
  endEl.innerHTML = timeOptions;
  topologyTimeEl.innerHTML = timeOptions;
  startEl.value = '0';
  endEl.value = String(systemRows.length - 1);
  topologyTimeEl.value = String(state.topologyIndex);
  if (decisionObjectiveEl) decisionObjectiveEl.value = state.decisionObjective;

  setLastUpdated(dataset.generatedAt || '-');
  buildTopologyLegend(nodeTypes);

  const chartMain = echarts.init($('chart-main'));
  const chartMix = echarts.init($('chart-mix'));
  const chartTopology = echarts.init($('chart-topology'));
  const chartNode = echarts.init($('chart-node'));
  const chartForecast = echarts.init($('chart-forecast'));
  const chartDecision = echarts.init($('chart-decision'));
  attachResize([chartMain, chartMix, chartTopology, chartNode, chartForecast, chartDecision]);

  const dashboardState = {
    dataset: dataset.summary || {},
    filters: {},
    kpis: {},
    topology: {},
    selectedNode: {},
    systemSnapshot: {},
    forecast: { key: 'load', ready: false, hint: '', rows: 0, agentRows: 0 },
    decision: { ready: false, hint: '', rows: 0, objective: state.decisionObjective, objectiveLabel: getObjectiveLabel(state.decisionObjective) },
    updatedAt: Date.now(),
  };

  function publishDashboardState() {
    dashboardState.updatedAt = Date.now();
    window.__dashboardState = JSON.parse(JSON.stringify(dashboardState));
    window.dispatchEvent(new CustomEvent('dashboard:state', { detail: window.__dashboardState }));
  }

  function filteredRows() {
    return systemRows.slice(state.filteredStart, state.filteredEnd + 1);
  }

  function currentNodeSnapshot(index) {
    return nodes.map((node) => {
      const loadKw = Number(node.series.loadKw[index] || 0);
      const generationKw = Number(getNodeGenerationSeries(node)[index] || 0);
      return {
        id: Number(node.id),
        name: node.name,
        nodeType: node.nodeType,
        loadKw,
        generationKw,
        netLoadKw: loadKw - generationKw,
        socPct: node.series.socPct[index],
      };
    }).sort((left, right) => right.loadKw - left.loadKw);
  }

  function buildTopologyTree() {
    const activeEdges = edges.filter((edge) => Number(edge.status) === 1);
    const adjacency = new Map(nodes.map((node) => [Number(node.id), []]));

    activeEdges.forEach((edge) => {
      const source = Number(edge.source);
      const target = Number(edge.target);
      if (!adjacency.has(source)) adjacency.set(source, []);
      if (!adjacency.has(target)) adjacency.set(target, []);
      adjacency.get(source).push({ edge, nextId: target });
      adjacency.get(target).push({ edge, nextId: source });
    });

    const parentByNode = new Map();
    const parentEdgeByNode = new Map();
    const childrenByNode = new Map(nodes.map((node) => [Number(node.id), []]));
    const depthByNode = new Map([[POWER_FLOW_ROOT_NODE_ID, 0]]);
    const traversalOrder = [POWER_FLOW_ROOT_NODE_ID];
    const visited = new Set([POWER_FLOW_ROOT_NODE_ID]);
    const queue = [POWER_FLOW_ROOT_NODE_ID];

    while (queue.length) {
      const currentId = queue.shift();
      const currentDepth = depthByNode.get(currentId) || 0;
      const neighbors = adjacency.get(currentId) || [];
      neighbors.forEach(({ edge, nextId }) => {
        if (visited.has(nextId)) return;
        visited.add(nextId);
        parentByNode.set(nextId, currentId);
        parentEdgeByNode.set(nextId, edge);
        depthByNode.set(nextId, currentDepth + 1);
        childrenByNode.get(currentId).push(nextId);
        traversalOrder.push(nextId);
        queue.push(nextId);
      });
    }

    return {
      activeEdges,
      childrenByNode,
      depthByNode,
      disconnectedNodeIds: nodes
        .map((node) => Number(node.id))
        .filter((nodeId) => !visited.has(nodeId)),
      parentByNode,
      parentEdgeByNode,
      traversalOrder,
      visited,
    };
  }

  const topologyTree = buildTopologyTree();

  function computePowerFlow(index) {
    const baseVoltagePhaseV = (POWER_FLOW_BASE_KV * 1000) / Math.sqrt(3);
    const rootVoltage = complex(baseVoltagePhaseV, 0);
    const nodeResults = new Map();
    const edgeResults = new Map();
    const branchCurrentByNode = new Map();
    const voltageByNode = new Map();
    const reverseOrder = topologyTree.traversalOrder.slice().reverse();

    nodes.forEach((node) => {
      const nodeId = Number(node.id);
      const loadKw = Number(node?.series?.loadKw?.[index] || 0);
      const generationKw = Number(getNodeGenerationSeries(node)?.[index] || 0);
      const reactiveLoadKvar = Number(node?.series?.reactiveLoadKvar?.[index] || 0);
      const reactiveGenerationKvar = Number(node?.series?.reactiveGenerationKvar?.[index] || 0);
      const netDemandKw = nodeId === POWER_FLOW_ROOT_NODE_ID ? 0 : loadKw - generationKw;
      const netReactiveDemandKvar = nodeId === POWER_FLOW_ROOT_NODE_ID ? 0 : reactiveLoadKvar - reactiveGenerationKvar;
      nodeResults.set(nodeId, {
        id: nodeId,
        name: node.name,
        loadKw,
        generationKw,
        reactiveLoadKvar,
        reactiveGenerationKvar,
        netDemandKw,
        netReactiveDemandKvar,
        connected: topologyTree.visited.has(nodeId),
        voltagePu: topologyTree.visited.has(nodeId) ? 1 : NaN,
        voltageKV: topologyTree.visited.has(nodeId) ? POWER_FLOW_BASE_KV : NaN,
        depth: topologyTree.depthByNode.get(nodeId) || 0,
      });
      voltageByNode.set(nodeId, rootVoltage);
    });

    for (let iter = 0; iter < POWER_FLOW_MAX_ITERATIONS; iter += 1) {
      reverseOrder.forEach((nodeId) => {
        if (nodeId === POWER_FLOW_ROOT_NODE_ID) return;
        const nodeState = nodeResults.get(nodeId);
        const vNode = voltageByNode.get(nodeId) || rootVoltage;
        const safeVoltage = cAbs(vNode) > 1 ? vNode : rootVoltage;
        const demandPhaseVA = complex(
          ((nodeState?.netDemandKw || 0) * 1000) / 3,
          ((nodeState?.netReactiveDemandKvar || 0) * 1000) / 3,
        );
        let branchCurrent = cConj(cDiv(demandPhaseVA, safeVoltage));
        (topologyTree.childrenByNode.get(nodeId) || []).forEach((childId) => {
          branchCurrent = cAdd(branchCurrent, branchCurrentByNode.get(childId) || complex(0, 0));
        });
        branchCurrentByNode.set(nodeId, branchCurrent);
      });

      voltageByNode.set(POWER_FLOW_ROOT_NODE_ID, rootVoltage);
      topologyTree.traversalOrder.forEach((nodeId) => {
        if (nodeId === POWER_FLOW_ROOT_NODE_ID) return;
        const parentId = topologyTree.parentByNode.get(nodeId);
        const edge = topologyTree.parentEdgeByNode.get(nodeId);
        if (!parentId || !edge) return;
        const parentVoltage = voltageByNode.get(parentId) || rootVoltage;
        const branchCurrent = branchCurrentByNode.get(nodeId) || complex(0, 0);
        const impedance = complex(Number(edge.resistance || 0), Number(edge.reactance || 0));
        voltageByNode.set(nodeId, cSub(parentVoltage, cMul(impedance, branchCurrent)));
      });
    }

    let totalLossKw = 0;
    let totalLossKvar = 0;
    let minVoltagePu = Number.POSITIVE_INFINITY;
    let maxLoadingPct = Number.NEGATIVE_INFINITY;
    let maxCurrentA = Number.NEGATIVE_INFINITY;
    let overloadedCount = 0;

    nodeResults.forEach((nodeState, nodeId) => {
      const voltage = voltageByNode.get(nodeId) || rootVoltage;
      const voltagePhaseMag = cAbs(voltage);
      const voltagePu = voltagePhaseMag / baseVoltagePhaseV;
      const voltageKV = (voltagePhaseMag * Math.sqrt(3)) / 1000;
      nodeState.voltagePu = nodeState.connected ? voltagePu : NaN;
      nodeState.voltageKV = nodeState.connected ? voltageKV : NaN;
      if (nodeState.connected) minVoltagePu = Math.min(minVoltagePu, voltagePu);
    });

    topologyTree.traversalOrder.forEach((nodeId) => {
      if (nodeId === POWER_FLOW_ROOT_NODE_ID) return;
      const parentId = topologyTree.parentByNode.get(nodeId);
      const edge = topologyTree.parentEdgeByNode.get(nodeId);
      if (!parentId || !edge) return;
      const parentVoltage = voltageByNode.get(parentId) || rootVoltage;
      const childVoltage = voltageByNode.get(nodeId) || rootVoltage;
      const branchCurrent = branchCurrentByNode.get(nodeId) || complex(0, 0);
      const currentA = cAbs(branchCurrent);
      const sendingPowerVA = cMul(parentVoltage, cConj(branchCurrent));
      const receivingPowerVA = cMul(childVoltage, cConj(branchCurrent));
      const sendingPowerKw = (3 * sendingPowerVA.re) / 1000;
      const sendingReactiveKvar = (3 * sendingPowerVA.im) / 1000;
      const receivingPowerKw = (3 * receivingPowerVA.re) / 1000;
      const receivingReactiveKvar = (3 * receivingPowerVA.im) / 1000;
      const lossKw = (3 * Number(edge.resistance || 0) * currentA * currentA) / 1000;
      const lossKvar = (3 * Number(edge.reactance || 0) * currentA * currentA) / 1000;
      const limitA = Number(edge.currentLimitA || 0);
      const loadingPct = limitA > 0 ? (currentA / limitA) * 100 : NaN;
      const voltageDropPct = cAbs(parentVoltage) > 0
        ? ((cAbs(parentVoltage) - cAbs(childVoltage)) / cAbs(parentVoltage)) * 100
        : NaN;

      totalLossKw += lossKw;
      totalLossKvar += lossKvar;
      maxLoadingPct = Math.max(maxLoadingPct, loadingPct);
      maxCurrentA = Math.max(maxCurrentA, currentA);
      if (Number.isFinite(loadingPct) && loadingPct >= 100) overloadedCount += 1;

      edgeResults.set(Number(edge.id), {
        edgeId: Number(edge.id),
        parentId,
        childId: nodeId,
        currentA,
        loadingPct,
        lossKw,
        lossKvar,
        receivingPowerKw,
        receivingReactiveKvar,
        sendingPowerKw,
        sendingReactiveKvar,
        voltageDropPct,
      });
    });

    const rootChildren = topologyTree.childrenByNode.get(POWER_FLOW_ROOT_NODE_ID) || [];
    let rootSupplyKw = 0;
    let rootSupplyKvar = 0;
    rootChildren.forEach((childId) => {
      const edge = topologyTree.parentEdgeByNode.get(childId);
      const edgeState = edge ? edgeResults.get(Number(edge.id)) : null;
      rootSupplyKw += edgeState?.sendingPowerKw || 0;
      rootSupplyKvar += edgeState?.sendingReactiveKvar || 0;
    });

    return {
      edgeResults,
      nodeResults,
      summary: {
        connectedNodes: topologyTree.visited.size,
        disconnectedNodes: topologyTree.disconnectedNodeIds.length,
        maxCurrentA,
        maxLoadingPct,
        minVoltagePu: Number.isFinite(minVoltagePu) ? minVoltagePu : NaN,
        overloadedCount,
        rootSupplyKw,
        rootSupplyKvar,
        totalLossKw,
        totalLossKvar,
      },
    };
  }

  /* function renderTopologyLegend(powerFlow) {
    const summary = powerFlow?.summary || {};
    const minVoltage = Number.isFinite(summary.minVoltagePu) ? `${summary.minVoltagePu.toFixed(3)} pu` : '-';
    const maxLoading = Number.isFinite(summary.maxLoadingPct) ? `${summary.maxLoadingPct.toFixed(1)}%` : '-';
    const lossKw = Number.isFinite(summary.totalLossKw) ? `${summary.totalLossKw.toFixed(1)} kW` : '-';
    const chips = [
      `潮流快照：${compactLabel(systemRows[state.topologyIndex].datetime)}`,
      `最低电压 ${minVoltage}`,
      `最大负载率 ${maxLoading}`,
      `网络损耗 ${lossKw}`,
    ];
    const typePills = nodeTypes.map((type) => `
      <div class="legend-pill">
        <span class="legend-pill__dot" style="background:${getNodeTypeColor(type)}"></span>
        <span>${type}</span>
      </div>
    `).join('');
    const flowPills = [
      ['#54d2a2', '支路负载正常'],
      ['#ffb347', '支路接近上限'],
      ['#ff6b6b', '支路重载 / 低压'],
    ].map(([color, label]) => `
      <div class="legend-pill legend-pill--flow">
        <span class="legend-pill__dot" style="background:${color}"></span>
        <span>${label}</span>
      </div>
    `).join('');

    $('topology-legend').innerHTML = `
      ${chips.map((text) => `<span class="hero-chip hero-chip--small">${text}</span>`).join('')}
      ${flowPills}
      ${typePills}
    `;
  }

  function updateTopologyOverlay(powerFlow) {
    const titleEl = document.querySelector('.topology-stage__title');
    const descEl = document.querySelector('.topology-stage__desc');
    if (titleEl) {
      titleEl.textContent = `潮流快照 ${compactLabel(systemRows[state.topologyIndex].datetime)}`;
    }
    if (descEl) {
      const summary = powerFlow?.summary || {};
      const minVoltage = Number.isFinite(summary.minVoltagePu) ? summary.minVoltagePu.toFixed(3) : '-';
      const maxCurrent = Number.isFinite(summary.maxCurrentA) ? summary.maxCurrentA.toFixed(1) : '-';
      const overloaded = Number.isFinite(summary.overloadedCount) ? summary.overloadedCount : 0;
      descEl.textContent = `显示节点电压、支路潮流、电流和压降。当前最低电压 ${minVoltage} pu，最大支路电流 ${maxCurrent} A，越限支路 ${overloaded} 条。`;
    }
  }

  */

  function renderTopologyLegend(powerFlow) {
    const summary = powerFlow?.summary || {};
    const minVoltage = Number.isFinite(summary.minVoltagePu) ? `${summary.minVoltagePu.toFixed(3)} pu` : '-';
    const maxLoading = Number.isFinite(summary.maxLoadingPct) ? `${summary.maxLoadingPct.toFixed(1)}%` : '-';
    const lossKw = Number.isFinite(summary.totalLossKw) ? `${summary.totalLossKw.toFixed(1)} kW` : '-';
    const chips = [
      `Flow Snapshot ${compactLabel(systemRows[state.topologyIndex].datetime)}`,
      `Min Voltage ${minVoltage}`,
      `Max Loading ${maxLoading}`,
      `Network Loss ${lossKw}`,
    ];
    const typePills = nodeTypes.map((type) => `
      <div class="legend-pill">
        <span class="legend-pill__dot" style="background:${getNodeTypeColor(type)}"></span>
        <span>${type}</span>
      </div>
    `).join('');
    const flowPills = [
      ['#54d2a2', 'Branch loading normal'],
      ['#ffb347', 'Branch near limit'],
      ['#ff6b6b', 'Branch heavy / low voltage'],
    ].map(([color, label]) => `
      <div class="legend-pill legend-pill--flow">
        <span class="legend-pill__dot" style="background:${color}"></span>
        <span>${label}</span>
      </div>
    `).join('');

    $('topology-legend').innerHTML = `
      ${chips.map((text) => `<span class="hero-chip hero-chip--small">${text}</span>`).join('')}
      ${flowPills}
      ${typePills}
    `;
  }

  function updateTopologyOverlay(powerFlow) {
    const titleEl = document.querySelector('.topology-stage__title');
    const descEl = document.querySelector('.topology-stage__desc');
    if (titleEl) {
      titleEl.textContent = `Flow Snapshot ${compactLabel(systemRows[state.topologyIndex].datetime)}`;
    }
    if (descEl) {
      const summary = powerFlow?.summary || {};
      const minVoltage = Number.isFinite(summary.minVoltagePu) ? summary.minVoltagePu.toFixed(3) : '-';
      const maxCurrent = Number.isFinite(summary.maxCurrentA) ? summary.maxCurrentA.toFixed(1) : '-';
      const overloaded = Number.isFinite(summary.overloadedCount) ? summary.overloadedCount : 0;
      descEl.textContent = `Showing node voltage, branch flow, current, and voltage drop. Min voltage ${minVoltage} pu, max branch current ${maxCurrent} A, overloaded branches ${overloaded}.`;
    }
  }

  function updateSummaryBar(rows) {
    const snapshot = systemRows[state.topologyIndex];
    $('hero-snapshot').textContent = `${compactLabel(snapshot.datetime)} · 当前净负荷 ${fmt(snapshot.netLoadKw)} kW · 日前净负荷 ${fmt(snapshot.dayAheadNetLoadKw)} kW`;
    $('hero-meta').textContent = `系统总负荷 ${fmt(snapshot.totalLoadKw)} kW，本地发电 ${fmt(snapshot.localGenerationKw)} kW，可再生出力 ${fmt(snapshot.renewableGenerationKw)} kW，边际电价代理 ${fmt(snapshot.priceYuanPerKWh, 3)} 元/kWh`;
    $('hero-chips').innerHTML = [
      `${dataset.summary.nodeCount} 个节点`,
      `${dataset.summary.edgeCount} 条支路`,
      `${dataset.summary.switchCount} 个联络开关`,
      `${rows.length} 个当前时间点`,
    ].map((text) => `<span class="hero-chip">${text}</span>`).join('');
    dashboardState.systemSnapshot = {
      datetime: snapshot.datetime,
      totalLoadKw: snapshot.totalLoadKw,
      localGenerationKw: snapshot.localGenerationKw,
      netLoadKw: snapshot.netLoadKw,
      dayAheadNetLoadKw: snapshot.dayAheadNetLoadKw,
      renewableGenerationKw: snapshot.renewableGenerationKw,
      priceYuanPerKWh: snapshot.priceYuanPerKWh,
    };
  }

  function updateKpis(rows) {
    const load = stat(rows.map((row) => row.totalLoadKw));
    const generation = stat(rows.map((row) => row.localGenerationKw));
    const net = stat(rows.map((row) => row.netLoadKw));
    const price = stat(rows.map((row) => row.priceYuanPerKWh));
    const renewableShare = rows.map((row) => {
      const generationKw = Number(row.localGenerationKw);
      return generationKw > 0 ? Number(row.renewableGenerationKw) / generationKw : 0;
    });
    const renewable = stat(renewableShare);

    $('kpi-load').textContent = `${fmt(load.avg)} / ${fmt(load.max)}`;
    $('kpi-generation').textContent = `${fmt(generation.avg)} / ${fmt(generation.max)}`;
    $('kpi-net').textContent = `${fmt(net.min)} / ${fmt(net.max)}`;
    $('kpi-price').textContent = `${fmt(price.avg, 3)} / ${fmt(price.max, 3)}`;
    $('kpi-renewable').textContent = `${fmt((renewable.avg || 0) * 100)}%`;

    dashboardState.kpis = {
      load,
      pv: generation,
      generation,
      net,
      price,
      renewable: { avg: (renewable.avg || 0) * 100 },
    };
  }

  function renderMainChart(rows) {
    const metric = MAIN_METRICS.find((item) => item.key === state.metricKey) || MAIN_METRICS[0];
    const xAxisData = rows.map((row) => row.datetime);
    const option = chartBase(metric.label, xAxisData);
    option.series = [
      lineSeries('实际数据', rows.map((row) => row[metric.key]), metric.color, {
        areaStyle: { color: metric.color, opacity: 0.12 },
      }),
      lineSeries('日前预测', rows.map((row) => row[metric.forecastKey]), '#f4f7ff', {
        type: 'dashed',
        width: 2,
      }),
    ];
    chartMain.setOption(option, true);
  }

  function renderBalanceChart(rows) {
    const xAxisData = rows.map((row) => row.datetime);
    const option = chartBase('负荷 / 发电 / 净负荷 / 电价', xAxisData);
    option.yAxis = [
      option.yAxis,
      {
        type: 'value',
        axisLabel: { color: 'rgba(209,220,241,0.64)' },
        splitLine: { show: false },
      },
    ];
    option.series = [
      lineSeries('实际总负荷', rows.map((row) => row.totalLoadKw), '#5ca8ff'),
      lineSeries('日前总负荷', rows.map((row) => row.dayAheadTotalLoadKw), '#5ca8ff', { type: 'dashed', width: 1.8 }),
      lineSeries('实际本地发电', rows.map((row) => row.localGenerationKw), '#ffd166'),
      lineSeries('日前本地发电', rows.map((row) => row.dayAheadLocalGenerationKw), '#ffd166', { type: 'dashed', width: 1.8 }),
      lineSeries('实际净负荷', rows.map((row) => row.netLoadKw), '#29d3ae'),
      lineSeries('电价代理', rows.map((row) => row.priceYuanPerKWh), '#ff7a90', { yAxisIndex: 1, type: 'dashed', width: 1.6 }),
    ];
    chartMix.setOption(option, true);
  }

  function renderTopologyChart() {
    const filter = state.topologyFilter;
    const visibleNodeIds = new Set(
      filter === 'all'
        ? nodes.map((node) => Number(node.id))
        : nodes.filter((node) => node.nodeType === filter).map((node) => Number(node.id))
    );
    const index = state.topologyIndex;

    const graphNodes = nodes.map((node) => {
      const nodeId = Number(node.id);
      const loadKw = Number(node.series.loadKw[index] || 0);
      const generationSeries = getNodeGenerationSeries(node);
      const forecastBundle = getNodeForecastBundle(node);
      const generationKw = Number(generationSeries[index] || 0);
      const forecastGenerationKw = Number(forecastBundle.generationKw[index] || 0);
      const emphasis = nodeId === state.selectedNodeId;
      const active = visibleNodeIds.has(nodeId);
      const nodeType = String(node.nodeType || '');
      const symbolSize = 26 + Math.min(22, Math.max(loadKw, generationKw, forecastGenerationKw) / 18);
      return {
        id: String(node.id),
        name: String(node.id),
        x: node.x * 1080,
        y: node.y * 620,
        value: [loadKw, generationKw],
        symbol: nodeType.includes('储能') ? 'diamond' : nodeType.includes('光伏') || nodeType.includes('风电') ? 'roundRect' : 'circle',
        symbolSize,
        label: {
          show: true,
          formatter: `{id|${node.id}}\n{name|${nodeType.replace('节点', '')}}`,
          rich: {
            id: { color: '#f8fbff', fontWeight: 700, fontSize: 13, lineHeight: 18 },
            name: { color: 'rgba(242,246,255,0.82)', fontSize: 11, lineHeight: 14 },
          },
        },
        itemStyle: {
          color: getNodeTypeColor(nodeType),
          opacity: active ? 0.96 : 0.16,
          borderColor: emphasis ? '#ffffff' : 'rgba(9,16,26,0.18)',
          borderWidth: emphasis ? 3 : 1.2,
          shadowBlur: emphasis ? 26 : 14,
          shadowColor: emphasis ? 'rgba(255,255,255,0.28)' : 'rgba(0,0,0,0.22)',
        },
        tooltip: {
          formatter: [
            `<strong>${node.name}</strong>`,
            `${node.nodeType}`,
            `实际负荷：${fmt(loadKw)} kW`,
            `实际发电：${fmt(generationKw)} kW`,
            `日前发电：${fmt(forecastGenerationKw)} kW`,
            `SOC：${node.series.socPct[index] == null ? '-' : `${fmt(node.series.socPct[index])}%`}`,
          ].join('<br/>'),
        },
      };
    });

    const graphEdges = edges.map((edge) => {
      const active = visibleNodeIds.has(edge.source) || visibleNodeIds.has(edge.target);
      return {
        source: String(edge.source),
        target: String(edge.target),
        lineStyle: {
          color: edge.isSwitch ? '#ffb347' : 'rgba(198,210,233,0.78)',
          opacity: active ? 0.92 : 0.12,
          width: edge.isSwitch ? 2.8 : 2.2,
          type: edge.isSwitch ? 'dashed' : 'solid',
          curveness: edge.isSwitch ? 0.08 : 0.0,
        },
        tooltip: {
          formatter: [
            `<strong>支路 ${edge.id}</strong>`,
            `${edge.source} → ${edge.target}`,
            `R=${fmt(edge.resistance, 4)} Ω`,
            `X=${fmt(edge.reactance, 4)} Ω`,
            `电流上限：${fmt(edge.currentLimitA)} A`,
            edge.isSwitch ? '联络开关' : '常规支路',
          ].join('<br/>'),
        },
      };
    });

    chartTopology.setOption({
      backgroundColor: 'transparent',
      animationDuration: 520,
      tooltip: {},
      graphic: [
        {
          type: 'rect',
          left: 0,
          top: 0,
          shape: { width: 1120, height: 660 },
          style: {
            fill: 'rgba(255,255,255,0.02)',
            stroke: 'rgba(173,194,227,0.08)',
            lineWidth: 1,
            shadowBlur: 22,
            shadowColor: 'rgba(0,0,0,0.18)',
          },
          silent: true,
        },
      ],
      series: [
        {
          type: 'graph',
          layout: 'none',
          roam: true,
          draggable: false,
          edgeSymbol: ['none', 'none'],
          edgeLabel: { show: false },
          data: graphNodes,
          links: graphEdges,
          emphasis: { focus: 'adjacency' },
        },
      ],
    }, true);
  }

  function renderTopologyChart() {
    const filter = state.topologyFilter;
    const visibleNodeIds = new Set(
      filter === 'all'
        ? nodes.map((node) => Number(node.id))
        : nodes.filter((node) => node.nodeType === filter).map((node) => Number(node.id))
    );
    const index = state.topologyIndex;
    const powerFlow = computePowerFlow(index);
    const nodeStates = powerFlow.nodeResults;
    const edgeStates = powerFlow.edgeResults;

    updateTopologyOverlay(powerFlow);
    renderTopologyLegend(powerFlow);

    const graphNodes = nodes.map((node) => {
      const nodeId = Number(node.id);
      const loadKw = Number(node.series.loadKw[index] || 0);
      const reactiveLoadKvar = Number(node?.series?.reactiveLoadKvar?.[index] || 0);
      const generationSeries = getNodeGenerationSeries(node);
      const forecastBundle = getNodeForecastBundle(node);
      const generationKw = Number(generationSeries[index] || 0);
      const reactiveGenerationKvar = Number(node?.series?.reactiveGenerationKvar?.[index] || 0);
      const forecastGenerationKw = Number(forecastBundle.generationKw[index] || 0);
      const emphasis = nodeId === state.selectedNodeId;
      const active = visibleNodeIds.has(nodeId);
      const nodeType = String(node.nodeType || '');
      const nodeFlow = nodeStates.get(nodeId) || {};
      const voltageColor = getVoltageSeverityColor(nodeFlow.voltagePu);
      const symbolSize = 26 + Math.min(22, Math.max(loadKw, generationKw, forecastGenerationKw) / 18);

      return {
        id: String(node.id),
        name: String(node.id),
        x: node.x * 1080,
        y: node.y * 620,
        value: [loadKw, generationKw],
        symbol: nodeType.includes('鍌ㄨ兘') ? 'diamond' : nodeType.includes('鍏変紡') || nodeType.includes('椋庣數') ? 'roundRect' : 'circle',
        symbolSize,
        label: {
          show: true,
          formatter: `{id|${node.id}}\n{name|${nodeType.replace('鑺傜偣', '')}}\n{v|${Number.isFinite(nodeFlow.voltagePu) ? `${nodeFlow.voltagePu.toFixed(3)} pu` : '--'}}`,
          rich: {
            id: { color: '#f8fbff', fontWeight: 700, fontSize: 13, lineHeight: 18 },
            name: { color: 'rgba(242,246,255,0.82)', fontSize: 11, lineHeight: 14 },
            v: { color: voltageColor, fontSize: 10, lineHeight: 14, fontWeight: 600 },
          },
        },
        itemStyle: {
          color: getNodeTypeColor(nodeType),
          opacity: active ? 0.96 : 0.16,
          borderColor: emphasis ? '#ffffff' : voltageColor,
          borderWidth: emphasis ? 3.2 : 1.6,
          shadowBlur: emphasis ? 28 : 16,
          shadowColor: emphasis ? 'rgba(255,255,255,0.28)' : `${voltageColor}55`,
        },
        tooltip: {
          formatter: [
            `<strong>${node.name}</strong>`,
            `${node.nodeType}`,
            `Voltage: ${Number.isFinite(nodeFlow.voltagePu) ? `${nodeFlow.voltagePu.toFixed(3)} pu / ${fmt(nodeFlow.voltageKV, 2)} kV` : 'offline'}`,
            `P load: ${fmt(loadKw)} kW`,
            `Q load: ${fmt(reactiveLoadKvar)} kvar`,
            `P generation: ${fmt(generationKw)} kW`,
            `Q generation: ${fmt(reactiveGenerationKvar)} kvar`,
            `Net injection: ${fmtSigned(-(nodeFlow.netDemandKw || 0))} kW / ${fmtSigned(-(nodeFlow.netReactiveDemandKvar || 0))} kvar`,
            `Day-ahead generation: ${fmt(forecastGenerationKw)} kW`,
            `SOC: ${node.series.socPct[index] == null ? '-' : `${fmt(node.series.socPct[index])}%`}`,
          ].join('<br/>'),
        },
      };
    });

    const graphEdges = edges.map((edge) => {
      const active = visibleNodeIds.has(edge.source) || visibleNodeIds.has(edge.target);
      const flow = edgeStates.get(Number(edge.id));
      const directionForward = !flow || flow.sendingPowerKw >= 0;
      const loadingPct = flow?.loadingPct;
      const lineColor = getLoadingSeverityColor(loadingPct, edge);
      const lineWidth = edge.isSwitch
        ? 2.8
        : (Number.isFinite(loadingPct) ? 2.2 + Math.min(4.8, loadingPct / 18) : 2.2);
      const lineOpacity = Number(edge.status) === 1 ? (active ? 0.96 : 0.18) : (active ? 0.72 : 0.12);

      return {
        source: String(directionForward ? edge.source : edge.target),
        target: String(directionForward ? edge.target : edge.source),
        lineStyle: {
          color: lineColor,
          opacity: lineOpacity,
          width: lineWidth,
          type: edge.isSwitch || Number(edge.status) !== 1 ? 'dashed' : 'solid',
          curveness: edge.isSwitch ? 0.08 : 0.0,
        },
        tooltip: {
          formatter: [
            `<strong>Line ${edge.id}</strong>`,
            `${edge.source} -> ${edge.target}`,
            flow ? `Flow: ${fmt(flow.sendingPowerKw)} kW / ${fmt(flow.sendingReactiveKvar)} kvar` : 'Flow: unavailable',
            flow ? `Current: ${fmt(flow.currentA, 1)} A` : 'Current: -',
            flow ? `Loading: ${fmt(flow.loadingPct, 1)}%` : 'Loading: -',
            flow ? `Voltage drop: ${fmt(flow.voltageDropPct, 2)}%` : 'Voltage drop: -',
            flow ? `Loss: ${fmt(flow.lossKw, 2)} kW` : 'Loss: -',
            `R=${fmt(edge.resistance, 4)}`,
            `X=${fmt(edge.reactance, 4)}`,
            `Current limit: ${fmt(edge.currentLimitA)} A`,
            edge.isSwitch ? (Number(edge.status) === 1 ? 'Tie switch (closed)' : 'Tie switch (open)') : 'Feeder branch',
          ].join('<br/>'),
        },
      };
    });

    dashboardState.topology = {
      filter: state.topologyFilter,
      snapshotTime: systemRows[state.topologyIndex].datetime,
      visibleNodes: state.topologyFilter === 'all'
        ? nodes.length
        : nodes.filter((node) => node.nodeType === state.topologyFilter).length,
      selectedNodeId: state.selectedNodeId,
      powerFlow: {
        minVoltagePu: powerFlow.summary.minVoltagePu,
        maxLoadingPct: powerFlow.summary.maxLoadingPct,
        totalLossKw: powerFlow.summary.totalLossKw,
        rootSupplyKw: powerFlow.summary.rootSupplyKw,
      },
    };

    chartTopology.setOption({
      backgroundColor: 'transparent',
      animationDuration: 520,
      tooltip: {},
      graphic: [
        {
          type: 'rect',
          left: 0,
          top: 0,
          shape: { width: 1120, height: 660 },
          style: {
            fill: 'rgba(255,255,255,0.02)',
            stroke: 'rgba(173,194,227,0.08)',
            lineWidth: 1,
            shadowBlur: 22,
            shadowColor: 'rgba(0,0,0,0.18)',
          },
          silent: true,
        },
      ],
      series: [
        {
          type: 'graph',
          layout: 'none',
          roam: true,
          draggable: false,
          edgeSymbol: ['none', 'arrow'],
          edgeSymbolSize: 8,
          edgeLabel: { show: false },
          data: graphNodes,
          links: graphEdges,
          emphasis: { focus: 'adjacency' },
        },
      ],
    }, true);
  }

  function renderNodeChart(rows) {
    const node = nodeMap.get(state.selectedNodeId) || nodes[0];
    if (!node) return;

    const options = buildNodeForecastOptions(node);
    nodeForecastMetricEl.innerHTML = options.map((item) => `<option value="${item.key}">${item.label}</option>`).join('');
    if (!options.find((item) => item.key === state.nodeForecastMetric)) {
      state.nodeForecastMetric = options[0].key;
    }
    nodeForecastMetricEl.value = state.nodeForecastMetric;

    const labels = rows.map((row) => row.datetime);
    const indices = rows.map((row) => systemRows.indexOf(row));
    const generationSeries = getNodeGenerationSeries(node);
    const forecastMap = getNodeForecastBundle(node);
    const actualMap = {
      loadKw: node.series.loadKw,
      generationKw: generationSeries,
      solarKw: node.nodeType.includes('光伏') ? generationSeries : generationSeries.map(() => 0),
      windKw: node.nodeType.includes('风电') ? generationSeries : generationSeries.map(() => 0),
    };
    const actualData = indices.map((index) => actualMap[state.nodeForecastMetric]?.[index] ?? 0);
    const forecastData = indices.map((index) => forecastMap[state.nodeForecastMetric]?.[index] ?? 0);
    const snapshotIndex = state.topologyIndex;

    $('node-detail-title').textContent = `${node.name} · ${node.nodeType}`;
    $('node-detail-meta').textContent = `${node.electricType || '-'} · 典型曲线 ${node.curveType || '-'} · 峰值负荷 ${fmt(node.peakLoadKw)} kW · 峰值发电 ${fmt(node.peakGenerationKw)} kW`;
    $('node-detail-stats').innerHTML = [
      ['当前负荷', `${fmt(node.series.loadKw[snapshotIndex])} kW`],
      ['当前发电', `${fmt(generationSeries[snapshotIndex])} kW`],
      ['当前净负荷', `${fmt(Number(node.series.loadKw[snapshotIndex] || 0) - Number(generationSeries[snapshotIndex] || 0))} kW`],
      ['SOC', node.series.socPct[snapshotIndex] == null ? '-' : `${fmt(node.series.socPct[snapshotIndex])}%`],
    ].map(([label, value]) => `
      <div class="node-stat">
        <div class="node-stat__label">${label}</div>
        <div class="node-stat__value">${value}</div>
      </div>
    `).join('');
    $('node-forecast-hint').textContent = `当前展示 ${options.find((item) => item.key === state.nodeForecastMetric)?.label || '节点预测'}，实线为实际数据，虚线为日前预测。`;

    const option = chartBase(`${node.name} 节点预测对比`, labels);
    option.series = [
      lineSeries('实际数据', actualData, getNodeTypeColor(node.nodeType), {
        areaStyle: { color: getNodeTypeColor(node.nodeType), opacity: 0.1 },
      }),
      lineSeries('日前预测', forecastData, '#f4f7ff', { type: 'dashed', width: 2 }),
    ];
    chartNode.setOption(option, true);

    dashboardState.selectedNode = {
      id: Number(node.id),
      name: node.name,
      nodeType: node.nodeType,
      metric: state.nodeForecastMetric,
        snapshot: {
          loadKw: node.series.loadKw[snapshotIndex],
          generationKw: generationSeries[snapshotIndex],
          socPct: node.series.socPct[snapshotIndex],
        },
      };
  }

  function updateTables(rows) {
    renderNodeTable(
      $('node-table'),
      currentNodeSnapshot(state.topologyIndex)
        .filter((row) => state.topologyFilter === 'all' || row.nodeType === state.topologyFilter)
        .slice(0, 16)
    );
    renderSystemTable($('table'), rows.slice(0, 48));
  }

  function updateDecisionBadge() {
    if (decisionObjectiveEl) decisionObjectiveEl.value = state.decisionObjective;
  }

  function updateDashboardState(rows) {
    const metric = MAIN_METRICS.find((item) => item.key === state.metricKey) || MAIN_METRICS[0];
    dashboardState.filters = {
      start: systemRows[state.filteredStart].datetime,
      end: systemRows[state.filteredEnd].datetime,
      metric: state.metricKey,
      metricLabel: metric.label,
      decisionObjective: state.decisionObjective,
      decisionObjectiveLabel: getObjectiveLabel(state.decisionObjective),
    };
    dashboardState.topology = {
      filter: state.topologyFilter,
      snapshotTime: systemRows[state.topologyIndex].datetime,
      visibleNodes: state.topologyFilter === 'all'
        ? nodes.length
        : nodes.filter((node) => node.nodeType === state.topologyFilter).length,
      selectedNodeId: state.selectedNodeId,
      powerFlow: dashboardState.topology?.powerFlow || null,
    };
    dashboardState.decision.objective = state.decisionObjective;
    dashboardState.decision.objectiveLabel = getObjectiveLabel(state.decisionObjective);
    publishDashboardState();
  }

  function render() {
    const rows = filteredRows();
    updateSummaryBar(rows);
    updateKpis(rows);
    updateDecisionBadge();
    renderMainChart(rows);
    renderBalanceChart(rows);
    renderTopologyChart();
    renderNodeChart(rows);
    updateTables(rows);
    updateDashboardState(rows);
  }

  chartTopology.on('click', (params) => {
    if (!params?.data?.id) return;
    state.selectedNodeId = Number(params.data.id);
    render();
  });

  $('apply').addEventListener('click', () => {
    const startIndex = Number(startEl.value);
    const endIndex = Number(endEl.value);
    state.filteredStart = Math.min(startIndex, endIndex);
    state.filteredEnd = Math.max(startIndex, endIndex);
    if (state.topologyIndex < state.filteredStart || state.topologyIndex > state.filteredEnd) {
      state.topologyIndex = state.filteredEnd;
      topologyTimeEl.value = String(state.topologyIndex);
    }
    render();
  });

  $('reset').addEventListener('click', () => {
    state.filteredStart = 0;
    state.filteredEnd = systemRows.length - 1;
    state.metricKey = 'totalLoadKw';
    state.topologyFilter = 'all';
    state.topologyIndex = Math.min(systemRows.length - 1, Math.max(0, Math.floor(systemRows.length * 0.7)));
    state.selectedNodeId = preferredNode ? Number(preferredNode.id) : 1;
    state.nodeForecastMetric = 'loadKw';
    state.decisionObjective = 'economic';
    startEl.value = '0';
    endEl.value = String(systemRows.length - 1);
    metricEl.value = state.metricKey;
    topologyFilterEl.value = state.topologyFilter;
    topologyTimeEl.value = String(state.topologyIndex);
    if (decisionObjectiveEl) decisionObjectiveEl.value = state.decisionObjective;
    render();
  });

  $('download').addEventListener('click', () => {
    const rows = filteredRows().map((row) => ({
      Datetime: row.datetime,
      实际总负荷_kW: row.totalLoadKw,
      日前总负荷_kW: row.dayAheadTotalLoadKw,
      实际本地发电_kW: row.localGenerationKw,
      日前本地发电_kW: row.dayAheadLocalGenerationKw,
      实际净负荷_kW: row.netLoadKw,
      日前净负荷_kW: row.dayAheadNetLoadKw,
      电价代理_元每kWh: row.priceYuanPerKWh,
    }));
    const csv = buildCsv(rows, ['Datetime', '实际总负荷_kW', '日前总负荷_kW', '实际本地发电_kW', '日前本地发电_kW', '实际净负荷_kW', '日前净负荷_kW', '电价代理_元每kWh']);
    downloadText(`33bus_compare_${state.filteredStart}_${state.filteredEnd}.csv`, csv);
  });

  metricEl.addEventListener('change', () => {
    state.metricKey = metricEl.value;
    render();
  });

  topologyFilterEl.addEventListener('change', () => {
    state.topologyFilter = topologyFilterEl.value;
    render();
  });

  topologyTimeEl.addEventListener('change', () => {
    state.topologyIndex = Number(topologyTimeEl.value);
    render();
  });

  nodeForecastMetricEl.addEventListener('change', () => {
    state.nodeForecastMetric = nodeForecastMetricEl.value;
    render();
  });

  if (decisionObjectiveEl) {
    decisionObjectiveEl.addEventListener('change', () => {
      state.decisionObjective = decisionObjectiveEl.value;
      updateDecisionBadge();
      updateDashboardState(filteredRows());
      refreshDecision();
    });
  }

  $('hero-open-assistant').addEventListener('click', () => {
    window.dispatchEvent(new CustomEvent('assistant:open'));
  });

  function setForecastHint(text) {
    $('forecast-hint').textContent = text;
  }

  function setDecisionHint(text) {
    $('decision-hint').textContent = text;
  }

  async function refreshForecast() {
    const config = getForecastConfig(forecastTypeEl.value);
    dashboardState.forecast.key = config.key;
    setForecastHint(`数据源：${config.file}（加载中...）`);
    try {
      const [mainRows, agentRows] = await Promise.all([
        loadCsv(config.file),
        config.agentFile ? loadCsvOptional(config.agentFile) : Promise.resolve(null),
      ]);
      const rows = mainRows.map((row) => ({ datetime: row.Datetime, value: Number(row[config.valueKey]) }));
      const agent = (agentRows || []).map((row) => ({ datetime: row.Datetime, value: Number(row[config.valueKey]) }));
      const agentMap = new Map(agent.map((row) => [row.datetime, row.value]));
      const option = chartBase(`${config.label}预测（未来 12h）`, rows.map((row) => row.datetime));
      option.series = [
        lineSeries(config.label, rows.map((row) => row.value), config.color, {
          areaStyle: { color: config.color, opacity: 0.12 },
        }),
      ];
      if (agent.length) {
        option.series.push(lineSeries(`${config.label}（Agent）`, rows.map((row) => agentMap.get(row.datetime) ?? null), config.agentColor, {
          type: 'dashed',
          width: 2,
        }));
      }
      chartForecast.setOption(option, true);
      const hint = `数据源：${config.file}${agent.length ? ` · Agent补充 ${agent.length} 行` : ''}`;
      setForecastHint(hint);
      dashboardState.forecast.ready = true;
      dashboardState.forecast.hint = hint;
      dashboardState.forecast.rows = rows.length;
      dashboardState.forecast.agentRows = agent.length;
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      chartForecast.setOption(chartBase(`${config.label}预测（未来 12h）`, []), true);
      setForecastHint(`预测文件不可用：${message}`);
      dashboardState.forecast.ready = false;
      dashboardState.forecast.hint = `预测文件不可用：${message}`;
      dashboardState.forecast.rows = 0;
      dashboardState.forecast.agentRows = 0;
    } finally {
      publishDashboardState();
    }
  }

  async function runPredictOnce() {
    const button = $('forecast-run');
    button.disabled = true;
    const oldText = button.textContent;
    button.textContent = '预测中...';
    setForecastHint('正在基于当前 33 节点系统重新生成 12h 预测...');
    try {
      const response = await fetch(ASSISTANT_PREDICT12H, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          history_file: 'vpp_24h15min_data.csv',
          window_hours: 24,
          horizon_hours: 12,
          step_minutes: 15,
          retrain: true,
        }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      setForecastHint(`预测已刷新：${(payload.files || []).join(', ') || 'ok'}`);
      await refreshForecast();
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      setForecastHint(`运行预测失败：${message}`);
    } finally {
      button.disabled = false;
      button.textContent = oldText || '运行预测';
    }
  }

  async function refreshDecision() {
    const file = 'data/output/Market_decision_12h.csv';
    const objectiveLabel = getObjectiveLabel(state.decisionObjective);
    setDecisionHint(`数据源：${file} · 当前目标：${objectiveLabel}（加载中...）`);
    try {
      const rows = await loadCsv(file);
      const option = chartBase(`储能 / 购售电调度（${objectiveLabel}）`, rows.map((row) => row.Datetime));
      option.yAxis = [
        option.yAxis,
        {
          type: 'value',
          axisLabel: { color: 'rgba(209,220,241,0.64)' },
          splitLine: { show: false },
        },
      ];
      option.series = [
        {
          name: '电池功率',
          type: 'bar',
          data: rows.map((row) => Number(row.Battery_Power_kW)),
          itemStyle: { color: 'rgba(155,93,229,0.8)' },
        },
        lineSeries('电网功率', rows.map((row) => Number(row.Grid_Power_kW)), '#5ca8ff'),
        lineSeries('SOC', rows.map((row) => Number(row.SOC_kWh)), '#ffd166', { yAxisIndex: 1, width: 1.9 }),
        lineSeries('电价', rows.map((row) => Number(row.Price_yuan_per_kWh)), '#ff7a90', { yAxisIndex: 1, type: 'dashed', width: 1.5 }),
      ];
      chartDecision.setOption(option, true);
      const hint = `数据源：${file} · 当前目标：${objectiveLabel} · ${rows.length} 行`;
      setDecisionHint(hint);
      dashboardState.decision.ready = true;
      dashboardState.decision.hint = hint;
      dashboardState.decision.rows = rows.length;
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      chartDecision.setOption(chartBase(`储能 / 购售电调度（${objectiveLabel}）`, []), true);
      setDecisionHint(`决策文件不可用：${message}`);
      dashboardState.decision.ready = false;
      dashboardState.decision.hint = `决策文件不可用：${message}`;
      dashboardState.decision.rows = 0;
    } finally {
      dashboardState.decision.objective = state.decisionObjective;
      dashboardState.decision.objectiveLabel = objectiveLabel;
      publishDashboardState();
    }
  }

  async function runDecisionOnce() {
    const button = $('decision-run');
    button.disabled = true;
    const oldText = button.textContent;
    const objectiveLabel = getObjectiveLabel(state.decisionObjective);
    button.textContent = '生成中...';
    setDecisionHint(`正在基于当前预测生成 12h ${objectiveLabel} 调度...`);
    try {
      const response = await fetch(ASSISTANT_DECISION12H, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          history_file: 'vpp_24h15min_data.csv',
          load_forecast: 'output/Load_forecast_12h.csv',
          pv_forecast: 'output/PV_forecast_12h.csv',
          output_file: 'output/Market_decision_12h.csv',
          horizon_hours: 12,
          step_minutes: 15,
          window_hours: 24,
          capacity_kwh: 1600,
          p_max_kw: 400,
          objective: state.decisionObjective,
        }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      setDecisionHint(`决策已刷新：${(payload.files || []).join(', ') || 'ok'} · 当前目标：${objectiveLabel}`);
      await refreshDecision();
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      setDecisionHint(`生成决策失败：${message}`);
    } finally {
      button.disabled = false;
      button.textContent = oldText || '生成决策';
    }
  }

  render();
  await refreshForecast();
  await refreshDecision();

  forecastTypeEl.addEventListener('change', refreshForecast);
  $('forecast-run').addEventListener('click', runPredictOnce);
  $('decision-run').addEventListener('click', runDecisionOnce);

  const assistantBridge = {
    getSnapshot: () => window.__dashboardState || JSON.parse(JSON.stringify(dashboardState)),
    refreshData: async () => render(),
    refreshForecast,
    refreshDecision,
    getDecisionObjective: () => state.decisionObjective,
    getDecisionObjectiveLabel: () => getObjectiveLabel(state.decisionObjective),
  };
  publishDashboardState();
  initAssistant(assistantBridge);
}

window.addEventListener('DOMContentLoaded', () => {
  main().catch((error) => {
    console.error(error);
    alert(`页面初始化失败：\n${error && error.message ? error.message : String(error)}`);
  });
});
