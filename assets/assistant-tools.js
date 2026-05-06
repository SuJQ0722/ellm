(function initAssistantTools(global) {
  function resolveApiRoot() {
    const fromGlobal = typeof global.ASSISTANT_API_ROOT === 'string' ? global.ASSISTANT_API_ROOT : '';
    const fromStorage = typeof global.localStorage?.getItem === 'function'
      ? global.localStorage.getItem('assistant.apiRoot')
      : '';
    const fromQuery = (() => {
      try {
        const params = new URLSearchParams(global.location?.search || '');
        return params.get('api') || '';
      } catch (error) {
        return '';
      }
    })();

    const candidate = String(fromGlobal || fromStorage || fromQuery || '').trim();
    if (candidate) {
      return candidate.replace(/\/$/, '');
    }

    const protocol = global.location?.protocol || 'http:';
    const hostname = global.location?.hostname || '127.0.0.1';
    return `${protocol}//${hostname}:8000`;
  }

  const API_ROOT = resolveApiRoot();
  const MAX_FILE_CHARS = 200000;

  const DEFAULT_TOOL_DEFINITIONS = [
    {
      name: 'summarizeCurrentDashboard',
      label: '总结当前页面',
      description: '读取当前筛选、KPI 与图表状态，生成摘要。',
      danger: 'safe',
      requiresConfirmation: false,
    },
    {
      name: 'readDataFile',
      label: '读取数据文件',
      description: '读取 data/ 下的文本或 CSV 文件内容作为上下文。',
      danger: 'safe',
      requiresConfirmation: false,
      parameters: ['path'],
    },
    {
      name: 'runForecast',
      label: '运行 12h 预测',
      description: '调用本地预测能力，生成未来 12 小时负荷与光伏预测文件。',
      danger: 'safe',
      requiresConfirmation: false,
    },
    {
      name: 'runDecision',
      label: '生成 12h 决策',
      description: '根据历史数据和预测结果生成 12 小时市场决策文件。',
      danger: 'guarded',
      requiresConfirmation: false,
    },
    {
      name: 'writeAgentFile',
      label: '写入 Agent 文件',
      description: '让模型把结果写入指定的 _agent.csv 文件。',
      danger: 'high',
      requiresConfirmation: true,
      parameters: ['targetPath', 'prompt'],
    },
    {
      name: 'webSearch',
      label: '联网搜索',
      description: '搜索互联网获取电力市场、天气、政策等实时信息。',
      danger: 'safe',
      requiresConfirmation: false,
      parameters: ['query', 'engine', 'max_results'],
    },
    {
      name: 'fetchPage',
      label: '抓取网页',
      description: '获取指定URL的网页内容，提取正文文本。',
      danger: 'safe',
      requiresConfirmation: false,
      parameters: ['url', 'max_chars'],
    },
    {
      name: 'queryKnowledgeBase',
      label: '知识库检索',
      description: '从本地知识库（政策文档、技术手册、系统参数）中检索相关信息。',
      danger: 'safe',
      requiresConfirmation: false,
      parameters: ['question', 'top_k'],
    },
  ];

  function truncateText(text) {
    if (text.length <= MAX_FILE_CHARS) {
      return { text, truncated: false };
    }
    return {
      text: `${text.slice(0, MAX_FILE_CHARS)}\n\n[内容已截断，超过 ${MAX_FILE_CHARS} 字符]`,
      truncated: true,
    };
  }

  async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const message = payload.error || `HTTP ${response.status}`;
      throw new Error(message);
    }
    return payload;
  }

  function formatStatBlock(label, stat) {
    if (!stat) return `${label}: -`;
    return `${label}: 均值 ${stat.avg ?? '-'}，峰值 ${stat.max ?? '-'}`;
  }

  function normalizePathCandidate(rawPath) {
    return String(rawPath || '').replace(/\\/g, '/').trim().replace(/^\.?\//, '');
  }

  function resolveDataPath(rawPath) {
    const normalized = normalizePathCandidate(rawPath);
    if (!normalized) {
      throw new Error('路径不能为空');
    }
    if (normalized.includes('..')) {
      throw new Error('路径不能包含 ..');
    }
    if (normalized.startsWith('data/')) {
      return normalized;
    }
    if (normalized.startsWith('output/')) {
      return `data/${normalized}`;
    }
    if (normalized.includes('/')) {
      return `data/${normalized}`;
    }
    return /\.[a-z0-9]+$/i.test(normalized)
      ? `data/${normalized}`
      : `data/output/${normalized}`;
  }

  function formatDashboardSummary(snapshot) {
    if (!snapshot) return '当前还没有可用的页面状态。';

    const sections = [];
    if (snapshot.filters) {
      sections.push(
        `筛选范围：${snapshot.filters.start || '-'} 到 ${snapshot.filters.end || '-'}`,
        `当前指标：${snapshot.filters.metricLabel || snapshot.filters.metric || '-'}`,
      );
    }
    if (snapshot.kpis) {
      const generationStat = snapshot.kpis.generation || snapshot.kpis.pv || null;
      sections.push(
        formatStatBlock('负荷', snapshot.kpis.load),
        formatStatBlock('本地发电', generationStat),
        formatStatBlock('电价', snapshot.kpis.price),
      );
    }
    if (snapshot.forecast) {
      sections.push(`预测状态：${snapshot.forecast.ready ? '已就绪' : '缺失'}，${snapshot.forecast.hint || '暂无提示'}`);
    }
    if (snapshot.decision) {
      sections.push(`决策状态：${snapshot.decision.ready ? '已就绪' : '缺失'}，${snapshot.decision.hint || '暂无提示'}`);
    }
    return sections.join('\n');
  }

  function createAssistantTools(options = {}) {
    const dashboardProvider = typeof options.dashboardProvider === 'function'
      ? options.dashboardProvider
      : () => null;

    async function fetchToolManifest() {
      try {
        const payload = await requestJson(`${API_ROOT}/assistant/tools`, { cache: 'no-store' });
        return Array.isArray(payload.tools) && payload.tools.length ? payload.tools : DEFAULT_TOOL_DEFINITIONS;
      } catch (error) {
        return DEFAULT_TOOL_DEFINITIONS;
      }
    }

    async function checkHealth() {
      const response = await fetch(`${API_ROOT}/health`, { cache: 'no-store' });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      return response.json();
    }

    async function chat(payload, signal) {
      return requestJson(`${API_ROOT}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal,
      });
    }

    async function planAssist(payload, signal) {
      return requestJson(`${API_ROOT}/assist`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal,
      });
    }

    async function runForecast(args = {}, signal) {
      return requestJson(`${API_ROOT}/predict12h`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          history_file: 'vpp_24h15min_data.csv',
          window_hours: 24,
          horizon_hours: 12,
          step_minutes: 15,
          retrain: true,
          ...args,
        }),
        signal,
      });
    }

    async function runDecision(args = {}, signal) {
      return requestJson(`${API_ROOT}/decision12h`, {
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
          objective: 'economic',
          ...args,
        }),
        signal,
      });
    }

    async function readDataFile(args = {}, signal) {
      const resolved = resolveDataPath(args.path);
      const response = await fetch(encodeURI(`./${resolved}`), {
        cache: 'no-store',
        signal,
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} ${response.statusText}`);
      }
      const rawText = await response.text();
      const { text, truncated } = truncateText(rawText);
      return {
        ok: true,
        path: resolved,
        name: resolved.split('/').pop() || resolved,
        size: rawText.length,
        text,
        truncated,
      };
    }

    async function writeAgentFile(args = {}, signal) {
      return requestJson(`${API_ROOT}/agent/write-target`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_path: args.targetPath,
          prompt: args.prompt,
          messages: args.messages || [],
          temperature: args.temperature ?? 0.4,
          max_tokens: args.max_tokens ?? 6144,
        }),
        signal,
      });
    }

    async function summarizeCurrentDashboard() {
      const snapshot = dashboardProvider();
      return {
        ok: true,
        snapshot,
        summary: formatDashboardSummary(snapshot),
      };
    }

    async function executeTool(name, args = {}, context = {}, options2 = {}) {
      const signal = options2.signal;
      switch (name) {
        case 'summarizeCurrentDashboard':
          return summarizeCurrentDashboard();
        case 'readDataFile':
          return readDataFile(args, signal);
        case 'runForecast':
          return runForecast(args, signal);
        case 'runDecision':
          return runDecision(args, signal);
        case 'writeAgentFile':
          return writeAgentFile({
            ...args,
            messages: context.messages || [],
          }, signal);
        case 'webSearch':
          return requestJson(`${API_ROOT}/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              query: args.query || '',
              engine: args.engine || 'auto',
              max_results: args.max_results || 5,
            }),
            signal,
          });
        case 'fetchPage':
          return requestJson(`${API_ROOT}/fetch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              url: args.url || '',
              max_chars: args.max_chars || 8000,
            }),
            signal,
          });
        case 'queryKnowledgeBase':
          return requestJson(`${API_ROOT}/rag/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              question: args.question || '',
              top_k: args.top_k || 5,
              generate_answer: true,
            }),
            signal,
          });
        default:
          throw new Error(`未知工具：${name}`);
      }
    }

    return {
      API_ROOT,
      DEFAULT_TOOL_DEFINITIONS,
      checkHealth,
      chat,
      executeTool,
      fetchToolManifest,
      formatDashboardSummary,
      planAssist,
      resolveDataPath,
      summarizeCurrentDashboard,
      truncateText,
    };
  }

  global.AssistantTools = {
    API_ROOT,
    DEFAULT_TOOL_DEFINITIONS,
    MAX_FILE_CHARS,
    createAssistantTools,
  };
})(window);
