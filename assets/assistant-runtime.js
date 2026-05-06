(function initAssistantRuntime(global) {
  const TARGETS = [
    { value: 'vpp_24h15min_data_agent.csv', label: 'System aggregated data (agent)' },
    { value: 'output/Load_forecast_12h_agent.csv', label: 'Load forecast (agent)' },
    { value: 'output/PV_forecast_12h_agent.csv', label: 'PV forecast (agent)' },
  ];

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return '-';
    if (bytes < 1024) return `${bytes} B`;
    const kb = bytes / 1024;
    if (kb < 1024) return `${kb.toFixed(1)} KB`;
    return `${(kb / 1024).toFixed(2)} MB`;
  }

  function buildAttachmentContext(attachments) {
    if (!attachments.length) return '';
    return attachments.map((item, index) => [
      `【文件${index + 1}】${item.name}`,
      `来源：${item.source}`,
      `大小：${item.sizeLabel}${item.truncated ? '（已截断）' : ''}`,
      '内容：',
      item.text,
    ].join('\n')).join('\n\n');
  }

  function createSuggestion(id, title, body, action, severity = 'info', actionLabel = '处理') {
    return { id, title, body, action, severity, actionLabel };
  }

  function createRuntime(options = {}) {
    const bridge = options.bridge || global.DashboardAssistantBridge || null;
    const store = global.AssistantState.createStore();
    const tools = global.AssistantTools.createAssistantTools({
      dashboardProvider: () => (bridge && typeof bridge.getSnapshot === 'function' ? bridge.getSnapshot() : null),
    });
    const ui = global.AssistantUI.createAssistantUI();
    const observerSuggestions = new Map();
    const plannerSuggestions = new Map();

    function getSnapshot() {
      return bridge && typeof bridge.getSnapshot === 'function' ? bridge.getSnapshot() : null;
    }

    function getCombinedSuggestions() {
      return [...observerSuggestions.values(), ...plannerSuggestions.values()];
    }

    function refreshSuggestions() {
      store.replaceSuggestions(getCombinedSuggestions());
    }

    function render(state) {
      ui.setStatus(state.status);
      ui.setBusy(state.busy);
      ui.renderMessages(state.messages);
      ui.renderFiles(state.attachments);
      ui.renderSuggestions(state.suggestions);
      ui.renderTasks(state.tasks);
      ui.renderApproval(state.pendingApproval);
      ui.renderAmbient(state.suggestions, state.status, state.tasks);
    }

    store.subscribe(render);

    function addGreeting() {
      store.addMessage('assistant', '我会持续观察系统状态，自动给出风险提醒、预测建议和多目标调度建议。你只要直接说目标即可，不需要自己处理数据路径。', {
        includeInHistory: false,
      });
    }

    async function loadToolManifest() {
      const manifest = await tools.fetchToolManifest();
      store.setToolRegistry(manifest);
    }

    async function refreshHealth() {
      try {
        await tools.checkHealth();
        store.setStatus('已连接');
      } catch (_error) {
        store.setStatus('未连接');
      }
      buildObserverSuggestions();
    }

    function buildObserverSuggestions() {
      observerSuggestions.clear();
      const snapshot = getSnapshot();

      if (store.state.status !== '已连接') {
        observerSuggestions.set('agent-offline', createSuggestion(
          'agent-offline',
          '本地 Agent 未连接',
          '当前无法执行规划、预测或决策。确认本地后端启动后，我就可以继续自动处理。',
          null,
          'warn',
        ));
      }

      if (!snapshot) {
        refreshSuggestions();
        return;
      }

      if (snapshot.forecast && !snapshot.forecast.ready) {
        observerSuggestions.set('forecast-missing', createSuggestion(
          'forecast-missing',
          '还没有最新预测结果',
          '建议先补齐 12 小时预测，这样后续调度和风险判断会更稳。',
          { tool: 'runForecast', args: { retrain: true } },
          'info',
          '运行预测',
        ));
      }

      if (snapshot.forecast && snapshot.forecast.ready && snapshot.decision && !snapshot.decision.ready) {
        observerSuggestions.set('decision-missing', createSuggestion(
          'decision-missing',
          '预测已就绪，可以继续生成决策',
          `当前可直接生成 ${snapshot.filters?.decisionObjectiveLabel || '经济优先'} 调度方案。`,
          { tool: 'runDecision', args: {} },
          'info',
          '生成决策',
        ));
      }

      if (snapshot.kpis?.price && Number(snapshot.kpis.price.max) >= 1) {
        observerSuggestions.set('price-high', createSuggestion(
          'price-high',
          '检测到高价时段',
          '当前筛选区间内价格峰值偏高，适合优先查看储能削峰与购电策略。',
          { tool: 'summarizeCurrentDashboard', args: {} },
          'warn',
          '查看摘要',
        ));
      }

      if (snapshot.systemSnapshot) {
        const actual = Number(snapshot.systemSnapshot.netLoadKw || 0);
        const dayAhead = Number(snapshot.systemSnapshot.dayAheadNetLoadKw || 0);
        const delta = Math.abs(actual - dayAhead);
        if (delta >= 120) {
          observerSuggestions.set('net-gap', createSuggestion(
            'net-gap',
            '实际净负荷与日前偏差较大',
            `当前净负荷偏差约 ${delta.toFixed(1)} kW，建议重新检查预测或调度结果。`,
            { tool: 'runForecast', args: { retrain: true } },
            'warn',
            '重新预测',
          ));
        }
      }

      if (snapshot.selectedNode?.snapshot) {
        const nodeNet = Number(snapshot.selectedNode.snapshot.netLoadKw || 0);
        if (nodeNet >= 120) {
          observerSuggestions.set('node-load-high', createSuggestion(
            'node-load-high',
            '选中节点净负荷偏高',
            `${snapshot.selectedNode.name} 当前净负荷较高，建议查看该节点预测对比并关注支撑电源配置。`,
            null,
            'info',
          ));
        }
      }

      refreshSuggestions();
    }

    function syncDashboardState(snapshot) {
      store.setDashboard(snapshot || null);
      buildObserverSuggestions();
    }

    function createAbortController() {
      const controller = new AbortController();
      store.setActiveRun({
        id: global.AssistantState.createId('run'),
        controller,
      });
      return controller;
    }

    function clearActiveRun() {
      store.setActiveRun(null);
      store.setBusy(false);
    }

    function getToolMeta(name) {
      return store.state.toolRegistry.find((item) => item.name === name)
        || global.AssistantTools.DEFAULT_TOOL_DEFINITIONS.find((item) => item.name === name)
        || null;
    }

    function shouldRequireApproval(actions) {
      if (!actions.length) return false;
      const autonomy = store.state.autonomy;
      if (autonomy === 'suggest_only' || autonomy === 'confirm_first') return true;
      return actions.some((action) => {
        const tool = getToolMeta(action.tool);
        return action.requiresConfirmation || (tool && tool.requiresConfirmation);
      });
    }

    function injectActionDefaults(action) {
      if (!action) return action;
      if (action.tool === 'runDecision') {
        const objective = bridge?.getDecisionObjective?.() || 'economic';
        return {
          ...action,
          args: {
            objective,
            ...(action.args || {}),
          },
        };
      }
      return {
        ...action,
        args: action.args || {},
      };
    }

    async function refreshAfterTool(toolName) {
      if (!bridge) return;
      if (toolName === 'runForecast') {
        await bridge.refreshForecast?.();
      } else if (toolName === 'runDecision') {
        await bridge.refreshDecision?.();
      } else if (toolName === 'writeAgentFile') {
        await bridge.refreshForecast?.();
        await bridge.refreshDecision?.();
      } else if (toolName === 'summarizeCurrentDashboard') {
        await bridge.refreshData?.();
      }
      syncDashboardState(getSnapshot());
    }

    async function executeActions(actions, reasonText, taskIds = []) {
      if (!actions.length) return;
      store.setBusy(true);
      const controller = createAbortController();
      const context = { messages: store.state.history.slice() };

      try {
        for (let index = 0; index < actions.length; index += 1) {
          const action = injectActionDefaults(actions[index]);
          const meta = getToolMeta(action.tool);
          const existingTaskId = taskIds[index];
          let task = null;

          if (existingTaskId) {
            task = store.updateTask(existingTaskId, {
              title: action.title || (meta ? meta.label : action.tool),
              detail: action.detail || reasonText || '等待执行。',
              status: 'running',
            });
          }

          if (!task) {
            task = store.pushTask({
              title: action.title || (meta ? meta.label : action.tool),
              detail: action.detail || reasonText || '等待执行。',
              status: 'running',
            });
          }

          try {
            const result = await tools.executeTool(action.tool, action.args || {}, context, { signal: controller.signal });
            store.updateTask(task.id, {
              status: 'success',
              detail: action.successMessage || result.summary || result.filename || '执行完成。',
              result,
            });

            if (action.tool === 'readDataFile' && result?.text) {
              store.addAttachment({
                id: global.AssistantState.createId('attachment'),
                name: result.name,
                source: result.path,
                size: result.size,
                sizeLabel: formatBytes(result.size),
                text: result.text,
                truncated: result.truncated,
              });
              ui.setFileHint(`已读取：${result.name}`);
            }

            if (action.tool === 'summarizeCurrentDashboard' && result.summary) {
              store.addMessage('assistant', result.summary, { includeInHistory: false });
            }

            if (action.tool === 'writeAgentFile' && result.text) {
              store.addMessage('assistant', result.text, { includeInHistory: true });
            }

            await refreshAfterTool(action.tool);
          } catch (error) {
            const message = error?.message || String(error);
            store.updateTask(task.id, {
              status: controller.signal.aborted ? 'cancelled' : 'error',
              detail: message,
            });
            if (!controller.signal.aborted) {
              store.addMessage('assistant', `任务失败：${message}`, { includeInHistory: false });
            }
            break;
          }
        }
      } finally {
        clearActiveRun();
      }
    }

    function queueActions(actions, reasonText) {
      const normalized = actions.map((action) => injectActionDefaults(action));
      if (!normalized.length) return;
      if (shouldRequireApproval(normalized)) {
        const pendingTasks = [];
        normalized.forEach((action) => {
          const meta = getToolMeta(action.tool);
          const task = store.pushTask({
            title: action.title || (meta ? meta.label : action.tool),
            detail: action.detail || reasonText || '等待执行。',
            status: 'awaiting_approval',
          });
          pendingTasks.push(task.id);
        });
        store.setPendingApproval({
          text: reasonText || '该任务包含需要确认的动作，是否继续执行？',
          actions: normalized,
          taskIds: pendingTasks,
        });
        return;
      }
      executeActions(normalized, reasonText);
    }

    async function planFromMessage(content, options2 = {}) {
      plannerSuggestions.clear();
      store.setBusy(true);
      try {
        const attachmentContext = buildAttachmentContext(store.state.attachments);
        const payload = {
          messages: store.state.history.slice(),
          user_message: content,
          dashboard: getSnapshot(),
          attachments: store.state.attachments.map((item) => ({
            name: item.name,
            source: item.source,
            text: item.text,
          })),
          attachment_context: attachmentContext,
          autonomy: store.state.autonomy,
          forced_target: options2.forcedTarget || '',
          tools: store.state.toolRegistry,
        };
        const response = await tools.planAssist(payload);
        if (response.reply) {
          store.addMessage('assistant', response.reply, { includeInHistory: true });
        }
        (response.suggestions || []).forEach((item) => {
          plannerSuggestions.set(item.id || global.AssistantState.createId('suggestion'), item);
        });
        refreshSuggestions();
        const actions = Array.isArray(response.actions) ? response.actions : [];
        if (actions.length) {
          queueActions(actions, response.plan_summary || response.reply);
        }
      } catch (error) {
        store.addMessage('assistant', `规划失败：${error?.message || String(error)}`, { includeInHistory: false });
      } finally {
        if (!store.state.activeRun) {
          store.setBusy(false);
        }
      }
    }

    async function sendChatMessage(content) {
      store.setBusy(true);
      try {
        const dashboardSummary = tools.formatDashboardSummary(getSnapshot());
        const attachmentContext = buildAttachmentContext(store.state.attachments);
        const payloadMessages = store.state.history.slice();
        const lastMessage = payloadMessages[payloadMessages.length - 1];
        const pendingUser = lastMessage && lastMessage.role === 'user' ? payloadMessages.pop() : null;

        if (dashboardSummary) {
          payloadMessages.push({
            role: 'system',
            content: `以下是当前页面摘要，仅供回答时参考：\n${dashboardSummary}`,
          });
        }

        if (attachmentContext) {
          payloadMessages.push({
            role: 'system',
            content: `以下是用户上传或读取的文件内容，仅供回答时参考：\n${attachmentContext}`,
          });
        }

        if (pendingUser) {
          payloadMessages.push(pendingUser);
        } else if (content) {
          payloadMessages.push({ role: 'user', content });
        }

        const response = await tools.chat({
          messages: payloadMessages,
          temperature: 0.7,
          max_tokens: 4096,
        });
        store.addMessage('assistant', response.text || '(无返回)', { includeInHistory: true });
      } catch (error) {
        store.addMessage('assistant', `请求失败：${error?.message || String(error)}`, { includeInHistory: false });
      } finally {
        store.setBusy(false);
      }
    }

    async function handleSend() {
      const content = ui.getInputValue();
      if (!content) return;
      ui.clearInput();
      store.addMessage('user', content, { includeInHistory: true });
      if (store.state.mode === 'chat') {
        await sendChatMessage(content);
      } else {
        await planFromMessage(content);
      }
    }

    async function handleLoadPath() {
      const path = ui.getPathValue();
      if (!path) {
        ui.setFileHint('请输入文件名或相对路径。', true);
        return;
      }
      ui.setFileHint(`正在读取：${path}`);
      try {
        const result = await tools.executeTool('readDataFile', { path });
        store.addAttachment({
          id: global.AssistantState.createId('attachment'),
          name: result.name,
          source: result.path,
          size: result.size,
          sizeLabel: formatBytes(result.size),
          text: result.text,
          truncated: result.truncated,
        });
        ui.setFileHint(`已读取：${result.name}`);
      } catch (error) {
        ui.setFileHint(`读取失败：${error?.message || String(error)}`, true);
      }
    }

    async function handleUploadFiles(files) {
      if (!files.length) return;
      ui.setFileHint('正在载入参考文件...');
      for (const file of files) {
        try {
          const rawText = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result || ''));
            reader.onerror = () => reject(reader.error || new Error('读取文件失败'));
            reader.readAsText(file);
          });
          const truncated = tools.truncateText(rawText);
          store.addAttachment({
            id: global.AssistantState.createId('attachment'),
            name: file.name,
            source: '本地上传',
            size: file.size,
            sizeLabel: formatBytes(file.size),
            text: truncated.text,
            truncated: truncated.truncated,
          });
          ui.setFileHint(`已载入：${file.name}`);
        } catch (_error) {
          ui.setFileHint(`读取失败：${file.name}`, true);
        }
      }
      ui.clearFileInput();
    }

    async function handleWriteTarget() {
      const prompt = ui.getInputValue();
      const target = ui.getTargetValue();
      if (!prompt) {
        ui.setFileHint('请先输入要写入的内容说明。', true);
        return;
      }
      if (!target) {
        ui.setFileHint('请选择一个写入目标。', true);
        return;
      }
      ui.clearInput();
      store.addMessage('user', prompt, { includeInHistory: true });
      queueActions([{
        tool: 'writeAgentFile',
        title: '写入 Agent 文件',
        detail: '准备将生成内容写入选定补充文件。',
        args: { targetPath: target, prompt },
        requiresConfirmation: true,
      }], '助手准备将结果写入选定补充文件。根据当前自治边界，这一步需要确认。');
    }

    function handleQuickAction(kind) {
      ui.setPanelOpen(true);
      if (kind === 'summary') {
        queueActions([{
          tool: 'summarizeCurrentDashboard',
          title: '总结当前页面',
          detail: '根据当前页面状态生成结构化摘要。',
          args: {},
        }], '快速生成当前页面摘要。');
        return;
      }

      if (kind === 'forecast') {
        queueActions([{
          tool: 'runForecast',
          title: '运行 12h 预测',
          detail: '基于当前 33 节点系统聚合数据生成最新预测。',
          args: { retrain: true },
        }], '快速执行 12h 预测。');
        return;
      }

      if (kind === 'decision') {
        queueActions([{
          tool: 'runDecision',
          title: '生成 12h 决策',
          detail: `基于当前预测生成 ${bridge?.getDecisionObjectiveLabel?.() || '经济优先'} 调度方案。`,
          args: { capacity_kwh: 1600, p_max_kw: 400 },
        }], '快速生成 12h 决策。');
      }
    }

    function handleClear() {
      store.resetConversation();
      ui.setFileHint('已清空对话、建议、任务和附件。');
      addGreeting();
      buildObserverSuggestions();
    }

    function handleApprove() {
      const pending = store.state.pendingApproval;
      if (!pending) return;
      store.setPendingApproval(null);
      executeActions(pending.actions || [], pending.text, pending.taskIds || []);
    }

    function handleReject() {
      const pending = store.state.pendingApproval;
      if (!pending) return;
      (pending.actions || []).forEach((action, index) => {
        const taskId = (pending.taskIds || [])[index];
        if (taskId) {
          store.updateTask(taskId, {
            title: action.title || action.tool,
            detail: '用户拒绝执行该动作。',
            status: 'cancelled',
          });
        }
      });
      store.setPendingApproval(null);
      store.addMessage('assistant', '已取消待确认动作。', { includeInHistory: false });
    }

    function handleCancelRun() {
      const activeRun = store.state.activeRun;
      if (!activeRun?.controller) return;
      activeRun.controller.abort();
      store.addMessage('assistant', '已请求中断当前自动执行。', { includeInHistory: false });
      clearActiveRun();
    }

    function handleSuggestionAction(suggestionId) {
      const suggestion = store.state.suggestions.find((item) => item.id === suggestionId);
      if (!suggestion?.action) return;
      queueActions([{
        tool: suggestion.action.tool,
        args: suggestion.action.args || {},
        title: suggestion.title,
        detail: suggestion.body,
      }], suggestion.body);
    }

    ui.setTargetOptions(TARGETS);
    ui.bind({
      onApprove: handleApprove,
      onAutonomyChange: (value) => store.setAutonomy(value),
      onCancelRun: handleCancelRun,
      onClear: handleClear,
      onLoadPath: handleLoadPath,
      onModeChange: (value) => store.setMode(value),
      onQuickAction: handleQuickAction,
      onReject: handleReject,
      onRemoveAttachment: (id) => {
        store.removeAttachment(id);
        ui.setFileHint('已更新参考文件列表。');
      },
      onSend: handleSend,
      onSuggestionAction: handleSuggestionAction,
      onToggleOpen: () => {},
      onUploadFiles: handleUploadFiles,
      onWriteTarget: handleWriteTarget,
    });

    addGreeting();
    store.setMode(ui.getMode());
    store.setAutonomy(ui.getAutonomy());
    loadToolManifest();
    syncDashboardState(getSnapshot());
    refreshHealth();
    global.addEventListener('dashboard:state', (event) => syncDashboardState(event.detail || null));
    global.setInterval(refreshHealth, 15000);

    return { store, tools };
  }

  global.AssistantRuntime = {
    createRuntime,
  };
})(window);
