(function initAssistantUI(global) {
  const STATUS_LABELS = {
    planned: '待执行',
    awaiting_approval: '待确认',
    running: '执行中',
    success: '已完成',
    error: '失败',
    cancelled: '已中断',
  };

  function createAssistantUI() {
    const refs = {
      ambientEl: document.getElementById('assistant-ambient'),
      approvalEl: document.getElementById('assistant-approval'),
      approvalTextEl: document.getElementById('assistant-approval-text'),
      approveEl: document.getElementById('assistant-approve'),
      assistantShellEl: document.getElementById('assistant-shell'),
      backdropEl: document.getElementById('assistant-backdrop'),
      autonomyEl: document.getElementById('assistant-autonomy'),
      cancelTaskEl: document.getElementById('assistant-cancel-task'),
      clearEl: document.getElementById('assistant-clear'),
      closeEl: document.getElementById('assistant-close'),
      fileEl: document.getElementById('assistant-file'),
      fileHintEl: document.getElementById('assistant-file-hint'),
      filesEl: document.getElementById('assistant-files'),
      inputEl: document.getElementById('assistant-input'),
      loadEl: document.getElementById('assistant-load'),
      messagesEl: document.getElementById('assistant-messages'),
      modeEl: document.getElementById('assistant-mode'),
      pathEl: document.getElementById('assistant-path'),
      quickActionEls: Array.from(document.querySelectorAll('[data-assistant-quick]')),
      rejectEl: document.getElementById('assistant-reject'),
      sendEl: document.getElementById('assistant-send'),
      statusEl: document.getElementById('assistant-status'),
      suggestionsEl: document.getElementById('assistant-suggestions'),
      targetEl: document.getElementById('assistant-target'),
      tasksEl: document.getElementById('assistant-tasks'),
      toggleEl: document.getElementById('assistant-toggle'),
      writeTargetEl: document.getElementById('assistant-write-target'),
    };

    let isOpen = false;

    function setPanelOpen(nextOpen) {
      isOpen = Boolean(nextOpen);
      if (refs.assistantShellEl) {
        refs.assistantShellEl.hidden = !isOpen;
        refs.assistantShellEl.classList.toggle('is-open', isOpen);
      }
      if (refs.toggleEl) {
        refs.toggleEl.classList.toggle('is-active', isOpen);
      }
      if (refs.ambientEl) {
        refs.ambientEl.classList.toggle('is-muted', isOpen);
      }
    }

    function setStatus(text) {
      if (refs.statusEl) refs.statusEl.textContent = text;
    }

    function setBusy(busy) {
      if (refs.sendEl) refs.sendEl.disabled = busy;
      if (refs.cancelTaskEl) refs.cancelTaskEl.disabled = !busy;
    }

    function setFileHint(text, isError = false) {
      if (!refs.fileHintEl) return;
      refs.fileHintEl.textContent = text;
      refs.fileHintEl.style.color = isError ? 'var(--bad)' : 'var(--muted)';
    }

    function setTargetOptions(targets) {
      if (!refs.targetEl) return;
      refs.targetEl.innerHTML = targets.map((item) => `<option value="${item.value}">${item.label}</option>`).join('');
    }

    function renderMessages(messages) {
      if (!refs.messagesEl) return;
      refs.messagesEl.innerHTML = '';
      messages.forEach((message) => {
        const item = document.createElement('div');
        item.className = `assistant__bubble assistant__bubble--${message.role}`;
        item.textContent = message.content;
        refs.messagesEl.appendChild(item);
      });
      refs.messagesEl.scrollTop = refs.messagesEl.scrollHeight;
    }

    function renderFiles(attachments) {
      if (!refs.filesEl) return;
      if (!attachments.length) {
        refs.filesEl.innerHTML = '<div class="assistant__file-sub">暂未载入参考文件。</div>';
        return;
      }
      refs.filesEl.innerHTML = attachments.map((item) => `
        <div class="assistant__file-item">
          <div class="assistant__file-meta">
            <div class="assistant__file-name">${item.name}</div>
            <div class="assistant__file-sub">${item.source} | ${item.sizeLabel}${item.truncated ? ' | 已截断' : ''}</div>
          </div>
          <button class="btn" data-remove-attachment="${item.id}">移除</button>
        </div>
      `).join('');
    }

    function renderSuggestions(suggestions) {
      if (!refs.suggestionsEl) return;
      if (!suggestions.length) {
        refs.suggestionsEl.innerHTML = '<div class="assistant__empty">当前没有新的建议，E-Agent 会持续盯着风险与机会。</div>';
        return;
      }
      refs.suggestionsEl.innerHTML = suggestions.map((item) => `
        <div class="assistant__suggestion assistant__suggestion--${item.severity || 'info'}">
          <div class="assistant__suggestion-title">${item.title}</div>
          <div class="assistant__suggestion-body">${item.body}</div>
          ${item.action ? `<button class="btn btn--primary" data-suggestion-id="${item.id}">${item.actionLabel || '执行'}</button>` : ''}
        </div>
      `).join('');
    }

    function renderTasks(tasks) {
      if (!refs.tasksEl) return;
      if (!tasks.length) {
        refs.tasksEl.innerHTML = '<div class="assistant__empty">还没有任务记录。</div>';
        return;
      }
      refs.tasksEl.innerHTML = tasks.slice().reverse().map((task) => `
        <div class="assistant__task assistant__task--${task.status}">
          <div class="assistant__task-head">
            <div class="assistant__task-title">${task.title}</div>
            <div class="assistant__task-badge">${STATUS_LABELS[task.status] || task.status}</div>
          </div>
          <div class="assistant__task-body">${task.detail || '等待执行。'}</div>
          ${task.status === 'running' ? '<button class="btn" data-task-action="cancel">中断当前执行</button>' : ''}
        </div>
      `).join('');
    }

    function renderApproval(pendingApproval) {
      if (!refs.approvalEl || !refs.approvalTextEl) return;
      if (!pendingApproval) {
        refs.approvalEl.hidden = true;
        refs.approvalTextEl.textContent = '';
        return;
      }
      refs.approvalEl.hidden = false;
      refs.approvalTextEl.textContent = pendingApproval.text;
      setPanelOpen(true);
    }

    function renderAmbient(suggestions = [], statusText = '', tasks = []) {
      if (!refs.ambientEl) return;
      const runningTask = tasks.slice().reverse().find((task) => task.status === 'running');
      const topSuggestions = suggestions.slice(0, 2);

      if (runningTask) {
        refs.ambientEl.innerHTML = `
          <div class="assistant-ambient__card assistant-ambient__card--status" data-ambient-open="panel">
            <div class="assistant-ambient__tag">E-Agent 正在处理</div>
            <div class="assistant-ambient__title">${runningTask.title}</div>
            <div class="assistant-ambient__body">${runningTask.detail || '正在执行自动动作。'}</div>
          </div>
        `;
        return;
      }

      if (!topSuggestions.length) {
        refs.ambientEl.innerHTML = `
          <div class="assistant-ambient__card assistant-ambient__card--soft" data-ambient-open="panel">
            <div class="assistant-ambient__tag">E-Agent</div>
            <div class="assistant-ambient__title">${statusText || '在线'}</div>
            <div class="assistant-ambient__body">我会持续观察预测、调度与节点风险，点击即可对话。</div>
          </div>
        `;
        return;
      }

      refs.ambientEl.innerHTML = topSuggestions.map((item) => `
        <div class="assistant-ambient__card assistant-ambient__card--${item.severity || 'info'}" data-ambient-open="panel">
          <div class="assistant-ambient__tag">${item.severity === 'warn' ? '风险提醒' : '自动建议'}</div>
          <div class="assistant-ambient__title">${item.title}</div>
          <div class="assistant-ambient__body">${item.body}</div>
          ${item.action ? `<button class="btn btn--primary" data-ambient-action="${item.id}">${item.actionLabel || '处理'}</button>` : ''}
        </div>
      `).join('');
    }

    function bind(handlers) {
      if (refs.toggleEl) {
        refs.toggleEl.addEventListener('click', () => {
          setPanelOpen(!isOpen);
          handlers.onToggleOpen?.(isOpen);
        });
      }
      if (refs.closeEl) {
        refs.closeEl.addEventListener('click', () => {
          setPanelOpen(false);
          handlers.onToggleOpen?.(false);
        });
      }
      if (refs.backdropEl) {
        refs.backdropEl.addEventListener('click', () => {
          setPanelOpen(false);
          handlers.onToggleOpen?.(false);
        });
      }
      if (refs.ambientEl) {
        refs.ambientEl.addEventListener('click', (event) => {
          const actionButton = event.target.closest('[data-ambient-action]');
          if (actionButton) {
            event.stopPropagation();
            handlers.onSuggestionAction?.(actionButton.getAttribute('data-ambient-action'));
            setPanelOpen(true);
            return;
          }
          const openTarget = event.target.closest('[data-ambient-open]');
          if (openTarget) {
            setPanelOpen(true);
            handlers.onToggleOpen?.(true);
          }
        });
      }
      global.addEventListener('assistant:open', () => {
        setPanelOpen(true);
        handlers.onToggleOpen?.(true);
      });
      if (refs.sendEl) refs.sendEl.addEventListener('click', () => handlers.onSend?.());
      if (refs.clearEl) refs.clearEl.addEventListener('click', () => handlers.onClear?.());
      if (refs.modeEl) refs.modeEl.addEventListener('change', () => handlers.onModeChange?.(refs.modeEl.value));
      if (refs.autonomyEl) refs.autonomyEl.addEventListener('change', () => handlers.onAutonomyChange?.(refs.autonomyEl.value));
      if (refs.inputEl) {
        refs.inputEl.addEventListener('keydown', (event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            handlers.onSend?.();
          }
        });
      }
      if (refs.fileEl) {
        refs.fileEl.addEventListener('change', () => handlers.onUploadFiles?.(Array.from(refs.fileEl.files || [])));
      }
      if (refs.loadEl) refs.loadEl.addEventListener('click', () => handlers.onLoadPath?.());
      if (refs.writeTargetEl) refs.writeTargetEl.addEventListener('click', () => handlers.onWriteTarget?.());
      if (refs.approveEl) refs.approveEl.addEventListener('click', () => handlers.onApprove?.());
      if (refs.rejectEl) refs.rejectEl.addEventListener('click', () => handlers.onReject?.());
      if (refs.cancelTaskEl) refs.cancelTaskEl.addEventListener('click', () => handlers.onCancelRun?.());
      if (refs.filesEl) {
        refs.filesEl.addEventListener('click', (event) => {
          const button = event.target.closest('[data-remove-attachment]');
          if (!button) return;
          handlers.onRemoveAttachment?.(button.getAttribute('data-remove-attachment'));
        });
      }
      if (refs.suggestionsEl) {
        refs.suggestionsEl.addEventListener('click', (event) => {
          const button = event.target.closest('[data-suggestion-id]');
          if (!button) return;
          handlers.onSuggestionAction?.(button.getAttribute('data-suggestion-id'));
        });
      }
      if (refs.tasksEl) {
        refs.tasksEl.addEventListener('click', (event) => {
          const button = event.target.closest('[data-task-action="cancel"]');
          if (!button) return;
          handlers.onCancelRun?.();
        });
      }
      refs.quickActionEls.forEach((button) => {
        button.addEventListener('click', () => {
          handlers.onQuickAction?.(button.getAttribute('data-assistant-quick'));
          setPanelOpen(true);
        });
      });
    }

    function getInputValue() {
      return refs.inputEl ? refs.inputEl.value.trim() : '';
    }

    function clearInput() {
      if (refs.inputEl) refs.inputEl.value = '';
    }

    function clearFileInput() {
      if (refs.fileEl) refs.fileEl.value = '';
    }

    function getMode() {
      return refs.modeEl ? refs.modeEl.value : 'agent';
    }

    function getAutonomy() {
      return refs.autonomyEl ? refs.autonomyEl.value : 'auto_safe';
    }

    function getPathValue() {
      return refs.pathEl ? refs.pathEl.value.trim() : '';
    }

    function getTargetValue() {
      return refs.targetEl ? refs.targetEl.value.trim() : '';
    }

    return {
      bind,
      clearFileInput,
      clearInput,
      getAutonomy,
      getInputValue,
      getMode,
      getPathValue,
      getTargetValue,
      renderAmbient,
      renderApproval,
      renderFiles,
      renderMessages,
      renderSuggestions,
      renderTasks,
      setBusy,
      setFileHint,
      setPanelOpen,
      setStatus,
      setTargetOptions,
    };
  }

  global.AssistantUI = {
    createAssistantUI,
  };
})(window);
