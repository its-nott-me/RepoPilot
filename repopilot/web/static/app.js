/**
 * RepoPilot Web Dashboard — Client-Side Application
 * SSE streaming, multi-turn chat, evidence inspector, git diff viewer,
 * test viewer, slash commands, and state management.
 */
(() => {
    "use strict";

    // ─────────────── DOM References ───────────────
    const chatMessages = document.getElementById("chat-messages");
    const chatInput = document.getElementById("chat-input");
    const btnSend = document.getElementById("btn-send");
    const fileTree = document.getElementById("file-tree");
    const treeSearch = document.getElementById("tree-search");
    const btnRefreshTree = document.getElementById("btn-refresh-tree");
    const hypothesesList = document.getElementById("hypotheses-list");
    const evidenceList = document.getElementById("evidence-list");
    const inspectorContent = document.getElementById("inspector-content");
    const btnCloseInspector = document.getElementById("btn-close-inspector");
    const btnCopyInspector = document.getElementById("btn-copy-inspector");
    const inspectorBadge = document.getElementById("inspector-badge");
    const iterationBadge = document.getElementById("iteration-badge");
    const iterationText = document.getElementById("iteration-text");
    const btnStopChat = document.getElementById("btn-stop-chat");
    const btnNewChat = document.getElementById("btn-new-chat");
    const btnExportReport = document.getElementById("btn-export-report");
    const followupContainer = document.getElementById("followup-container");
    const repoNameEl = document.getElementById("repo-name");
    const providerNameEl = document.getElementById("provider-name");
    const hypoCount = document.getElementById("hypo-count");
    const evidenceCount = document.getElementById("evidence-count");

    // ─────────────── Application State ───────────────
    let isInvestigating = false;
    let sessionId = localStorage.getItem("repopilot_session_id") || generateSessionId();
    let lastResult = null;
    let currentRawInspectorText = "";
    let rawTreeEntries = [];
    let currentAbortController = null;

    function generateSessionId() {
        const id = "sess_" + Math.random().toString(36).substring(2, 9);
        localStorage.setItem("repopilot_session_id", id);
        return id;
    }

    // ─────────────── Initialize ───────────────
    async function init() {
        await loadRepoInfo();
        await loadFileTree();
        await restoreSessionHistory();
        setupEventListeners();
    }

    // ─────────────── Event Listeners ───────────────
    function setupEventListeners() {
        btnSend.addEventListener("click", handleSend);

        chatInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
            }
        });

        // Auto-resize textarea
        chatInput.addEventListener("input", () => {
            chatInput.style.height = "auto";
            chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
        });

        // Demo prompt buttons
        document.addEventListener("click", (e) => {
            const demoBtn = e.target.closest(".demo-prompt-btn");
            if (demoBtn) {
                const question = demoBtn.dataset.question;
                if (question) {
                    chatInput.value = question;
                    handleSend();
                }
            }
        });

        // Step card expand/collapse
        document.addEventListener("click", (e) => {
            const header = e.target.closest(".step-header");
            if (header) {
                const card = header.closest(".step-card");
                card.classList.toggle("expanded");
            }
        });

        // File tree refresh
        if (btnRefreshTree) {
            btnRefreshTree.addEventListener("click", loadFileTree);
        }

        // File tree filter
        if (treeSearch) {
            treeSearch.addEventListener("input", (e) => {
                const query = e.target.value.toLowerCase().trim();
                filterFileTree(query);
            });
        }

        // Inspector close & copy buttons
        if (btnCloseInspector) {
            btnCloseInspector.addEventListener("click", showInspectorPlaceholder);
        }

        if (btnCopyInspector) {
            btnCopyInspector.addEventListener("click", () => {
                if (currentRawInspectorText) {
                    navigator.clipboard.writeText(currentRawInspectorText);
                    const originalText = btnCopyInspector.textContent;
                    btnCopyInspector.textContent = "✓";
                    setTimeout(() => { btnCopyInspector.textContent = originalText; }, 1500);
                }
            });
        }

        // Stop button
        if (btnStopChat) {
            btnStopChat.addEventListener("click", handleStopInvestigation);
        }

        // New Session button
        if (btnNewChat) {
            btnNewChat.addEventListener("click", handleClearSession);
        }

        // Export Report button
        if (btnExportReport) {
            btnExportReport.addEventListener("click", handleExportReport);
        }

        // Evidence item clicks
        document.addEventListener("click", (e) => {
            const evidenceItem = e.target.closest(".evidence-item");
            if (evidenceItem) {
                const type = evidenceItem.dataset.type;
                const path = evidenceItem.dataset.path;
                const commit = evidenceItem.dataset.commit;
                const testId = evidenceItem.dataset.testId;
                const startLine = evidenceItem.dataset.startLine;
                const endLine = evidenceItem.dataset.endLine;
                const snippet = evidenceItem.dataset.snippet;

                if (type === "GIT" || commit) {
                    loadGitDiffInInspector(commit);
                } else if (type === "TEST" || testId) {
                    loadTestInInspector(testId, snippet);
                } else if (path) {
                    loadFileInInspector(path, startLine, endLine);
                }
            }
        });

        // Hypotheses clicks
        document.addEventListener("click", (e) => {
            const hypoItem = e.target.closest(".hypothesis-item");
            if (hypoItem) {
                const hId = hypoItem.dataset.id;
                if (lastResult && lastResult.state && lastResult.state.hypotheses) {
                    const h = lastResult.state.hypotheses.find(item => item.id === hId);
                    if (h) {
                        loadHypothesisInInspector(h);
                    }
                }
            }
        });

        // Evidence tag clicks (inside hypothesis viewer)
        document.addEventListener("click", (e) => {
            const tag = e.target.closest(".evidence-tag");
            if (tag) {
                const eid = tag.dataset.eid;
                if (lastResult && lastResult.state && lastResult.state.evidence) {
                    const ev = lastResult.state.evidence.find(item => item.id === eid);
                    if (ev) {
                        if (ev.type === "GIT" || ev.commit) {
                            loadGitDiffInInspector(ev.commit);
                        } else if (ev.type === "TEST" || ev.test_identifier) {
                            loadTestInInspector(ev.test_identifier, ev.content_snippet);
                        } else if (ev.path) {
                            loadFileInInspector(ev.path, ev.start_line, ev.end_line);
                        }
                    }
                }
            }
        });

        // File tree item clicks
        document.addEventListener("click", (e) => {
            const treeItem = e.target.closest(".tree-item");
            if (treeItem) {
                if (treeItem.classList.contains("directory")) {
                    // Toggle directory collapse
                    const sublist = treeItem.nextElementSibling;
                    if (sublist && sublist.classList.contains("tree-subtree")) {
                        const isHidden = sublist.style.display === "none";
                        sublist.style.display = isHidden ? "block" : "none";
                        const icon = treeItem.querySelector(".tree-folder-icon");
                        if (icon) icon.textContent = isHidden ? "📂" : "📁";
                    }
                } else {
                    const path = treeItem.dataset.path;
                    if (path) {
                        loadFileInInspector(path);
                    }
                }
            }
        });

        // Clickable file citation links in chat
        document.addEventListener("click", (e) => {
            const link = e.target.closest(".citation-link");
            if (link) {
                e.preventDefault();
                const path = link.dataset.path;
                const startLine = link.dataset.startLine;
                const endLine = link.dataset.endLine;
                if (path) {
                    loadFileInInspector(path, startLine, endLine);
                }
            }
        });

        // Code block copy buttons
        document.addEventListener("click", (e) => {
            const btn = e.target.closest(".btn-copy-code");
            if (btn) {
                const block = btn.closest(".markdown-code-block");
                const code = block.querySelector("code");
                if (code) {
                    navigator.clipboard.writeText(code.textContent);
                    const orig = btn.textContent;
                    btn.textContent = "Copied!";
                    setTimeout(() => { btn.textContent = orig; }, 1500);
                }
            }
        });

        // Follow-up suggestion chip clicks
        document.addEventListener("click", (e) => {
            const chip = e.target.closest(".followup-chip");
            if (chip) {
                const question = chip.dataset.query;
                if (question) {
                    chatInput.value = question;
                    handleSend();
                }
            }
        });
    }

    // ─────────────── Load Repo Info ───────────────
    async function loadRepoInfo() {
        try {
            const resp = await fetch("/api/info");
            const data = await resp.json();
            repoNameEl.textContent = data.repo_name || "Unknown";
            providerNameEl.textContent = data.llm_provider || "—";
        } catch (e) {
            repoNameEl.textContent = "Error";
        }
    }

    // ─────────────── Session History Restore ───────────────
    async function restoreSessionHistory() {
        try {
            const resp = await fetch(`/api/session/history?session_id=${encodeURIComponent(sessionId)}`);
            const data = await resp.json();
            if (data && data.turns && data.turns.length > 0) {
                for (const turn of data.turns) {
                    addUserMessage(turn.question);
                    if (turn.result) {
                        addFinalAnswer(turn.result);
                    }
                }
                if (data.last_state) {
                    lastResult = { state: data.last_state };
                    updateSidebarState({ state: data.last_state });
                }
            }
        } catch (e) {
            console.warn("Could not restore session history:", e);
        }
    }

    // ─────────────── Load File Tree ───────────────
    async function loadFileTree() {
        fileTree.innerHTML = '<div class="tree-loading">Loading tree...</div>';
        try {
            const resp = await fetch("/api/tree");
            const data = await resp.json();
            rawTreeEntries = data.entries || data.tree || [];
            renderFileTree(rawTreeEntries);
        } catch (e) {
            fileTree.innerHTML = '<div class="tree-loading">Failed to load tree</div>';
        }
    }

    function renderFileTree(entries) {
        if (!entries || !entries.length) {
            fileTree.innerHTML = '<div class="tree-loading">Empty repository</div>';
            return;
        }
        fileTree.innerHTML = "";
        for (const entry of entries) {
            fileTree.appendChild(createTreeElement(entry, 0));
        }
    }

    function createTreeElement(entry, depth) {
        const container = document.createDocumentFragment();
        const item = document.createElement("div");
        item.className = "tree-item" + (entry.is_dir ? " directory" : "");
        item.dataset.path = entry.path || entry.name || "";

        let indent = "";
        for (let i = 0; i < depth; i++) indent += '<span class="tree-indent"></span>';

        const icon = entry.is_dir ? '<span class="tree-folder-icon">📂</span>' : getFileIcon(entry.path || entry.name || "");
        const name = (entry.path || entry.name || "").split("/").pop();

        item.innerHTML = `${indent}<span class="tree-icon">${icon}</span> ${escapeHtml(name)}`;
        container.appendChild(item);

        if (entry.children && entry.children.length) {
            const subtree = document.createElement("div");
            subtree.className = "tree-subtree";
            for (const child of entry.children) {
                subtree.appendChild(createTreeElement(child, depth + 1));
            }
            container.appendChild(subtree);
        }

        return container;
    }

    function filterFileTree(query) {
        if (!query) {
            renderFileTree(rawTreeEntries);
            return;
        }
        function matchEntry(entry) {
            const path = (entry.path || entry.name || "").toLowerCase();
            const selfMatch = path.includes(query);
            let matchedChildren = [];
            if (entry.children) {
                matchedChildren = entry.children.map(matchEntry).filter(Boolean);
            }
            if (selfMatch || matchedChildren.length > 0) {
                return { ...entry, children: matchedChildren };
            }
            return null;
        }
        const filtered = rawTreeEntries.map(matchEntry).filter(Boolean);
        renderFileTree(filtered);
    }

    function getFileIcon(name) {
        if (name.endsWith(".py")) return "🐍";
        if (name.endsWith(".js") || name.endsWith(".jsx")) return "📜";
        if (name.endsWith(".ts") || name.endsWith(".tsx")) return "📘";
        if (name.endsWith(".java")) return "☕";
        if (name.endsWith(".cpp") || name.endsWith(".c") || name.endsWith(".h")) return "⚙️";
        if (name.endsWith(".md")) return "📝";
        if (name.endsWith(".json")) return "📋";
        if (name.endsWith(".yml") || name.endsWith(".yaml")) return "📄";
        if (name.endsWith(".toml")) return "🔧";
        return "📄";
    }

    // ─────────────── Slash Command Dispatcher ───────────────
    async function handleCommand(cmdText) {
        const parts = cmdText.trim().split(/\s+/);
        const cmd = parts[0].toLowerCase();
        const arg = parts.slice(1).join(" ");

        addUserMessage(cmdText);

        if (cmd === "/help") {
            addSystemMessage(`
                <div class="command-state-card">
                    <div class="card-title">RepoPilot Investigation Commands</div>
                    <p style="margin-bottom: 8px;">You can use the following slash shortcuts at any time:</p>
                    <ul style="padding-left: 18px; line-height: 1.8; font-size: 12px; color: var(--text-secondary);">
                        <li><code>/help</code> — Show this help message</li>
                        <li><code>/evidence</code> — Inspect collected evidence ledger</li>
                        <li><code>/hypo</code> — Review active & verified hypotheses</li>
                        <li><code>/state</code> — Display full investigation state diagnostics</li>
                        <li><code>/export [file]</code> — Export investigation session to Markdown</li>
                        <li><code>/clear</code> — Start a fresh investigation session</li>
                    </ul>
                </div>
            `);
        } else if (cmd === "/clear") {
            handleClearSession();
        } else if (cmd === "/evidence") {
            if (!lastResult || !lastResult.state || !lastResult.state.evidence || !lastResult.state.evidence.length) {
                addSystemMessage("<p>No evidence has been collected yet. Ask a question first.</p>");
            } else {
                const evList = lastResult.state.evidence;
                let rows = evList.map(e => `
                    <tr>
                        <td style="padding: 4px 8px; font-weight: 700; color: var(--accent-cyan); font-family: var(--font-mono);">${escapeHtml(e.id || "")}</td>
                        <td style="padding: 4px 8px;"><span class="evidence-type ${e.type || ""}">${escapeHtml(e.type || "")}</span></td>
                        <td style="padding: 4px 8px; font-family: var(--font-mono); font-size: 11px;">${escapeHtml(e.path || e.commit || e.test_identifier || "—")}</td>
                        <td style="padding: 4px 8px; color: ${e.verified ? 'var(--accent-green)' : 'var(--text-dim)'}; font-weight: 700;">${e.verified ? "VERIFIED" : "CANDIDATE"}</td>
                    </tr>
                `).join("");
                addSystemMessage(`
                    <div class="command-state-card">
                        <div class="card-title">Evidence Ledger (${evList.length} items)</div>
                        <table style="width: 100%; border-collapse: collapse; font-size: 12px; text-align: left;">
                            <thead>
                                <tr style="border-bottom: 1px solid var(--border-default); color: var(--text-muted); font-size: 11px;">
                                    <th style="padding: 4px 8px;">ID</th>
                                    <th style="padding: 4px 8px;">Type</th>
                                    <th style="padding: 4px 8px;">Location / Target</th>
                                    <th style="padding: 4px 8px;">Status</th>
                                </tr>
                            </thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                `);
            }
        } else if (cmd === "/hypo" || cmd === "/hypotheses") {
            if (!lastResult || !lastResult.state || !lastResult.state.hypotheses || !lastResult.state.hypotheses.length) {
                addSystemMessage("<p>No hypotheses have been formulated yet. Ask a question first.</p>");
            } else {
                const hypos = lastResult.state.hypotheses;
                let cards = hypos.map(h => `
                    <div style="padding: 8px 12px; margin-bottom: 6px; background: var(--bg-deepest); border-radius: 4px; border-left: 3px solid ${h.status === 'supported' ? 'var(--accent-green)' : h.status === 'rejected' ? 'var(--accent-rose)' : 'var(--accent-amber)'};">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                            <span style="font-weight: 700; color: var(--accent-cyan); font-family: var(--font-mono);">${escapeHtml(h.id || "")}</span>
                            <span class="hypothesis-status ${h.status || 'open'}">${(h.status || 'open').toUpperCase()}</span>
                        </div>
                        <div style="font-size: 12px; color: var(--text-primary); margin-bottom: 4px;">${escapeHtml(h.description || "")}</div>
                        <div style="font-size: 11px; color: var(--text-muted);">
                            Supporting: <b>${(h.supporting_evidence || []).join(", ") || "None"}</b> |
                            Contradicting: <b>${(h.contradicting_evidence || []).join(", ") || "None"}</b>
                        </div>
                    </div>
                `).join("");
                addSystemMessage(`
                    <div class="command-state-card">
                        <div class="card-title">Investigation Hypotheses (${hypos.length})</div>
                        ${cards}
                    </div>
                `);
            }
        } else if (cmd === "/state") {
            if (!lastResult || !lastResult.state) {
                addSystemMessage("<p>No active investigation state. Ask a question first.</p>");
            } else {
                const st = lastResult.state;
                addSystemMessage(`
                    <div class="command-state-card">
                        <div class="card-title">Investigation State Diagnostics</div>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12px; line-height: 1.7;">
                            <div><b style="color: var(--text-muted);">Goal:</b> ${escapeHtml(st.goal || "—")}</div>
                            <div><b style="color: var(--text-muted);">Status:</b> <span style="color: var(--accent-green); font-weight: 700;">${escapeHtml(st.status || "—")}</span></div>
                            <div><b style="color: var(--text-muted);">Iterations:</b> ${st.iteration_count || 0}/20</div>
                            <div><b style="color: var(--text-muted);">Execution Time:</b> ${Number(st.total_execution_time_sec || 0).toFixed(2)}s</div>
                            <div><b style="color: var(--text-muted);">Files Examined:</b> ${(st.files_examined || []).length}</div>
                            <div><b style="color: var(--text-muted);">Tests Executed:</b> ${(st.tests_run || []).length}</div>
                            <div><b style="color: var(--text-muted);">Verified Evidence:</b> ${(st.evidence || []).filter(e => e.verified).length}</div>
                            <div><b style="color: var(--text-muted);">Findings:</b> ${(st.findings || []).length}</div>
                        </div>
                    </div>
                `);
            }
        } else if (cmd === "/export") {
            handleExportReport();
        } else {
            addSystemMessage(`<p>Unknown command <code>${escapeHtml(cmd)}</code>. Type <code>/help</code> for available commands.</p>`);
        }
    }

    // ─────────────── Send Message ───────────────
    function handleSend() {
        const text = chatInput.value.trim();
        if (!text || isInvestigating) return;

        chatInput.value = "";
        chatInput.style.height = "auto";

        // Check if user entered a slash command
        if (text.startsWith("/")) {
            handleCommand(text);
            return;
        }

        // Add user message
        addUserMessage(text);

        // Hide followup chips
        if (followupContainer) followupContainer.style.display = "none";

        // Start investigation
        startInvestigation(text);
    }

    // ─────────────── Clear Session ───────────────
    async function handleClearSession() {
        try {
            await fetch("/api/session/clear", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ session_id: sessionId }),
            });
        } catch (e) {}

        sessionId = generateSessionId();
        lastResult = null;
        chatMessages.innerHTML = `
            <div class="message system-message">
                <div class="message-avatar">◆</div>
                <div class="message-content">
                    <div class="message-header">
                        <span class="message-sender">RepoPilot</span>
                    </div>
                    <p>New session started! Ask any question to begin an investigation. Multi-turn follow-ups are supported.</p>
                </div>
            </div>
        `;
        if (followupContainer) followupContainer.style.display = "none";
        hypoCount.textContent = "0";
        hypothesesList.innerHTML = '<div class="empty-state">No hypotheses yet</div>';
        evidenceCount.textContent = "0";
        evidenceList.innerHTML = '<div class="empty-state">No evidence collected</div>';
        showInspectorPlaceholder();
    }

    // ─────────────── Stop Investigation ───────────────
    async function handleStopInvestigation() {
        if (!isInvestigating) return;
        try {
            await fetch("/api/chat/stop", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ session_id: sessionId }),
            });
        } catch (e) {}

        if (currentAbortController) {
            currentAbortController.abort();
        }

        isInvestigating = false;
        btnSend.disabled = false;
        iterationBadge.style.display = "none";
        addSystemMessage("<p style='color: var(--accent-rose); font-weight: 600;'>Investigation stopped by user.</p>");
    }

    // ─────────────── Export Report ───────────────
    async function handleExportReport() {
        try {
            const resp = await fetch(`/api/session/export?session_id=${encodeURIComponent(sessionId)}`);
            const data = await resp.json();
            if (data && data.markdown) {
                // Download file
                const blob = new Blob([data.markdown], { type: "text/markdown;charset=utf-8" });
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = data.filename || "repopilot_investigation_report.md";
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);

                addSystemMessage(`<p style="color: var(--accent-green);">Investigation report downloaded as <b>${escapeHtml(data.filename)}</b>.</p>`);
            }
        } catch (e) {
            addSystemMessage(`<p style="color: var(--accent-rose);">Failed to export report: ${escapeHtml(e.message)}</p>`);
        }
    }

    // ─────────────── Chat Message Rendering ───────────────
    function addUserMessage(text) {
        const msg = document.createElement("div");
        msg.className = "message user-message";
        msg.innerHTML = `
            <div class="message-avatar">👤</div>
            <div class="message-content">
                <div class="message-header">
                    <span class="message-sender">You</span>
                </div>
                <p>${escapeHtml(text)}</p>
            </div>
        `;
        chatMessages.appendChild(msg);
        scrollToBottom();
    }

    function addSystemMessage(htmlContent) {
        const msg = document.createElement("div");
        msg.className = "message system-message";
        msg.innerHTML = `
            <div class="message-avatar">◆</div>
            <div class="message-content">
                <div class="message-header">
                    <span class="message-sender">RepoPilot</span>
                </div>
                ${htmlContent}
            </div>
        `;
        chatMessages.appendChild(msg);
        scrollToBottom();
    }

    function addAgentStepCard(step) {
        const card = document.createElement("div");
        card.className = "step-card";

        const toolDisplay = step.tool || "Internal Reasoning";
        const argsStr = step.arguments ? JSON.stringify(step.arguments, null, 2) : "—";

        card.innerHTML = `
            <div class="step-header">
                <span class="step-iteration">Iter ${step.iteration || 0}</span>
                <span class="step-action">${escapeHtml(step.action || "")}</span>
                <span class="step-tool">${escapeHtml(toolDisplay)}</span>
                <span class="step-chevron">▶</span>
            </div>
            <div class="step-body">
                ${step.thought ? `<div class="step-thought">"${escapeHtml(step.thought)}"</div>` : ""}
                <div class="step-arguments">${escapeHtml(argsStr)}</div>
            </div>
        `;

        chatMessages.appendChild(card);
        scrollToBottom();
    }

    function addFinalAnswer(result) {
        const ans = result.final_answer || {};
        const conclusion = ans.conclusion || "Investigation complete.";
        const investigation = ans.investigation || "";
        const evidence = ans.evidence || "";
        const uncertainty = ans.uncertainty || "None.";

        const el = document.createElement("div");
        el.className = "message system-message";
        el.innerHTML = `
            <div class="message-avatar">◆</div>
            <div class="message-content">
                <div class="final-answer">
                    <div class="answer-label">✅ Investigation Conclusion</div>
                    <div class="answer-conclusion">${formatMarkdown(conclusion)}</div>
                    ${investigation ? `
                        <div class="answer-section">
                            <div class="answer-section-title">Investigation Summary</div>
                            <div class="answer-section-content">${formatMarkdown(investigation)}</div>
                        </div>
                    ` : ""}
                    ${evidence ? `
                        <div class="answer-section">
                            <div class="answer-section-title">Evidence Citations</div>
                            <div class="answer-section-content">${formatMarkdown(evidence)}</div>
                        </div>
                    ` : ""}
                    ${uncertainty && uncertainty !== "None." ? `
                        <div class="answer-section">
                            <div class="answer-section-title">Uncertainty & Gaps</div>
                            <div class="answer-section-content">${formatMarkdown(uncertainty)}</div>
                        </div>
                    ` : ""}
                </div>
            </div>
        `;

        chatMessages.appendChild(el);
        scrollToBottom();

        // Render follow-up suggestions
        renderFollowUpSuggestions(result);
    }

    // ─────────────── Smart Follow-up Suggestions ───────────────
    function renderFollowUpSuggestions(result) {
        if (!followupContainer) return;

        const state = result.state || {};
        const chips = [];

        if (state.tests_run && state.tests_run.length > 0) {
            chips.push(`Inspect results for ${state.tests_run[0]}`);
        } else {
            chips.push("What automated tests cover this flow?");
        }

        if (state.files_examined && state.files_examined.length > 0) {
            chips.push(`Show recent git commits touching ${state.files_examined[0]}`);
        } else {
            chips.push("Show commit history for related files");
        }

        chips.push("Explain potential edge cases or failure modes");

        followupContainer.innerHTML = `
            <span class="followup-label">Follow-up:</span>
            ${chips.map(c => `<button class="followup-chip" data-query="${escapeHtml(c)}">${escapeHtml(c)}</button>`).join("")}
        `;
        followupContainer.style.display = "flex";
    }

    // ─────────────── SSE Investigation ───────────────
    async function startInvestigation(question) {
        isInvestigating = true;
        btnSend.disabled = true;
        iterationBadge.style.display = "flex";
        iterationText.textContent = "Starting...";

        currentAbortController = new AbortController();

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question, session_id: sessionId }),
                signal: currentAbortController.signal,
            });

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                const lines = buffer.split("\n");
                buffer = lines.pop(); // Incomplete line

                let eventType = "";
                let eventData = "";

                for (const line of lines) {
                    if (line.startsWith("event: ")) {
                        eventType = line.substring(7).trim();
                    } else if (line.startsWith("data: ")) {
                        eventData = line.substring(6).trim();
                        processEvent(eventType, eventData);
                        eventType = "";
                        eventData = "";
                    }
                }
            }
        } catch (err) {
            if (err.name !== "AbortError") {
                addSystemMessage(`<p style="color: var(--accent-rose);">Investigation Error: ${escapeHtml(err.message)}</p>`);
            }
        }

        isInvestigating = false;
        btnSend.disabled = false;
        iterationBadge.style.display = "none";
        currentAbortController = null;
    }

    function processEvent(type, dataStr) {
        try {
            const data = JSON.parse(dataStr);

            if (type === "step") {
                iterationText.textContent = `Iteration ${data.iteration || 0}`;
                addAgentStepCard(data);
            } else if (type === "result") {
                lastResult = data;
                addFinalAnswer(data);
                updateSidebarState(data);
            } else if (type === "stopped") {
                addSystemMessage("<p style='color: var(--accent-rose);'>Investigation stopped.</p>");
            } else if (type === "error") {
                addSystemMessage(`<p style="color: var(--accent-rose);">Error: ${escapeHtml(data.error || "Unknown error")}</p>`);
            }
        } catch (e) {
            console.warn("Failed to parse SSE event:", e);
        }
    }

    // ─────────────── Sidebar State Updates ───────────────
    function updateSidebarState(result) {
        const state = result.state || {};

        // Update hypotheses
        const hypotheses = state.hypotheses || [];
        hypoCount.textContent = hypotheses.length;
        if (hypotheses.length === 0) {
            hypothesesList.innerHTML = '<div class="empty-state">No hypotheses yet</div>';
        } else {
            hypothesesList.innerHTML = "";
            for (const h of hypotheses) {
                const item = document.createElement("div");
                item.className = `hypothesis-item ${h.status || "open"}`;
                item.dataset.id = h.id || "";
                item.innerHTML = `
                    <span class="hypothesis-status ${h.status || "open"}">${(h.status || "open").toUpperCase()}</span>
                    <span class="hypothesis-id">${escapeHtml(h.id || "")}</span>
                    ${escapeHtml(h.description || "")}
                `;
                hypothesesList.appendChild(item);
            }
        }

        // Update evidence
        const evidence = state.evidence || [];
        evidenceCount.textContent = evidence.length;
        if (evidence.length === 0) {
            evidenceList.innerHTML = '<div class="empty-state">No evidence collected</div>';
        } else {
            evidenceList.innerHTML = "";
            for (const ev of evidence) {
                const loc = ev.path || ev.commit || ev.test_identifier || "—";
                const locDisplay = ev.start_line ? `${loc}:${ev.start_line}-${ev.end_line || ""}` : loc;
                const item = document.createElement("div");
                item.className = "evidence-item";
                item.dataset.type = ev.type || "";
                item.dataset.path = ev.path || "";
                item.dataset.commit = ev.commit || "";
                item.dataset.testId = ev.test_identifier || "";
                item.dataset.startLine = ev.start_line || "";
                item.dataset.endLine = ev.end_line || "";
                item.dataset.snippet = ev.content_snippet || "";
                item.innerHTML = `
                    <span class="evidence-id">${escapeHtml(ev.id || "")}</span>
                    <span class="evidence-type ${ev.type || ""}">${escapeHtml(ev.type || "")}</span>
                    <span class="evidence-location">${escapeHtml(locDisplay)}</span>
                    <span class="evidence-verified ${ev.verified ? "yes" : "no"}">${ev.verified ? "✓" : "○"}</span>
                `;
                evidenceList.appendChild(item);
            }
        }
    }

    // ─────────────── Inspector Viewers ───────────────
    async function loadFileInInspector(path, startLine, endLine) {
        showInspectorHeader("SOURCE", true);
        inspectorContent.innerHTML = '<div class="tree-loading">Loading file...</div>';

        try {
            let url = `/api/file?path=${encodeURIComponent(path)}`;
            if (startLine) url += `&start_line=${startLine}`;
            if (endLine) url += `&end_line=${endLine}`;

            const resp = await fetch(url);
            const data = await resp.json();

            if (data.error) {
                inspectorContent.innerHTML = `<div class="empty-state">${escapeHtml(data.error)}</div>`;
                return;
            }

            currentRawInspectorText = data.content || "";
            renderCodeViewer(path, data.content || "", parseInt(startLine) || 1, parseInt(startLine) || null, parseInt(endLine) || null);
        } catch (e) {
            inspectorContent.innerHTML = `<div class="empty-state">Failed to load file</div>`;
        }
    }

    function renderCodeViewer(filePath, content, startLineNum, hlStart, hlEnd) {
        const lines = content.split("\n");

        let linesHtml = "";
        for (let i = 0; i < lines.length; i++) {
            const lineNum = startLineNum + i;
            const isHighlighted = hlStart && hlEnd && lineNum >= hlStart && lineNum <= hlEnd;
            linesHtml += `
                <div class="code-line ${isHighlighted ? "highlighted" : ""}" id="L${lineNum}">
                    <span class="code-line-number">${lineNum}</span>
                    <span class="code-line-content">${escapeHtml(lines[i])}</span>
                </div>
            `;
        }

        inspectorContent.innerHTML = `
            <div class="code-viewer">
                <div class="code-viewer-header">
                    <span class="code-viewer-path">${escapeHtml(filePath)}</span>
                    <span style="font-size: 11px; color: var(--text-dim);">${lines.length} lines</span>
                </div>
                <div class="code-viewer-body">
                    ${linesHtml}
                </div>
            </div>
        `;

        // Smooth scroll to highlighted line if present
        if (hlStart) {
            requestAnimationFrame(() => {
                const targetLine = document.getElementById(`L${hlStart}`);
                if (targetLine) {
                    targetLine.scrollIntoView({ behavior: "smooth", block: "center" });
                }
            });
        }
    }

    async function loadGitDiffInInspector(commit, base, target, path) {
        showInspectorHeader("GIT DIFF", true);
        inspectorContent.innerHTML = '<div class="tree-loading">Loading git diff...</div>';

        try {
            let url = "/api/git/diff?";
            if (commit) url += `commit=${encodeURIComponent(commit)}`;
            else if (base && target) url += `base=${encodeURIComponent(base)}&target=${encodeURIComponent(target)}`;
            if (path) url += `&path=${encodeURIComponent(path)}`;

            const resp = await fetch(url);
            const data = await resp.json();

            if (data.error) {
                inspectorContent.innerHTML = `<div class="empty-state">${escapeHtml(data.error)}</div>`;
                return;
            }

            currentRawInspectorText = data.diff || "";
            renderDiffViewer(commit || `${base}..${target}` || "Working Tree", data.diff || "No diff output.");
        } catch (e) {
            inspectorContent.innerHTML = `<div class="empty-state">Failed to load diff</div>`;
        }
    }

    function renderDiffViewer(title, diffText) {
        const rawLines = diffText.split("\n");
        let linesHtml = "";

        for (const line of rawLines) {
            let cls = "";
            let prefix = " ";
            if (line.startsWith("+") && !line.startsWith("+++")) {
                cls = "added";
                prefix = "+";
            } else if (line.startsWith("-") && !line.startsWith("---")) {
                cls = "removed";
                prefix = "-";
            } else if (line.startsWith("@@")) {
                cls = "info";
                prefix = "@";
            }

            linesHtml += `
                <div class="diff-line ${cls}">
                    <span class="diff-prefix">${prefix}</span>
                    <span class="diff-content">${escapeHtml(line)}</span>
                </div>
            `;
        }

        inspectorContent.innerHTML = `
            <div class="diff-viewer">
                <div class="diff-header">
                    <span><b>Diff:</b> ${escapeHtml(title)}</span>
                    <span>${rawLines.length} lines</span>
                </div>
                <div class="diff-body">
                    ${linesHtml}
                </div>
            </div>
        `;
    }

    function loadTestInInspector(testId, snippet) {
        showInspectorHeader("TEST", false);
        currentRawInspectorText = snippet || "";

        inspectorContent.innerHTML = `
            <div class="test-detail-card">
                <div class="card-title">
                    <span>${escapeHtml(testId || "Test Suite")}</span>
                    <button class="btn-header-action" id="btn-rerun-test" style="font-size: 11px;">▶ Run Test</button>
                </div>
                <div class="card-meta-row">
                    <span>Status: <b>Recorded in Evidence</b></span>
                </div>
                <div class="card-code-block">${escapeHtml(snippet || "No snippet captured.")}</div>
            </div>
        `;

        const btnRerun = document.getElementById("btn-rerun-test");
        if (btnRerun && testId) {
            btnRerun.addEventListener("click", async () => {
                btnRerun.disabled = true;
                btnRerun.textContent = "Running...";
                try {
                    const resp = await fetch("/api/test/run", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ test_identifier: testId }),
                    });
                    const res = await resp.json();
                    const statusText = res.exit_code === 0 ? "PASSED" : "FAILED";
                    const statusColor = res.exit_code === 0 ? "var(--accent-green)" : "var(--accent-rose)";
                    inspectorContent.innerHTML = `
                        <div class="test-detail-card">
                            <div class="card-title">
                                <span>${escapeHtml(testId)}</span>
                                <span style="color: ${statusColor}; font-weight: 700;">${statusText}</span>
                            </div>
                            <div class="card-meta-row">
                                <span>Exit code: <b>${res.exit_code}</b></span> |
                                <span>Duration: <b>${res.duration_seconds || 0}s</b></span>
                            </div>
                            <div class="card-code-block">${escapeHtml(res.stdout || res.output || res.stderr || "No output")}</div>
                        </div>
                    `;
                } catch (err) {
                    btnRerun.textContent = "Error";
                }
            });
        }
    }

    function loadHypothesisInInspector(h) {
        showInspectorHeader("HYPOTHESIS", false);
        const supp = (h.supporting_evidence || []).map(eid => `<span class="evidence-tag supporting" data-eid="${escapeHtml(eid)}">${escapeHtml(eid)}</span>`).join("") || "None";
        const cont = (h.contradicting_evidence || []).map(eid => `<span class="evidence-tag contradicting" data-eid="${escapeHtml(eid)}">${escapeHtml(eid)}</span>`).join("") || "None";

        inspectorContent.innerHTML = `
            <div class="hypothesis-detail-card">
                <div class="card-title">
                    <span>${escapeHtml(h.id || "")}</span>
                    <span class="hypothesis-status ${h.status || 'open'}">${(h.status || 'open').toUpperCase()}</span>
                </div>
                <p style="font-size: 13px; color: var(--text-primary); line-height: 1.6; margin: 10px 0;">
                    ${escapeHtml(h.description || "")}
                </p>
                <div style="margin-top: 12px;">
                    <div style="font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; margin-bottom: 4px;">Supporting Evidence:</div>
                    <div>${supp}</div>
                </div>
                <div style="margin-top: 10px;">
                    <div style="font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; margin-bottom: 4px;">Contradicting Evidence:</div>
                    <div>${cont}</div>
                </div>
            </div>
        `;
    }

    function showInspectorHeader(badgeText, showCopy) {
        btnCloseInspector.style.display = "block";
        if (btnCopyInspector) btnCopyInspector.style.display = showCopy ? "block" : "none";
        if (inspectorBadge) {
            inspectorBadge.textContent = badgeText;
            inspectorBadge.style.display = "inline-block";
        }
    }

    function showInspectorPlaceholder() {
        btnCloseInspector.style.display = "none";
        if (btnCopyInspector) btnCopyInspector.style.display = "none";
        if (inspectorBadge) inspectorBadge.style.display = "none";
        currentRawInspectorText = "";
        inspectorContent.innerHTML = `
            <div class="inspector-placeholder">
                <div class="placeholder-icon">📄</div>
                <p>Click on evidence items, citations, or file links to inspect source code, git diffs, and test results here.</p>
            </div>
        `;
    }

    // ─────────────── Markdown & Citations Formatter ───────────────
    function formatMarkdown(text) {
        if (!text) return "";

        // 1. Code blocks ```lang\ncode\n```
        let html = text.replace(/```([a-zA-Z0-9_\-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
            const langLabel = lang || "code";
            return `<div class="markdown-code-block"><div class="code-block-header"><span>${escapeHtml(langLabel)}</span><button class="btn-copy-code">Copy</button></div><pre><code>${escapeHtml(code.trim())}</code></pre></div>`;
        });

        // 2. Headings ###
        html = html.replace(/^### (.*$)/gim, '<h4 style="margin: 8px 0 4px; color: var(--text-primary); font-size: 13px;">$1</h4>');
        html = html.replace(/^## (.*$)/gim, '<h3 style="margin: 10px 0 6px; color: var(--accent-cyan); font-size: 14px;">$1</h3>');

        // 3. Bold **bold** and italic *italic*
        html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');

        // 4. Inline code `code`
        html = html.replace(/`([^`\n]+)`/g, '<span class="inline-code">$1</span>');

        // 5. Bullet list items
        html = html.replace(/^\s*-\s+(.*$)/gim, '<li style="margin-left: 16px; margin-bottom: 3px;">$1</li>');

        // 6. Citations link transformation (e.g. repopilot/config.py:42-50 or file.py)
        html = html.replace(/\b([a-zA-Z0-9_\-\.\/]+\.(?:py|js|ts|jsx|tsx|json|yml|yaml|toml|md|html|css|txt))(?::(\d+)(?:-(\d+))?)?\b/g, (match, path, start, end) => {
            const startAttr = start ? `data-start-line="${start}"` : "";
            const endAttr = end ? `data-end-line="${end}"` : start ? `data-end-line="${start}"` : "";
            return `<span class="citation-link" data-path="${path}" ${startAttr} ${endAttr} title="Inspect ${match}">${match}</span>`;
        });

        return html;
    }

    // ─────────────── Utilities ───────────────
    function escapeHtml(text) {
        if (!text) return "";
        const div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    function scrollToBottom() {
        requestAnimationFrame(() => {
            chatMessages.scrollTop = chatMessages.scrollHeight;
        });
    }

    // ─────────────── Boot ───────────────
    init();
})();
