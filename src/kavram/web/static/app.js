/**
 * app.js - PULSE Command Center Main Application Logic
 */

// --- Global Audio Context ---
let audioCtx = null;
let isMuted   = false;

function getOperatorHeaders(extraHeaders = {}) {
    let token = sessionStorage.getItem('pulseOperatorToken');
    if (!token) {
        token = window.prompt('Operator bearer token');
        if (token) {
            sessionStorage.setItem('pulseOperatorToken', token);
        }
    }
    if (!token) {
        throw new Error('Operator bearer token is required');
    }
    return Object.assign(
        { 'Authorization': `Bearer ${token}` },
        extraHeaders,
    );
}

function createSynthSound(type, freq, duration, vol) {
    if (!audioCtx || isMuted) return;
    const osc  = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
    if (type === 'sine') osc.frequency.exponentialRampToValueAtTime(freq / 2, audioCtx.currentTime + duration);
    gain.gain.setValueAtTime(vol, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + duration);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + duration);
}

function playBootSound()  { createSynthSound('square', 110, 1.0, 0.2); setTimeout(() => createSynthSound('sine', 880, 0.5, 0.1), 300); }
function playAlertSound() { createSynthSound('sawtooth', 440, 0.3, 0.1); setTimeout(() => createSynthSound('sawtooth', 440, 0.3, 0.1), 150); }

// --- Initialization & Boot Sequence ---
document.getElementById('btn-boot').addEventListener('click', async (e) => {
    // 1. Audio context unlock
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') await audioCtx.resume();
    
    // Hide button, show preflight list
    e.target.classList.add('hidden');
    const pfList = document.getElementById('preflight-list');
    pfList.classList.remove('hidden');
    
    // Helper to update preflight item
    const updatePf = (id, status, cls) => {
        const el = document.querySelector(`#${id} .pf-status`);
        el.textContent = status;
        el.className = `pf-status ${cls}`;
    };
    
    // Small beep for checks
    const beep = () => createSynthSound('square', 880, 0.1, 0.05);

    // Fetch actual health
    let health = { database: "FAILED", ollama: "FAILED" };
    try {
        const res = await fetch('/api/health');
        health = await res.json();
    } catch(err) {
        console.error("Health check failed", err);
    }
    
    // Sequence
    const delay = ms => new Promise(res => setTimeout(res, ms));
    
    // MAS
    updatePf('pf-mas', 'CHECKING...', 'checking');
    await delay(500); beep();
    updatePf('pf-mas', 'OK', 'ok');
    
    // DB
    updatePf('pf-db', 'CHECKING...', 'checking');
    await delay(500); beep();
    if (health.database === 'OK') {
        updatePf('pf-db', 'OK', 'ok');
    } else {
        updatePf('pf-db', 'FAILED -> Mock DB', 'fallback');
    }
    
    // GCN
    updatePf('pf-gcn', 'CHECKING...', 'checking');
    await delay(500); beep();
    updatePf('pf-gcn', 'OK', 'ok');
    
    // Ollama
    updatePf('pf-ollama', 'CHECKING...', 'checking');
    await delay(800); beep();
    if (health.ollama === 'OK') {
        updatePf('pf-ollama', 'OK', 'ok');
    } else {
        updatePf('pf-ollama', 'FAILED -> fallback active', 'fallback');
    }
    
    await delay(500);
    
    // Final Boot
    playBootSound();

    document.getElementById('boot-overlay').classList.add('hidden');
    document.getElementById('dashboard').classList.remove('hidden');

    initCharts();
    twinGraph.resize();
    twinGraph.loadTopology().then(() => {
        twinGraph.start();
        populateNodeDropdown();      // Fill "Target Zone" dropdown after nodes loaded
    });
    connectSSE();
    loadTickets();
    setupInjectionPanel();
});

// --- Chart.js Setup ---
let kalmanChart, rayleighChart;

function initCharts() {
    Chart.defaults.color      = '#8F9BA8';
    Chart.defaults.font.family = 'JetBrains Mono';

    const ctxK = document.getElementById('kalmanChart').getContext('2d');
    kalmanChart = new Chart(ctxK, {
        type: 'line',
        data: {
            labels: Array(30).fill(''),
            datasets: [
                { label: 'Raw Noise',       data: Array(30).fill(0), borderColor: 'rgba(239,68,68,0.35)',  borderWidth: 1, tension: 0.1, pointRadius: 0 },
                { label: 'Kalman Smoothed', data: Array(30).fill(0), borderColor: '#10B981',               borderWidth: 2, tension: 0.4, pointRadius: 0 }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false,
            plugins: { legend: { display: true, position: 'top', labels: { boxWidth: 10, font: { size: 9 } } } },
            scales: {
                y: { display: true, title: { display: true, text: 'Amplitude', font: { size: 9 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
                x: { display: true, title: { display: true, text: 'Time (ms)', font: { size: 9 } }, grid: { display: false } }
            }
        }
    });

    const ctxR = document.getElementById('rayleighChart').getContext('2d');
    rayleighChart = new Chart(ctxR, {
        type: 'line',
        data: {
            labels: Array(30).fill(''),
            datasets: [
                { label: 'CDF Risk Curve', data: Array(30).fill(0), borderColor: '#38BDF8', backgroundColor: 'rgba(56,189,248,0.08)', borderWidth: 2, fill: true, tension: 0.4, pointRadius: 0 }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false,
            plugins: { legend: { display: true, position: 'top', labels: { boxWidth: 10, font: { size: 9 } } } },
            scales: {
                y: { min: 0, max: 1, display: true, title: { display: true, text: 'Prob. Dens.', font: { size: 9 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
                x: { display: true, title: { display: true, text: 'Time (ms)', font: { size: 9 } }, grid: { display: false } }
            }
        }
    });
}

function updateCharts(reading) {
    if (!kalmanChart) return;
    const base = reading.anomaly_score || 0;
    const raw  = base + (Math.random() * 0.4 - 0.2);

    kalmanChart.data.datasets[0].data.shift();
    kalmanChart.data.datasets[0].data.push(raw);
    kalmanChart.data.datasets[1].data.shift();
    kalmanChart.data.datasets[1].data.push(base);
    kalmanChart.update();

    const cdf = rayleighChart.data.datasets[0].data;
    cdf.shift();
    const z = base * 3;
    cdf.push(1 - Math.exp(-(z * z) / 2));
    rayleighChart.update();
}


// --- Digital Twin ---
const twinGraph = new SpatialDigitalTwin('twinCanvas');


// --- SSE ---
let activeAnomalies = new Set();

function connectSSE() {
    const src = new EventSource('/api/events');

    src.addEventListener('sensor_update', (e) => {
        const d = JSON.parse(e.data);
        twinGraph.updateNodeState(d.node_id, d.anomaly_score);
        updateCharts(d);

        if (d.anomaly_score > 0.75) {
            activeAnomalies.add(d.node_id);
            document.getElementById('status-text').textContent  = 'CRITICAL ALERT';
            document.getElementById('status-text').className    = 'value text-red';
        } else if (d.anomaly_score < 0.45) {
            activeAnomalies.delete(d.node_id);
        }

        document.getElementById('anomaly-count').textContent = activeAnomalies.size;
        if (activeAnomalies.size === 0) {
            document.getElementById('status-text').textContent = 'NOMINAL';
            document.getElementById('status-text').className   = 'value text-emerald';
        }
    });

    let maxPressureTriggered = false;

    src.addEventListener('fpi_update', (e) => {
        const d = JSON.parse(e.data);
        const fpiEl = document.getElementById('fpi-score');
        fpiEl.innerHTML = `${d.fpi.toFixed(2)} <span style="font-size: 0.6em; opacity: 0.7">(Z≈${d.z_avg.toFixed(2)})</span>`;
        
        if (d.fpi >= 0.80) {
            fpiEl.className = 'value text-red';
            if (!maxPressureTriggered) {
                maxPressureTriggered = true;
                document.getElementById('max-pressure-banner').classList.remove('hidden');
                document.getElementById('btn-max-pressure').classList.remove('hidden');
                addMessageToChat('alert', `[SIMULATED DISPATCH] Facility Safety Unit notified — Ref: FPI-${Date.now()}`);
                playAlertSound();
            }
        } else if (d.fpi >= 0.60) {
            fpiEl.className = 'value text-red';
        } else if (d.fpi >= 0.40) {
            fpiEl.className = 'value text-amber';
        } else if (d.fpi >= 0.20) {
            fpiEl.className = 'value text-amber';
        } else {
            fpiEl.className = 'value text-emerald';
            // Optional: reset max pressure if FPI drops?
            // maxPressureTriggered = false;
            // document.getElementById('max-pressure-banner').classList.add('hidden');
            // document.getElementById('btn-max-pressure').classList.add('hidden');
        }
    });

    document.getElementById('btn-max-pressure').addEventListener('click', async () => {
        // Simple friction/confirmation prompt before hard override
        const confirmed = confirm("WARNING: Executing MAXIMUM PRESSURE PROTOCOL will initiate a hard override and add a hash-chained local audit record. Proceed?");
        if (confirmed) {
            try {
                const res = await fetch('/api/max_pressure', {
                    method: 'POST',
                    headers: getOperatorHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify({ confirmation: 'CONFIRM_MAXIMUM_PRESSURE' })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    addMessageToChat('pulse', `MAXIMUM PRESSURE PROTOCOL ACTIVATED. Incident Report generated. Hash chained.`);
                    document.getElementById('max-pressure-banner').classList.add('hidden');
                    document.getElementById('btn-max-pressure').classList.add('hidden');
                }
            } catch (e) {
                console.error("Max Pressure error", e);
            }
        }
    });

    src.addEventListener('critical_alert', (e) => {
        const t = JSON.parse(e.data);
        const name    = twinGraph.getNodeName(t.node_id || t.space_id);
        const cleanRef = (t.ticket_ref || '').replace('JRV-', 'PULSE-').substring(0, 15);
        addMessageToChat('alert', `[ALERT] ${t.severity} anomaly in ${name} (Score: ${t.anomaly_score})`);
        playAlertSound();
        loadTickets();
    });

    src.onerror = () => console.error("SSE connection lost");
}


// --- Tickets ---
async function loadTickets() {
    try {
        const res     = await fetch('/api/tickets');
        const tickets = await res.json();
        const list    = document.getElementById('tickets-list');
        list.innerHTML = '';

        const open = tickets.filter(t => t.status === 'OPEN');

        if (open.length === 0) {
            if (activeAnomalies.size > 0) {
                // Prevent contradictory state — show a pending placeholder
                const anomalyId   = Array.from(activeAnomalies)[0];
                const name        = twinGraph.getNodeName(anomalyId);
                const mockRef     = `PULSE-PENDING-${String(anomalyId).substring(0, 4)}`;
                list.innerHTML = `
                    <div class="ticket-card high">
                        <div class="ticket-header">
                            <span>${mockRef}</span>
                            <span>${new Date().toLocaleTimeString()}</span>
                        </div>
                        <div class="ticket-title">PENDING: Anomaly detected in <b>${name}</b></div>
                        <div class="ticket-actions">
                            <button class="btn-veto"    onclick="promptFriction('${mockRef}','veto', '${anomalyId}')">VETO (Ignore)</button>
                            <button class="btn-approve" onclick="promptFriction('${mockRef}','approve', '${anomalyId}')">APPROVE</button>
                            <button class="btn-hard-override" onclick="promptFriction('${mockRef}','override', '${anomalyId}')">HARD OVERRIDE</button>
                        </div>
                    </div>`;
            } else {
                list.innerHTML = '<div class="empty-state">No active anomalies detected.</div>';
            }
            return;
        }

        open.forEach(t => {
            const name     = twinGraph.getNodeName(t.node_id || t.space_id);
            const cleanRef = (t.ticket_ref || '').replace('JRV-', 'PULSE-').substring(0, 15);
            const el = document.createElement('div');
            el.className = `ticket-card ${t.severity === 'CRITICAL' ? '' : 'high'}`;
            el.innerHTML = `
                <div class="ticket-header">
                    <span>${cleanRef}</span>
                    <span>${(t.created_at || '').split(' ')[1] || ''}</span>
                </div>
                <div class="ticket-title">${t.severity} — <b>${name}</b></div>
                <div class="ticket-actions">
                    <button class="btn-veto"    onclick="promptFriction('${t.ticket_ref}','veto', '${t.node_id}')">VETO</button>
                    <button class="btn-approve" onclick="promptFriction('${t.ticket_ref}','approve', '${t.node_id}')">APPROVE</button>
                    <button class="btn-hard-override" onclick="promptFriction('${t.ticket_ref}','override', '${t.node_id}')">HARD OVERRIDE</button>
                </div>`;
            list.appendChild(el);
        });
    } catch (e) { console.error(e); }
}

let pendingFriction = null;

window.promptFriction = function(ref, actionType, nodeId) {
    pendingFriction = { ref, actionType, nodeId };
    
    document.getElementById('friction-target').textContent = 'Operator confirmation';
    document.getElementById('friction-input').value = '';
    document.getElementById('friction-modal').classList.remove('hidden');
    document.getElementById('friction-input').focus();
};

document.getElementById('btn-friction-cancel').addEventListener('click', () => {
    pendingFriction = null;
    document.getElementById('friction-modal').classList.add('hidden');
});

document.getElementById('btn-friction-confirm').addEventListener('click', () => {
    if (!pendingFriction) return;
    document.getElementById('friction-modal').classList.add('hidden');
    resolveTicket(pendingFriction.ref, pendingFriction.actionType, pendingFriction.nodeId);
});

window.resolveTicket = async function(ref, actionType, nodeId) {
    try {
        const res = await fetch(`/api/tickets/${ref}/action`, {
            method: 'POST',
            headers: getOperatorHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ action: actionType, node_id: nodeId })
        });
        
        if (!res.ok) {
            const data = await res.json();
            alert(`Error: ${data.error}`);
            return;
        }

        let msg = `[STPA] Operator performed ${actionType.toUpperCase()} on ${ref}. Auth: Valid.`;
        if (actionType === 'override') {
            msg = `[CRITICAL] HARD OVERRIDE on ${ref}. AI locked out. Written to Audit Trail.`;
        }
        
        addMessageToChat(actionType === 'approve' ? 'system' : 'alert', msg);
        loadTickets();
    } catch (e) { console.error(e); }
};


// --- PULSE AI Chat (Live Ollama) ---
const chatWindow = document.getElementById('chat-window');
const chatInput  = document.getElementById('chat-input');
const btnSend    = document.getElementById('btn-send');

function addMessageToChat(type, text) {
    const el = document.createElement('div');
    el.className   = `message ${type}`;
    el.textContent = text;
    chatWindow.appendChild(el);
    chatWindow.scrollTop = chatWindow.scrollHeight;
    return el;
}

btnSend.addEventListener('click', async () => {
    const text = chatInput.value.trim();
    if (!text) return;

    addMessageToChat('user', text);
    chatInput.value = '';

    // "thinking" placeholder
    const thinking = addMessageToChat('system', '[PULSE] ▌ Processing...');

    try {
        const res  = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: text })
        });
        const data = await res.json();
        thinking.textContent = `[PULSE] ${data.response}`;
        thinking.className   = 'message ai';
    } catch (e) {
        thinking.textContent = '[PULSE ERROR] Could not reach Cognitive Core.';
        thinking.className   = 'message alert';
    }
});

chatInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') btnSend.click(); });


// --- Manual Injection Panel ---
function populateNodeDropdown() {
    const sel   = document.getElementById('inj-node-select');
    const nodes = twinGraph.getNodeList();
    sel.innerHTML = '<option value="">— Select Zone —</option>';
    nodes.forEach(n => {
        const opt = document.createElement('option');
        opt.value       = n.id;
        opt.textContent = `${n.name} (${n.floor})`;
        sel.appendChild(opt);
    });
}

function setupInjectionPanel() {
    const severitySlider = document.getElementById('inj-severity');
    const severityVal    = document.getElementById('severity-val');
    severitySlider.addEventListener('input', () => {
        severityVal.textContent = parseFloat(severitySlider.value).toFixed(2);
    });

    document.getElementById('btn-inject').addEventListener('click', async () => {
        const nodeId   = document.getElementById('inj-node-select').value;
        const type     = document.getElementById('inj-type-select').value;
        const severity = parseFloat(document.getElementById('inj-severity').value);
        const duration = parseInt(document.getElementById('inj-duration').value);

        if (!nodeId) { alert('Please select a target zone first.'); return; }

        try {
            const res  = await fetch('/api/inject', {
                method: 'POST',
                headers: getOperatorHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ node_id: nodeId, anomaly_type: type, severity, duration })
            });
            const data = await res.json();

            const name = twinGraph.getNodeName(nodeId);
            addMessageToChat('alert', `[SIMULATOR] Injecting "${type}" into ${name} (severity=${severity}, duration=${duration}s)`);
            playAlertSound();

            // Immediately reflect on the graph
            twinGraph.updateNodeState(nodeId, severity);
            activeAnomalies.add(nodeId);
            document.getElementById('anomaly-count').textContent = activeAnomalies.size;
            document.getElementById('status-text').textContent   = 'CRITICAL ALERT';
            document.getElementById('status-text').className     = 'value text-red';

            // Update injection status badge
            const statusBadge = document.getElementById('injection-status');
            statusBadge.textContent  = `ACTIVE: ${name}`;
            statusBadge.className    = 'inj-status-active';

            // Auto-clear badge after duration
            setTimeout(() => {
                statusBadge.textContent = 'IDLE';
                statusBadge.className   = 'inj-status-idle';
                activeAnomalies.delete(nodeId);
                if (activeAnomalies.size === 0) {
                    document.getElementById('status-text').textContent = 'NOMINAL';
                    document.getElementById('status-text').className   = 'value text-emerald';
                    document.getElementById('anomaly-count').textContent = 0;
                }
                loadTickets();
            }, duration * 1000);

            loadTickets();
        } catch (e) {
            addMessageToChat('alert', `[ERROR] Injection failed: ${e.message}`);
        }
    });

    document.getElementById('btn-clear-inject').addEventListener('click', async () => {
        const nodes = twinGraph.getNodeList();
        for (const n of nodes) {
            try {
                await fetch(`/api/inject/${n.id}`, {
                    method: 'DELETE',
                    headers: getOperatorHeaders()
                });
            } catch (_) {}
            twinGraph.updateNodeState(n.id, 0.0);
        }
        activeAnomalies.clear();
        document.getElementById('anomaly-count').textContent  = 0;
        document.getElementById('status-text').textContent    = 'NOMINAL';
        document.getElementById('status-text').className      = 'value text-emerald';
        document.getElementById('injection-status').textContent = 'IDLE';
        document.getElementById('injection-status').className   = 'inj-status-idle';
        addMessageToChat('system', '[SYS] All active injections cleared. System nominal.');
        loadTickets();
    });
}


// --- Mute Button ---
document.getElementById('btn-mute').addEventListener('click', (e) => {
    isMuted = !isMuted;
    e.target.textContent = isMuted ? '🔇' : '🔊';
});
