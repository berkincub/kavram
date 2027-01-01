/**
 * graph.js - Kavram legacy facility graph
 * D3 Force Simulation with floor-based Y-axis grouping.
 * requestAnimationFrame render loop for 60fps canvas performance.
 */

class SpatialDigitalTwin {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        this.nodes = [];
        this.edges = [];
        this.floors = [];       // sorted unique floor names
        this.simulation = null;
        this.isRunning = false;
        this._nodeIndex = {};   // fast lookup by id

        this.resize();
        window.addEventListener('resize', () => this._onResize());
    }

    resize() {
        const parent = this.canvas.parentElement;
        this.canvas.width  = parent.clientWidth  || 600;
        this.canvas.height = parent.clientHeight || 400;
    }

    _onResize() {
        this.resize();
        if (this.simulation) {
            const cx = this.canvas.width / 2;
            const cy = this.canvas.height / 2;
            this.simulation.force("center", d3.forceCenter(cx, cy));
            this._applyFloorForces();
            this.simulation.alpha(0.3).restart();
        }
    }

    // ── Floor Y-positioning helpers ────────────────────────────────────────────

    _buildFloorMap() {
        // Sort floors: try numeric sort if they contain numbers
        const raw = [...new Set(this.nodes.map(n => n.floor || 'Ground'))];
        raw.sort((a, b) => {
            const na = parseInt(a.replace(/\D/g, ''));
            const nb = parseInt(b.replace(/\D/g, ''));
            if (!isNaN(na) && !isNaN(nb)) return na - nb;
            return a.localeCompare(b);
        });
        this.floors = raw;
    }

    _floorY(floorName) {
        const H = this.canvas.height;
        const PADDING = 60;
        const idx = this.floors.indexOf(floorName);
        if (idx === -1 || this.floors.length <= 1) return H / 2;
        // Higher floor index → lower Y (top of canvas = highest floor)
        const t = idx / (this.floors.length - 1);
        return PADDING + (H - PADDING * 2) * (1 - t);
    }

    _applyFloorForces() {
        // forceY per node based on its floor
        this.simulation.force("floorY", d3.forceY()
            .y(d => this._floorY(d.floor || 'Ground'))
            .strength(0.6)
        );
    }

    // ── Topology Loading ───────────────────────────────────────────────────────

    async loadTopology() {
        try {
            const [spacesRes, edgesRes] = await Promise.all([
                fetch('/api/spaces'),
                fetch('/api/edges')
            ]);
            const spaces   = await spacesRes.json();
            const edgeData = await edgesRes.json();

            // Build Nodes
            this.nodes = spaces.map((space, i) => {
                let name = space.name || '';
                // Replace ugly 22-char IFC hashes
                if (!name || name.length === 22 || name === space.global_id) {
                    name = `Space-${i + 1}`;
                }
                const area       = space.area_m2 || 12;
                const baseRadius = Math.max(6, Math.min(22, Math.sqrt(area) * 1.4));
                const floor      = space.floor || 'Ground';

                return { id: space.global_id, name, floor, area, baseRadius, score: 0.0, ripples: [] };
            });

            // Build fast lookup
            this._nodeIndex = Object.fromEntries(this.nodes.map(n => [n.id, n]));

            // Build Edges (D3 needs string ids when using .id accessor)
            this.edges = edgeData.map(e => ({ source: e.source_id, target: e.target_id }));

            this._buildFloorMap();
            this._startSimulation();

            if (this.nodes.length === 0) this.loadMockTopology();

        } catch (err) {
            console.error("Topology load error:", err);
            this.loadMockTopology();
        }
    }

    _startSimulation() {
        if (this.simulation) this.simulation.stop();

        const cx = this.canvas.width / 2;
        const cy = this.canvas.height / 2;

        this.simulation = d3.forceSimulation(this.nodes)
            .force("link",    d3.forceLink(this.edges).id(d => d.id).distance(70).strength(0.5))
            .force("charge",  d3.forceManyBody().strength(-320))          // strong repulsion
            .force("center",  d3.forceCenter(cx, cy))
            .force("collide", d3.forceCollide().radius(d => (d.baseRadius || 8) + 10).strength(1.0))
            .alphaDecay(0.02)    // slow cool-down so nodes keep breathing a little
            .velocityDecay(0.4);

        this._applyFloorForces();
        // No .on("tick") needed — our rAF loop reads node.x/y every frame
    }

    // ── Mock fallback ──────────────────────────────────────────────────────────

    loadMockTopology() {
        const FLOORS = ['Ground', '1st Floor', '2nd Floor', '3rd Floor'];
        const ROOM_TYPES = ['Lobby', 'Office', 'HVAC', 'Server Room', 'Corridor', 'Lab', 'Storage'];

        this.nodes = [];
        for (let i = 0; i < 28; i++) {
            const floor = FLOORS[Math.floor(i / 7)];
            const type  = ROOM_TYPES[i % ROOM_TYPES.length];
            this.nodes.push({
                id:         `node_${i}`,
                name:       `${type} ${i + 101}`,
                floor,
                area:       10 + Math.random() * 80,
                baseRadius: 6 + Math.random() * 10,
                score:      0.0,
                ripples:    []
            });
        }
        this._nodeIndex = Object.fromEntries(this.nodes.map(n => [n.id, n]));

        this.edges = [];
        for (let i = 0; i < this.nodes.length - 1; i++) {
            this.edges.push({ source: `node_${i}`, target: `node_${i + 1}` });
            if (Math.random() > 0.65 && i > 0) {
                this.edges.push({ source: `node_${i}`, target: `node_${Math.floor(Math.random() * i)}` });
            }
        }

        this.floors = [...FLOORS];
        this._startSimulation();
    }

    // ── Public helpers ─────────────────────────────────────────────────────────

    getNodeName(nodeId) {
        const n = this._nodeIndex[nodeId];
        if (n) return n.name;
        if (!nodeId) return 'Unknown';
        if (String(nodeId).length >= 20) return `Space-${String(nodeId).slice(-4)}`;
        return String(nodeId);
    }

    getNodeList() {
        return this.nodes.map(n => ({ id: n.id, name: n.name, floor: n.floor }));
    }

    updateNodeState(nodeId, anomalyScore) {
        const node = this._nodeIndex[nodeId] || this.nodes.find(n => n.name === nodeId);
        if (!node) return;
        const old  = node.score;
        node.score = anomalyScore;
        if (anomalyScore > 0.7 && old < 0.5) {
            node.ripples.push({ radius: 0, alpha: 1.0 });
        }
    }

    // ── Animation loop ─────────────────────────────────────────────────────────

    start() {
        if (!this.isRunning) { this.isRunning = true; this._loop(); }
    }

    stop() { this.isRunning = false; }

    _loop() {
        if (!this.isRunning) return;
        this._render();
        requestAnimationFrame(() => this._loop());
    }

    // ── Render ─────────────────────────────────────────────────────────────────

    _render() {
        const ctx = this.ctx;
        const W   = this.canvas.width;
        const H   = this.canvas.height;

        ctx.clearRect(0, 0, W, H);

        // ── Floor separator lines ──
        if (this.floors.length > 1) {
            ctx.save();
            ctx.font = '9px JetBrains Mono';
            ctx.textBaseline = 'middle';

            this.floors.forEach((floor, idx) => {
                const y = this._floorY(floor);

                // Dashed separator
                ctx.setLineDash([4, 8]);
                ctx.lineWidth = 0.5;
                ctx.strokeStyle = 'rgba(56,189,248,0.18)';
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(W, y);
                ctx.stroke();
                ctx.setLineDash([]);

                // Floor label on the right
                ctx.fillStyle = 'rgba(56,189,248,0.35)';
                ctx.fillText(`▸ ${floor}`, W - 90, y - 8);
            });
            ctx.restore();
        }

        // ── Edges ──
        this.edges.forEach(edge => {
            const s = edge.source;
            const t = edge.target;
            if (!s || !t || s.x == null || t.x == null) return;

            const avg = ((s.score || 0) + (t.score || 0)) / 2;
            let color;
            if (avg > 0.7) color = `rgba(239,68,68,${0.15 + avg * 0.5})`;
            else if (avg > 0.4) color = `rgba(245,158,11,${0.15 + avg * 0.4})`;
            else color = 'rgba(56,189,248,0.12)';

            ctx.beginPath();
            ctx.lineWidth = 0.8 + avg;
            ctx.strokeStyle = color;
            ctx.moveTo(s.x, s.y);
            ctx.lineTo(t.x, t.y);
            ctx.stroke();
        });

        // ── Nodes ──
        this.nodes.forEach(node => {
            if (node.x == null) return;

            // Ripple rings
            for (let i = node.ripples.length - 1; i >= 0; i--) {
                const r = node.ripples[i];
                r.radius += 1.8;
                r.alpha  -= 0.018;
                if (r.alpha <= 0) { node.ripples.splice(i, 1); continue; }
                ctx.beginPath();
                ctx.arc(node.x, node.y, r.radius, 0, Math.PI * 2);
                ctx.strokeStyle = `rgba(239,68,68,${r.alpha})`;
                ctx.lineWidth   = 1.5;
                ctx.stroke();
            }

            // Color
            let fill, glow;
            if (node.score >= 0.75) {
                fill = '#EF4444'; glow = 'rgba(239,68,68,0.8)';
            } else if (node.score >= 0.45) {
                fill = '#F59E0B'; glow = 'rgba(245,158,11,0.7)';
            } else {
                fill = '#10B981'; glow = 'rgba(16,185,129,0.4)';
            }

            const r = (node.baseRadius || 8) + node.score * 5;

            // Glow
            ctx.shadowBlur  = node.score > 0.4 ? 18 : 6;
            ctx.shadowColor = glow;

            // Circle
            ctx.beginPath();
            ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
            ctx.fillStyle = fill;
            ctx.fill();

            // Border ring
            ctx.beginPath();
            ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(255,255,255,0.25)';
            ctx.lineWidth   = 0.8;
            ctx.stroke();

            ctx.shadowBlur = 0;

            // Always show label (small), highlight if anomalous
            const labelAlpha = node.score > 0.4 ? 0.95 : 0.55;
            ctx.fillStyle = `rgba(226,232,240,${labelAlpha})`;
            ctx.font = node.score > 0.4 ? 'bold 10px JetBrains Mono' : '9px JetBrains Mono';
            ctx.textBaseline = 'top';
            ctx.fillText(node.name, node.x + r + 3, node.y - 5);

            // Area badge for anomalous nodes
            if (node.score > 0.4 && node.area) {
                ctx.fillStyle = 'rgba(245,158,11,0.7)';
                ctx.font = '8px JetBrains Mono';
                ctx.fillText(`${Math.round(node.area)}m²`, node.x + r + 3, node.y + 6);
            }
        });
    }
}
