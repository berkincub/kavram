# Kavram

Kavram is a multi-agent cyber-physical systems (CPS) framework for facility
monitoring and defense. It combines sensor simulation and replay, BiRNN/GCN
inference, semantic alert analysis, validation, and an optional web command
center.

## Repository layout

```text
src/kavram/
├── core/          Shared configuration, IPC contracts, and utilities
├── defender/      Sensor data, models, validation, and facility agents
├── governor/      Semantic analysis, ontology, and reporting
├── inference/     Inference engine, alert schema, and mitigation
├── integrations/  BIM and cross-discipline integrations
├── simulator/     STPA/FDIA simulation and telemetry replay
└── web/           FastAPI service and its static dashboard

scripts/
├── run_mas.py             Multi-process system launcher
├── run_mas.bat            Windows launcher
├── build_adjacency.py     IFC topology preparation
└── visualize_topology.py  Topology report and visualization

tools/             Standalone replay and graph-rendering utilities
configs/           User-managed configuration files
data/              Input and processed datasets
artifacts/          Shared output and log placeholders
tests/              Project-level tests
```

The legacy `backup_archive/` and V6 staging tree are preserved on the
`archive/v5-legacy` branch; neither is part of the active source tree or a
runtime dependency.

## Requirements and installation

Use Python 3.10 or newer. From the repository root, create and activate a
virtual environment, then install Kavram in editable mode:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e .
```

The optional IFC tooling can be installed with
`python -m pip install -e ".[bim]"`. For local development and tests, use
`python -m pip install -e ".[dev]"`.

Generated training CSVs are intentionally not versioned. Rebuild them from the
included source data when needed:

```bash
python -m kavram.defender.data.mock_sensor_data
python -m kavram.defender.data.lbnl_dataset
python -m kavram.defender.data.create_combined_dataset
```

## Environment configuration

Copy `.env.example` to `.env` and configure only the integrations you use.
`.env` is ignored by Git; never commit credentials. Notion and Power BI are
disabled by default. Keep `USE_CUDA=false` for CPU execution and set it to
`true` when CUDA is available. Kavram uses local Ollama by
default (`http://localhost:11434`, model `qwen2.5:1.5b`); start Ollama and pull
that model if semantic LLM analysis is required.

## Running

Install the package first, then launch from the repository root:

```bash
python scripts/run_mas.py
```

Useful launcher options:

```bash
python scripts/run_mas.py --no-friday   # Disable the semantic governor
python scripts/run_mas.py --run-mocker # Start the adversarial simulator
python scripts/run_mas.py --web        # Start the web command center
python scripts/run_mas.py --benchmark-mode
python scripts/run_mas.py --debug
```

On Windows, run `scripts\run_mas.bat`. The topology utilities can also be run
directly after installation:

```bash
python scripts/build_adjacency.py
python scripts/visualize_topology.py
```

The web service can be started separately with
`uvicorn kavram.web.server:app --host 127.0.0.1 --port 8000`.
Input datasets remain under `data/`. Runtime output handling is not yet fully
centralized: older components still write to module-local `outputs/` folders.
Generated files there are ignored and remain local to each checkout.
