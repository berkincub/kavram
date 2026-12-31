# INFERENCE_ENGINE MAS Facility Platform

Multi-process cyber-physical facility defense stack:

- `ADVERSARIAL_SIMULATOR`: STPA-based scenario and sensor stream generator
- `INFERENCE_ENGINE`: BiRNN+GCN inference and autonomous mitigation
- `SEMANTIC_GOVERNOR`: semantic reasoning, KG updates, Power BI report feed
- `APP`: cockpit GUI for live observability

## Project map (current)

```
birnn_gcn_facility/
│
├── mas_launch.py                 # Main launcher (spawns all core processes)
├── run_mas.bat                   # Windows launcher
├── shared/
│   ├── config_mas.py             # Central MAS config
│   └── ipc_protocol.py           # Dataclasses/contracts between processes
│
├── adversarial_simulator/        # Red-team STPA storyteller
├── inference_engine/             # Defender inference loop + mitigator
├── semantic_governor/            # Semantic batch processor + reporting
├── defender_agent/               # GUI app + model/training utilities
├── mas_orchestrator/             # Optional orchestrator research modules
│
├── outputs/                      # Runtime artifacts (powerbi_feed.csv, plots)
└── logs/                         # Runtime logs
```

## Quick start (MAS runtime)

```bash
pip install -r requirements_mas.txt
python mas_launch.py
```

Optional flags:

```bash
python mas_launch.py --no-friday   # run without semantic governor process
python mas_launch.py --no-mocker   # run without adversarial simulator
python mas_launch.py --debug
```

## Legacy/standalone model path

The `defender_agent` package still contains standalone model/training code:

```bash
python defender_agent/main.py --mode mock
python defender_agent/main.py --mode ifc
python defender_agent/main.py --mode train
```

## Outputs

- `outputs/powerbi_feed.csv`: semantic report stream for BI dashboarding
- `outputs/analysis_results.txt`: statistical analysis summary
- `outputs/analysis_plots/`: generated diagnostic plots
