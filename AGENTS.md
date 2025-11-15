# AGENTS.md

## Repository Purpose
This repository is a monorepo for a professional-grade football tactical analysis software. The core custom logic will be built in src/ and integrations/.

## Third-Party Code (Read-Only)
All code under 	hird_party/ is managed by git submodule. DO NOT modify code inside 	hird_party/*. Your task is to write "glue code" and adapters in the integrations/ directory to connect these libraries.

* 	hird_party/tracklab: The core modular tracking framework (detector/reid/tracker).
* 	hird_party/sn-gamestate: Used for game state reconstruction (tracking, identification, minimap BEV).
* 	hird_party/sn-spotting: Used for action/event spotting benchmarks (Pass, Shot, Goal).
* 	hird_party/sn-calibration: Camera calibration tools.
* 	hird_party/soccer-analytics-yolov8: YOLOv8+Supervision example for basic analytics (possession, speed).
* 	hird_party/football_analysis: Another analytics example with Voronoi diagrams.

## Development Flow
1. Your code goes into src/ (core logic) or integrations/ (adapters).
2. New features require new tests in 	ests/.
3. All configuration parameters must be externalized to .yaml files in configs/.
4. Do not commit large data files (videos, models).
