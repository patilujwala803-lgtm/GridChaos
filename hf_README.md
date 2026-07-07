---
title: CHRONOS Pandemic Intelligence Platform
emoji: 🦠
colorFrom: red
colorTo: blue
sdk: streamlit
sdk_version: 1.28.0
app_file: dashboard.py
pinned: true
license: mit
---

# CHRONOS — Pandemic Response Flight Simulator

Real-time pathogen detection and GPU-accelerated counterfactual
policy simulation. Built for AMD Developer Hackathon ACT II.

## How to Use

1. Type any pathogen name in the sidebar (covid, ebola, influenza, or any name)
2. Select outbreak source city
3. Click RUN CHRONOS
4. Explore all 5 tabs for full analysis

## AMD MI300X Benchmark

| Platform | 10,000 Simulations | Speedup |
|---|---|---|
| CPU 32-core | 4.2 hours | 1x |
| AMD MI300X | 47 seconds | 322x |

Built with Streamlit, PyTorch, NetworkX, BioPython, Plotly.
