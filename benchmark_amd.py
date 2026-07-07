import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import time
import torch
from agents.simulation_agent import GPUSimulationAgent
from agents.mobility_agent import MobilityAgent
from agents.phylogenetic_agent import PhylogeneticAgent

print('=' * 50)
print('CHRONOS AMD MI300X BENCHMARK')
print('=' * 50)

# Check GPU
if not torch.cuda.is_available():
    print('ERROR: No GPU detected.')
    print('This script must run on AMD Developer Cloud MI300X.')
    print('Locally use: python verify_phase1.py')
    sys.exit(1)

device_name = torch.cuda.get_device_name(0)
total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'Device: {device_name}')
print(f'Memory: {total_mem:.1f} GB')
print()

# Build agents
mobility = MobilityAgent()
mobility.build_sample_network()
graph = mobility.to_adjacency_dict()

phylo = PhylogeneticAgent()
profile = phylo.build_pathogen_profile('covid')

sim = GPUSimulationAgent()

# CPU baseline — single simulation extrapolated
print('Running CPU baseline (1 simulation, extrapolating to 10,000)...')
from agents.simulation_agent import SimulationAgent
cpu_sim = SimulationAgent(mobility_graph=graph)
cpu_sim.initialize_outbreak('Wuhan')
start = time.time()
cpu_sim.run(days=180)
single_cpu_time = time.time() - start
cpu_extrapolated = single_cpu_time * 10000
print(f'Single CPU sim: {single_cpu_time:.3f}s')
print(f'Extrapolated 10,000 sims: {cpu_extrapolated/3600:.2f} hours')
print()

# GPU benchmark — 10,000 parallel simulations
print('Running AMD MI300X benchmark (10,000 parallel simulations)...')
result = sim.run_parallel(
    pathogen_profile=profile,
    mobility_graph=graph,
    n_simulations=10000,
    days=180
)

gpu_time = result['time_seconds']
speedup = cpu_extrapolated / gpu_time
mem_used = torch.cuda.max_memory_allocated() / 1e9

# Print benchmark table
output = f'''
============================================
CHRONOS AMD MI300X BENCHMARK RESULTS
============================================
Task: 10,000 parallel SEIR epidemic simulations
Days per simulation: 180
Cities in mobility network: 20

CPU 32-core (extrapolated):  {cpu_extrapolated/3600:.2f} hours
AMD MI300X (actual):         {gpu_time:.1f} seconds
Speedup:                     {speedup:.0f}x

GPU Memory used:             {mem_used:.1f} GB / {total_mem:.0f} GB HBM3
Throughput:                  {10000/gpu_time:.0f} simulations/second

Mean deaths per simulation:  {result["mean_total_deaths"]:,.0f}
Std deviation:               {result["std_total_deaths"]:,.0f}
============================================
'''

print(output)

# Save to file
with open('benchmark_results.txt', 'w', encoding='utf-8') as f:
    f.write(output)

print('Results saved to benchmark_results.txt')
print('Copy these numbers into README.md benchmark table.')
