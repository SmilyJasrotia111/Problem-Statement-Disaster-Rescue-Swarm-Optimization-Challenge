# Disaster-Rescue Swarm Optimization Challenge

This project simulates UAV deployment for disaster-rescue zone coverage using swarm and evolutionary optimization techniques.

The main script, `ACO.py`, compares two hybrid approaches:

- **PSO + ACO**: Particle Swarm Optimization assigns rescue zones to UAVs, then Ant Colony Optimization finds an efficient route for each UAV.
- **GA + ACO**: A Genetic Algorithm assigns rescue zones to UAVs, then Ant Colony Optimization optimizes each UAV route.

The simulation generates random rescue zones with priorities, assigns those zones across multiple UAVs, optimizes travel paths, prints the resulting assignments, and visualizes the routes.

## Project Structure

```text
.
|-- ACO.py
|-- ACO_for_path/
`-- README.md
```

## Requirements

Install the required Python packages:

```bash
pip install numpy matplotlib
```

The code was written as a standalone Python script and does not require any external dataset.

## How to Run

From the project folder, run:

```bash
python ACO.py
```

The script will:

1. Generate random UAV starting positions.
2. Generate random rescue zone positions and priorities.
3. Assign zones using PSO.
4. Optimize UAV routes using ACO.
5. Assign zones using GA.
6. Optimize UAV routes using ACO again.
7. Display route visualizations and a score comparison chart.

## Output

The terminal output includes:

- Swarm performance score for the PSO + ACO approach.
- Zone assignments and optimized path for each UAV.
- Swarm performance score for the GA + ACO approach.
- Zone assignments and optimized path for each UAV.

The visual output includes:

- Optimized UAV deployment map for PSO + ACO.
- Optimized UAV deployment map for GA + ACO.
- Bar chart comparing both swarm performance scores.

## Main Parameters

You can tune the simulation by editing these values in `ACO.py`:

```python
n_uavs = 20
n_zones = 50
n_pso_particles = 30
pso_iters = 60
aco_iters = 60
pop_size = 40
ga_generations = 60
```

Useful changes:

- Increase `n_uavs` to simulate a larger rescue fleet.
- Increase `n_zones` to simulate a larger disaster area.
- Increase `pso_iters`, `ga_generations`, or `aco_iters` for better optimization quality.
- Adjust `np.random.seed(42)` to generate a different scenario.

## Method Overview

### Zone Assignment

The assignment stage decides which UAV should visit each rescue zone.

- **PSO assignment** treats each particle as a complete zone-to-UAV assignment.
- **GA assignment** evolves a population of assignments using selection, crossover, and mutation.

Both methods use a fitness function that rewards covering high-priority zones while penalizing unbalanced UAV workloads.

### Route Optimization

After zone assignment, ACO is applied separately to each UAV.

Each UAV receives a list of assigned zones, then ACO searches for a short route from that UAV's starting position through its assigned zones.

## Notes

- Zone positions, UAV positions, and priorities are randomly generated.
- The score is calculated as:

```python
total_priority / (1 + total_length)
```

- Higher scores indicate better priority coverage with shorter total travel distance.
- The current implementation is intended for simulation and experimentation, not real-world UAV control.
