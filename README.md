# Quantum One-Axis Twisting Simulation

This project simulates the quantum dynamics of a multilevel atom (spin-J system) evolving under the one-axis twisting (OAT) Hamiltonian using QuTip.

## Physics Background

The **one-axis twisting Hamiltonian** is:

```
H = χ * J_z²
```

where:
- `J_z` is the collective spin operator along the z-axis
- `χ` is the nonlinear interaction strength

This Hamiltonian is important for:
- **Spin squeezing**: Reduces quantum noise below the standard quantum limit
- **Quantum metrology**: Enables precision measurements beyond classical limits
- **Entanglement generation**: Creates multipartite entangled states
- **Quantum information processing**: Used in quantum sensing and computing

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Simulation

Run the main simulation:

```bash
python quantum_oat_simulation.py
```

This will:
1. Initialize a spin-J system (default: j=10)
2. Prepare a coherent spin state along the x-axis
3. Evolve the system under the OAT Hamiltonian
4. Calculate the squeezing parameter over time
5. Generate comprehensive visualization plots
6. Save results as a PNG file

### Example Scripts

Explore various scenarios with the examples:

```bash
python examples.py
```

Available examples:
1. **Basic simulation**: Standard OAT evolution
2. **Squeezing vs. spin size**: Compare different j values
3. **Different initial states**: Various coherent state orientations
4. **Optimal squeezing time**: Find maximum squeezing
5. **Phase space dynamics**: Detailed trajectory visualization

## Customization

You can modify the simulation parameters in the `main()` function:

```python
j = 10.0          # Spin quantum number (j = N/2 for N spins)
chi = 1.0         # OAT interaction strength
t_max = 3.0       # Maximum evolution time (in units of 1/χ)
n_points = 200    # Number of time points
```

## Output

The simulation produces:
- **Spin expectation values**: ⟨Jx⟩, ⟨Jy⟩, ⟨Jz⟩ over time
- **Spin variances**: Var(Jx), Var(Jy), Var(Jz) over time
- **Squeezing parameter**: ξ² and squeezing in dB
- **Phase space trajectory**: Evolution in the Jx-Jy plane
- **Optimal squeezing time**: When maximum squeezing occurs

## Understanding the Results

- **ξ² < 1**: System exhibits spin squeezing (quantum correlations)
- **ξ² = 1**: Standard quantum limit (SQL)
- **Negative dB**: Squeezing below SQL (better than classical)
- **Optimal time**: When squeezing is maximized (typically at χt ≈ 0.3-0.5)

## Advanced Usage

For parameter studies or custom initial states, use the `OneAxisTwistingSimulation` class directly:

```python
from quantum_oat_simulation import OneAxisTwistingSimulation

# Initialize
sim = OneAxisTwistingSimulation(j=20, chi=0.5)

# Custom initial state
psi0 = sim.prepare_coherent_spin_state(theta=np.pi/4, phi=np.pi/6)

# Evolve
result, times = sim.time_evolution(psi0, t_max=5.0, n_points=300)
```

## References

- Kitagawa, M., & Ueda, M. (1993). "Squeezed spin states." Physical Review A, 47(5), 5138.
- Ma, J., Wang, X., Sun, C. P., & Nori, F. (2011). "Quantum spin squeezing." Physics Reports, 509(2-3), 89-165.

## License

This code is provided for educational and research purposes.
