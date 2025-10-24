"""
Quantum Dynamics Simulation: One-Axis Twisting Hamiltonian
===========================================================

This code simulates the quantum dynamics of a multilevel atom (spin-J system)
evolving under the one-axis twisting (OAT) Hamiltonian.

The one-axis twisting Hamiltonian is:
    H = χ * J_z^2

where:
    - J_z is the collective spin operator along the z-axis
    - χ is the nonlinear interaction strength

This Hamiltonian generates spin squeezing and is important for:
    - Quantum metrology
    - Entanglement generation
    - Beyond-classical precision measurements
"""

import numpy as np
import matplotlib.pyplot as plt
from qutip import *
import time as time_module

# Set matplotlib style for better plots
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')


class OneAxisTwistingSimulation:
    """
    Class to simulate one-axis twisting dynamics for a spin-J system.
    """

    def __init__(self, j, chi=1.0):
        """
        Initialize the one-axis twisting simulation.

        Parameters:
        -----------
        j : float
            Spin quantum number (j = N/2 for N spins)
        chi : float
            One-axis twisting strength (interaction parameter)
        """
        self.j = j
        self.chi = chi
        self.dim = int(2 * j + 1)  # Hilbert space dimension

        # Create spin operators
        self.Jx = jmat(j, 'x')
        self.Jy = jmat(j, 'y')
        self.Jz = jmat(j, 'z')

        # One-axis twisting Hamiltonian: H = χ * J_z^2
        self.H = self.chi * (self.Jz * self.Jz)

        print(f"Initialized spin-{j} system")
        print(f"Hilbert space dimension: {self.dim}")
        print(f"OAT parameter χ: {self.chi}")

    def prepare_coherent_spin_state(self, theta=np.pi/2, phi=0):
        """
        Prepare a spin coherent state pointing in direction (theta, phi).

        For theta=π/2, phi=0: state points along +x direction

        Parameters:
        -----------
        theta : float
            Polar angle
        phi : float
            Azimuthal angle

        Returns:
        --------
        psi0 : Qobj
            Initial coherent spin state
        """
        # Create spin coherent state |j, -j⟩ (all spins down)
        psi_down = basis(self.dim, self.dim - 1)

        # Rotation operator to create coherent state
        # R = exp(-i*theta*J_y) * exp(-i*phi*J_z)
        R = (-1j * theta * self.Jy).expm() * (-1j * phi * self.Jz).expm()

        psi0 = R * psi_down

        return psi0

    def time_evolution(self, psi0, t_max, n_points=100):
        """
        Evolve the initial state under the OAT Hamiltonian.

        Parameters:
        -----------
        psi0 : Qobj
            Initial quantum state
        t_max : float
            Maximum evolution time
        n_points : int
            Number of time points

        Returns:
        --------
        result : Result
            QuTip solver result containing states and expectation values
        """
        # Time array
        times = np.linspace(0, t_max, n_points)

        # Expectation value operators
        e_ops = [self.Jx, self.Jy, self.Jz,
                 self.Jx**2, self.Jy**2, self.Jz**2]

        print(f"\nSolving time evolution...")
        print(f"Time range: [0, {t_max}]")
        print(f"Number of time points: {n_points}")

        start_time = time_module.time()

        # Solve Schrödinger equation
        result = sesolve(self.H, psi0, times, e_ops=e_ops)

        elapsed = time_module.time() - start_time
        print(f"Evolution completed in {elapsed:.3f} seconds")

        return result, times

    def calculate_squeezing(self, result):
        """
        Calculate spin squeezing parameter from evolution results.

        Squeezing parameter: ξ² = N * (ΔJ_⊥)²_min / |⟨J⟩|²

        Parameters:
        -----------
        result : Result
            QuTip evolution result

        Returns:
        --------
        xi_sq : array
            Squeezing parameter as function of time
        """
        # Extract expectation values
        Jx_avg = result.expect[0]
        Jy_avg = result.expect[1]
        Jz_avg = result.expect[2]
        Jx2_avg = result.expect[3]
        Jy2_avg = result.expect[4]
        Jz2_avg = result.expect[5]

        # Variances
        var_Jx = Jx2_avg - Jx_avg**2
        var_Jy = Jy2_avg - Jy_avg**2
        var_Jz = Jz2_avg - Jz_avg**2

        # Mean spin length
        J_avg = np.sqrt(Jx_avg**2 + Jy_avg**2 + Jz_avg**2)

        # Minimum transverse variance (squeezing direction)
        var_min = np.minimum(var_Jx, var_Jy)

        # Squeezing parameter (normalized)
        N = 2 * self.j  # Number of spins
        xi_sq = N * var_min / J_avg**2

        return xi_sq, var_Jx, var_Jy, var_Jz

    def plot_results(self, times, result, xi_sq, var_Jx, var_Jy, var_Jz):
        """
        Create comprehensive visualization of the simulation results.

        Parameters:
        -----------
        times : array
            Time points
        result : Result
            QuTip evolution result
        xi_sq : array
            Squeezing parameter
        var_Jx, var_Jy, var_Jz : arrays
            Spin variances
        """
        fig = plt.figure(figsize=(15, 10))

        # 1. Expectation values of spin components
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(times, result.expect[0], 'b-', label='⟨J_x⟩', linewidth=2)
        ax1.plot(times, result.expect[1], 'r-', label='⟨J_y⟩', linewidth=2)
        ax1.plot(times, result.expect[2], 'g-', label='⟨J_z⟩', linewidth=2)
        ax1.set_xlabel('Time (χt)', fontsize=12)
        ax1.set_ylabel('Expectation Value', fontsize=12)
        ax1.set_title('Spin Component Expectation Values', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        # 2. Spin variances
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(times, var_Jx, 'b-', label='Var(J_x)', linewidth=2)
        ax2.plot(times, var_Jy, 'r-', label='Var(J_y)', linewidth=2)
        ax2.plot(times, var_Jz, 'g-', label='Var(J_z)', linewidth=2)
        ax2.axhline(y=self.j/2, color='k', linestyle='--', alpha=0.5, label='SQL')
        ax2.set_xlabel('Time (χt)', fontsize=12)
        ax2.set_ylabel('Variance', fontsize=12)
        ax2.set_title('Spin Variances', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)

        # 3. Squeezing parameter
        ax3 = plt.subplot(2, 3, 3)
        ax3.plot(times, xi_sq, 'purple', linewidth=2.5)
        ax3.axhline(y=1, color='k', linestyle='--', alpha=0.5, label='SQL (ξ²=1)')
        ax3.set_xlabel('Time (χt)', fontsize=12)
        ax3.set_ylabel('ξ²', fontsize=12)
        ax3.set_title('Squeezing Parameter', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)

        # Find minimum squeezing
        min_xi_idx = np.argmin(xi_sq)
        min_xi = xi_sq[min_xi_idx]
        min_time = times[min_xi_idx]
        ax3.plot(min_time, min_xi, 'ro', markersize=10,
                label=f'Min: ξ²={min_xi:.3f} at t={min_time:.3f}')
        ax3.legend(fontsize=10)

        # 4. Squeezing in dB
        ax4 = plt.subplot(2, 3, 4)
        xi_db = 10 * np.log10(xi_sq)
        ax4.plot(times, xi_db, 'purple', linewidth=2.5)
        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='SQL (0 dB)')
        ax4.set_xlabel('Time (χt)', fontsize=12)
        ax4.set_ylabel('Squeezing (dB)', fontsize=12)
        ax4.set_title('Squeezing in Decibels', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3)

        min_db = xi_db[min_xi_idx]
        ax4.plot(min_time, min_db, 'ro', markersize=10,
                label=f'Max squeezing: {min_db:.2f} dB')
        ax4.legend(fontsize=10)

        # 5. Phase space trajectory (Jx-Jy plane)
        ax5 = plt.subplot(2, 3, 5)
        Jx = result.expect[0]
        Jy = result.expect[1]
        scatter = ax5.scatter(Jx, Jy, c=times, cmap='viridis', s=30, alpha=0.6)
        ax5.plot(Jx[0], Jy[0], 'go', markersize=12, label='Initial', zorder=5)
        ax5.plot(Jx[-1], Jy[-1], 'r*', markersize=15, label='Final', zorder=5)
        ax5.set_xlabel('⟨J_x⟩', fontsize=12)
        ax5.set_ylabel('⟨J_y⟩', fontsize=12)
        ax5.set_title('Phase Space Trajectory (J_x-J_y)', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=11)
        ax5.grid(True, alpha=0.3)
        ax5.axis('equal')
        plt.colorbar(scatter, ax=ax5, label='Time')

        # 6. Total spin and its fluctuations
        ax6 = plt.subplot(2, 3, 6)
        J_total = np.sqrt(result.expect[0]**2 + result.expect[1]**2 + result.expect[2]**2)
        ax6.plot(times, J_total, 'b-', linewidth=2, label='|⟨J⟩|')
        ax6.axhline(y=self.j, color='r', linestyle='--', alpha=0.5, label=f'j={self.j}')
        ax6.set_xlabel('Time (χt)', fontsize=12)
        ax6.set_ylabel('Total Spin', fontsize=12)
        ax6.set_title('Mean Spin Length', fontsize=14, fontweight='bold')
        ax6.legend(fontsize=11)
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save figure
        filename = f'oat_simulation_j{self.j}_chi{self.chi}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved as: {filename}")

        plt.show()

        return fig


def main():
    """
    Main simulation routine.
    """
    print("="*70)
    print("ONE-AXIS TWISTING HAMILTONIAN SIMULATION")
    print("="*70)

    # Simulation parameters
    j = 10.0          # Spin quantum number (j = N/2 for N spins)
    chi = 1.0         # OAT interaction strength
    t_max = 3.0       # Maximum evolution time (in units of 1/χ)
    n_points = 200    # Number of time points

    # Initialize simulation
    sim = OneAxisTwistingSimulation(j=j, chi=chi)

    # Prepare initial state (coherent spin state along x-axis)
    print("\nPreparing initial state...")
    psi0 = sim.prepare_coherent_spin_state(theta=np.pi/2, phi=0)

    # Verify initial state
    Jx_initial = expect(sim.Jx, psi0)
    Jy_initial = expect(sim.Jy, psi0)
    Jz_initial = expect(sim.Jz, psi0)
    print(f"Initial state: ⟨J_x⟩={Jx_initial:.3f}, ⟨J_y⟩={Jy_initial:.3f}, ⟨J_z⟩={Jz_initial:.3f}")

    # Time evolution
    result, times = sim.time_evolution(psi0, t_max, n_points)

    # Calculate squeezing
    print("\nCalculating squeezing parameter...")
    xi_sq, var_Jx, var_Jy, var_Jz = sim.calculate_squeezing(result)

    # Find optimal squeezing
    min_xi_idx = np.argmin(xi_sq)
    min_xi = xi_sq[min_xi_idx]
    optimal_time = times[min_xi_idx]
    squeezing_db = 10 * np.log10(min_xi)

    print(f"\nSqueezing Results:")
    print(f"  Minimum ξ² = {min_xi:.4f}")
    print(f"  Maximum squeezing = {squeezing_db:.2f} dB")
    print(f"  Optimal time = {optimal_time:.4f} (in units of 1/χ)")

    # Plot results
    print("\nGenerating plots...")
    sim.plot_results(times, result, xi_sq, var_Jx, var_Jy, var_Jz)

    print("\n" + "="*70)
    print("SIMULATION COMPLETE")
    print("="*70)

    return sim, result, times, xi_sq


if __name__ == "__main__":
    # Run simulation
    sim, result, times, xi_sq = main()

    # Additional analysis or parameter studies can be added here
    print("\nYou can now explore the results:")
    print("  - sim: OneAxisTwistingSimulation object")
    print("  - result: QuTip evolution result")
    print("  - times: time array")
    print("  - xi_sq: squeezing parameter")
