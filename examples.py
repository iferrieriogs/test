"""
Example scripts demonstrating various uses of the one-axis twisting simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
from quantum_oat_simulation import OneAxisTwistingSimulation


def example_1_basic_simulation():
    """
    Example 1: Basic simulation with default parameters.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic One-Axis Twisting Simulation")
    print("="*70)

    sim = OneAxisTwistingSimulation(j=10, chi=1.0)
    psi0 = sim.prepare_coherent_spin_state(theta=np.pi/2, phi=0)
    result, times = sim.time_evolution(psi0, t_max=3.0, n_points=200)
    xi_sq, var_Jx, var_Jy, var_Jz = sim.calculate_squeezing(result)
    sim.plot_results(times, result, xi_sq, var_Jx, var_Jy, var_Jz)


def example_2_parameter_scan():
    """
    Example 2: Scan different spin sizes to see how squeezing scales.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Squeezing vs. Spin Size")
    print("="*70)

    j_values = [5, 10, 20, 40]
    chi = 1.0
    t_max = 2.0
    n_points = 150

    plt.figure(figsize=(12, 8))

    for idx, j in enumerate(j_values):
        print(f"\nSimulating j = {j}...")

        sim = OneAxisTwistingSimulation(j=j, chi=chi)
        psi0 = sim.prepare_coherent_spin_state(theta=np.pi/2, phi=0)
        result, times = sim.time_evolution(psi0, t_max, n_points)
        xi_sq, _, _, _ = sim.calculate_squeezing(result)

        # Convert to dB
        xi_db = 10 * np.log10(xi_sq)

        # Plot
        plt.subplot(2, 2, idx + 1)
        plt.plot(times, xi_db, linewidth=2.5, color=f'C{idx}')
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='SQL')
        plt.xlabel('Time (χt)', fontsize=11)
        plt.ylabel('Squeezing (dB)', fontsize=11)
        plt.title(f'j = {j}', fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Find and mark minimum
        min_idx = np.argmin(xi_sq)
        min_db = xi_db[min_idx]
        min_time = times[min_idx]
        plt.plot(min_time, min_db, 'ro', markersize=8)
        plt.text(min_time, min_db - 1, f'{min_db:.2f} dB',
                ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('squeezing_vs_spin_size.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as: squeezing_vs_spin_size.png")
    plt.show()


def example_3_different_initial_states():
    """
    Example 3: Compare evolution from different initial coherent states.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Different Initial States")
    print("="*70)

    j = 15
    chi = 1.0
    t_max = 2.5
    n_points = 200

    # Different initial orientations
    initial_states = [
        (np.pi/2, 0, "x-axis"),           # Along +x
        (np.pi/2, np.pi/2, "y-axis"),     # Along +y
        (np.pi/4, 0, "x-z plane"),        # Between x and z
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (theta, phi, label) in enumerate(initial_states):
        print(f"\nSimulating initial state: {label}")

        sim = OneAxisTwistingSimulation(j=j, chi=chi)
        psi0 = sim.prepare_coherent_spin_state(theta=theta, phi=phi)
        result, times = sim.time_evolution(psi0, t_max, n_points)
        xi_sq, _, _, _ = sim.calculate_squeezing(result)

        xi_db = 10 * np.log10(xi_sq)

        axes[idx].plot(times, xi_db, linewidth=2.5)
        axes[idx].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[idx].set_xlabel('Time (χt)', fontsize=11)
        axes[idx].set_ylabel('Squeezing (dB)', fontsize=11)
        axes[idx].set_title(f'Initial: {label}', fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)

        min_db = np.min(xi_db)
        axes[idx].text(0.5, 0.95, f'Min: {min_db:.2f} dB',
                      transform=axes[idx].transAxes,
                      ha='center', va='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('different_initial_states.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as: different_initial_states.png")
    plt.show()


def example_4_optimal_time():
    """
    Example 4: Find optimal evolution time for maximum squeezing.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Optimal Squeezing Time")
    print("="*70)

    j = 20
    chi = 1.0
    t_max = 5.0
    n_points = 500

    sim = OneAxisTwistingSimulation(j=j, chi=chi)
    psi0 = sim.prepare_coherent_spin_state(theta=np.pi/2, phi=0)
    result, times = sim.time_evolution(psi0, t_max, n_points)
    xi_sq, var_Jx, var_Jy, var_Jz = sim.calculate_squeezing(result)

    # Find optimal time
    min_idx = np.argmin(xi_sq)
    optimal_time = times[min_idx]
    min_squeezing = xi_sq[min_idx]
    min_db = 10 * np.log10(min_squeezing)

    print(f"\nResults for j = {j}:")
    print(f"  Optimal time: t_opt = {optimal_time:.4f} (in units of 1/χ)")
    print(f"  Minimum ξ²: {min_squeezing:.6f}")
    print(f"  Maximum squeezing: {min_db:.2f} dB")
    print(f"  Theoretical scaling: ξ² ∝ 1/N = 1/{2*j} = {1/(2*j):.6f}")

    # Plot with optimal time marked
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Squeezing vs time
    ax1.plot(times, 10*np.log10(xi_sq), 'b-', linewidth=2.5)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='SQL')
    ax1.axvline(x=optimal_time, color='r', linestyle='--', alpha=0.7,
               label=f'Optimal time = {optimal_time:.3f}')
    ax1.plot(optimal_time, min_db, 'ro', markersize=12, zorder=5)
    ax1.set_xlabel('Time (χt)', fontsize=12)
    ax1.set_ylabel('Squeezing (dB)', fontsize=12)
    ax1.set_title('Finding Optimal Squeezing Time', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Variances
    ax2.plot(times, var_Jx, 'b-', label='Var(J_x)', linewidth=2)
    ax2.plot(times, var_Jy, 'r-', label='Var(J_y)', linewidth=2)
    ax2.axvline(x=optimal_time, color='gray', linestyle='--', alpha=0.7)
    ax2.set_xlabel('Time (χt)', fontsize=12)
    ax2.set_ylabel('Variance', fontsize=12)
    ax2.set_title('Variance Evolution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('optimal_squeezing_time.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as: optimal_squeezing_time.png")
    plt.show()


def example_5_phase_space():
    """
    Example 5: Visualize phase space dynamics in detail.
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: Phase Space Dynamics")
    print("="*70)

    j = 12
    chi = 1.0
    t_max = 4.0
    n_points = 400

    sim = OneAxisTwistingSimulation(j=j, chi=chi)
    psi0 = sim.prepare_coherent_spin_state(theta=np.pi/2, phi=0)
    result, times = sim.time_evolution(psi0, t_max, n_points)

    Jx = result.expect[0]
    Jy = result.expect[1]
    Jz = result.expect[2]

    # Create 3D plot
    fig = plt.figure(figsize=(16, 6))

    # 2D projections
    ax1 = plt.subplot(131)
    scatter1 = ax1.scatter(Jx, Jy, c=times, cmap='plasma', s=20, alpha=0.7)
    ax1.plot(Jx[0], Jy[0], 'go', markersize=12, label='Start', zorder=5)
    ax1.plot(Jx[-1], Jy[-1], 'r*', markersize=15, label='End', zorder=5)
    ax1.set_xlabel('⟨J_x⟩', fontsize=12)
    ax1.set_ylabel('⟨J_y⟩', fontsize=12)
    ax1.set_title('J_x - J_y Plane', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    plt.colorbar(scatter1, ax=ax1, label='Time')

    ax2 = plt.subplot(132)
    scatter2 = ax2.scatter(Jx, Jz, c=times, cmap='plasma', s=20, alpha=0.7)
    ax2.plot(Jx[0], Jz[0], 'go', markersize=12, label='Start', zorder=5)
    ax2.plot(Jx[-1], Jz[-1], 'r*', markersize=15, label='End', zorder=5)
    ax2.set_xlabel('⟨J_x⟩', fontsize=12)
    ax2.set_ylabel('⟨J_z⟩', fontsize=12)
    ax2.set_title('J_x - J_z Plane', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=ax2, label='Time')

    ax3 = plt.subplot(133)
    scatter3 = ax3.scatter(Jy, Jz, c=times, cmap='plasma', s=20, alpha=0.7)
    ax3.plot(Jy[0], Jz[0], 'go', markersize=12, label='Start', zorder=5)
    ax3.plot(Jy[-1], Jz[-1], 'r*', markersize=15, label='End', zorder=5)
    ax3.set_xlabel('⟨J_y⟩', fontsize=12)
    ax3.set_ylabel('⟨J_z⟩', fontsize=12)
    ax3.set_title('J_y - J_z Plane', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=ax3, label='Time')

    plt.tight_layout()
    plt.savefig('phase_space_projections.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as: phase_space_projections.png")
    plt.show()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ONE-AXIS TWISTING: EXAMPLE SIMULATIONS")
    print("="*70)
    print("\nChoose an example to run:")
    print("  1. Basic simulation")
    print("  2. Squeezing vs. spin size")
    print("  3. Different initial states")
    print("  4. Optimal squeezing time")
    print("  5. Phase space dynamics")
    print("  6. Run all examples")

    choice = input("\nEnter choice (1-6): ")

    if choice == "1":
        example_1_basic_simulation()
    elif choice == "2":
        example_2_parameter_scan()
    elif choice == "3":
        example_3_different_initial_states()
    elif choice == "4":
        example_4_optimal_time()
    elif choice == "5":
        example_5_phase_space()
    elif choice == "6":
        print("\nRunning all examples...")
        example_1_basic_simulation()
        example_2_parameter_scan()
        example_3_different_initial_states()
        example_4_optimal_time()
        example_5_phase_space()
    else:
        print("Invalid choice. Running basic simulation...")
        example_1_basic_simulation()

    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETED")
    print("="*70)
