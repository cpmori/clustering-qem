from qiskit import QuantumCircuit, transpile, assemble
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import numpy as np
import warnings

def generate_quantum_experiment(num_qubits, num_solutions, circuit_length, noise_amplitude):
        """
    Generates a quantum circuit and simulates outputs with and without noise.

    Parameters:
    num_qubits (int): Number of qubits.
    num_solutions (int): Number of marked solutions.
    circuit_length (int): Length of the random circuit applied.
    noise_amplitude (float): Amplitude of noise (0 means no noise, 1 is full depolarization).

    Returns:
    dict: A dictionary with 'ideal' and 'noisy' output probabilities.
    """
    qc = QuantumCircuit(num_qubits)
    qc.h(range(num_qubits))

    solution_states = np.random.choice(2**num_qubits, num_solutions, replace=False)
    
    for state in solution_states:
        binary_state = format(state, f'0{num_qubits}b')
        for i, bit in enumerate(binary_state):
            if bit == '0':
                qc.x(i)
        qc.h(num_qubits - 1)
        qc.mcx(list(range(num_qubits - 1)), num_qubits - 1) 
        qc.h(num_qubits - 1)
        for i, bit in enumerate(binary_state):
            if bit == '0':
                qc.x(i)

    np.random.seed(42)
    random_circuit = QuantumCircuit(num_qubits)
    for _ in range(circuit_length // 2):
        qubit = np.random.randint(0, num_qubits)
        gate = np.random.choice(['h', 'x', 'y', 'z', 's', 't'])
        getattr(random_circuit, gate)(qubit)
    
    qc.compose(random_circuit, inplace=True)
    qc.compose(random_circuit.inverse(), inplace=True)
    qc.measure_all()

    simulator = AerSimulator()
    transpiled_qc = transpile(qc, simulator)
    result_ideal = simulator.run(transpiled_qc, shots=1000).result()
    counts_ideal = result_ideal.get_counts()

    noise_model = NoiseModel()

    # Suppress duplicate warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 1), ['u1', 'u2', 'u3'])
        noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 2), ['cx'])  # Fix for 2-qubit gates

    noisy_simulator = AerSimulator(noise_model=noise_model)
    transpiled_noisy_qc = transpile(qc, noisy_simulator)
    result_noisy = noisy_simulator.run(transpiled_noisy_qc, shots=1000).result()
    counts_noisy = result_noisy.get_counts()

    return {'ideal': counts_ideal, 'noisy': counts_noisy}

# Example usage
output = generate_quantum_experiment(num_qubits=3, num_solutions=2, circuit_length=10, noise_amplitude=0.05)
print(output)

# def generate_quantum_experiment(num_qubits, num_solutions, circuit_length, noise_amplitude):
#     qc = QuantumCircuit(num_qubits)
#     qc.h(range(num_qubits))

#     solution_states = np.random.choice(2**num_qubits, num_solutions, replace=False)
    
#     for state in solution_states:
#         binary_state = format(state, f'0{num_qubits}b')
#         for i, bit in enumerate(binary_state):
#             if bit == '0':
#                 qc.x(i)
#         qc.h(num_qubits - 1)
#         qc.mcx(list(range(num_qubits - 1)), num_qubits - 1) 
#         qc.h(num_qubits - 1)
#         for i, bit in enumerate(binary_state):
#             if bit == '0':
#                 qc.x(i)

#     np.random.seed(42)
#     random_circuit = QuantumCircuit(num_qubits)
#     for _ in range(circuit_length // 2):
#         qubit = np.random.randint(0, num_qubits)
#         gate = np.random.choice(['h', 'x', 'y', 'z', 's', 't'])
#         getattr(random_circuit, gate)(qubit)
    
#     qc.compose(random_circuit, inplace=True)
#     qc.compose(random_circuit.inverse(), inplace=True)
#     qc.measure_all()

#     simulator = AerSimulator()
#     transpiled_qc = transpile(qc, simulator)
#     result_ideal = simulator.run(transpiled_qc, shots=1000).result()
#     counts_ideal = result_ideal.get_counts()

#     noise_model = NoiseModel()
#     for i in range(num_qubits):
#         noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 1), ['u1', 'u2', 'u3'])
#         noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 2), ['cx'])
    
#     noisy_simulator = AerSimulator(noise_model=noise_model)
#     transpiled_noisy_qc = transpile(qc, noisy_simulator)
#     result_noisy = noisy_simulator.run(transpiled_noisy_qc, shots=1000).result()
#     counts_noisy = result_noisy.get_counts()

#     return {'ideal': counts_ideal, 'noisy': counts_noisy}

# # Example usage
# output = generate_quantum_experiment(num_qubits=3, num_solutions=2, circuit_length=10, noise_amplitude=0.05)
# print(output)