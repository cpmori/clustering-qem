from qiskit import QuantumCircuit, transpile, assemble
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import numpy as np
import warnings
from qiskit.circuit.random import random_circuit
from qiskit_ibm_runtime import QiskitRuntimeService
 

def generate_quantum_experiment(num_qubits, num_solutions, circuit_length, use_machine = True, noise_amplitude=0.05):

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

    # np.random.seed(42)
    # random_circuit = QuantumCircuit(num_qubits)
    # # for _ in range(circuit_length // 2):
    #     qubit = np.random.randint(0, num_qubits)
    #     gate = np.random.choice(['h', 'x', 'y', 'z', 's', 't'])
    #     getattr(random_circuit, gate)(qubit)

    rand_depth = int(circuit_length/2)
                
    rand_qc = random_circuit(num_qubits, rand_depth, measure=True)
    rand_qc.remove_final_measurements()
    inv_rand_qc = rand_qc.inverse()
    qc.compose(rand_qc, inplace=True)
    qc.compose(inv_rand_qc, inplace=True)
    qc.measure_all()

    simulator = AerSimulator()
    transpiled_qc = transpile(qc, simulator)
    result_ideal = simulator.run(transpiled_qc, shots=1000).result()
    counts_ideal = result_ideal.get_counts()

    if (use_machine == False):
        
        noise_model = NoiseModel()

        # Suppress duplicate warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 1), ['u1', 'u2', 'u3'])
            noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_amplitude, 2), ['cx'])  # Fix for 2-qubit gates
    else: 
        service = QiskitRuntimeService()
        backend = service.backend("ibm_brisbane")
        noise_model = NoiseModel.from_backend(backend)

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