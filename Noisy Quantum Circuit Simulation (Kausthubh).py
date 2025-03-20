import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from typing import Iterable, Optional
import time

import qiskit
from qiskit import QuantumCircuit, transpile, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.visualization import plot_histogram
from qiskit.circuit import Gate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.quantum_info import Operator, pauli_basis
from qiskit.circuit.library import ECRGate, RZGate, SXGate, XGate, IGate, Reset

backend = QiskitRuntimeService().backend("ibm_brisbane")

def random_circuit_custom(num_qubits, depth, max_operands=2, measure=False,
                   conditional=False, reset=False, seed=None):

    one_q_ops = [RZGate, SXGate, XGate, IGate]
    two_q_ops = [ECRGate]
    one_param = [RZGate]

    qr = QuantumRegister(num_qubits, 'q')
    qc = QuantumCircuit(num_qubits)

    if measure or conditional:
        cr = ClassicalRegister(num_qubits, 'c')
        qc.add_register(cr)

    if reset:
        one_q_ops += [Reset]

    if seed is None:
        seed = np.random.randint(0, np.iinfo(np.int32).max)
    rng = np.random.default_rng(seed)

    # apply arbitrary random operations at every depth
    for _ in range(depth):
        # choose either 1, 2, or 3 qubits for the operation
        remaining_qubits = list(range(num_qubits))
        while remaining_qubits:
            max_possible_operands = min(len(remaining_qubits), max_operands)
            num_operands = rng.choice(range(max_possible_operands)) + 1
            rng.shuffle(remaining_qubits)
            operands = remaining_qubits[:num_operands]
            remaining_qubits = [q for q in remaining_qubits if q not in operands]
            if num_operands == 1:
                operation = rng.choice(one_q_ops)
            elif num_operands == 2:
                operation = rng.choice(two_q_ops)
            if operation in one_param:
                num_angles = 1
            else:
                num_angles = 0
            angles = [rng.uniform(0, 2 * np.pi) for x in range(num_angles)]
            register_operands = [qr[i] for i in operands]
            op = operation(*angles)

            # with some low probability, condition on classical bit values
            if conditional and rng.choice(range(10)) == 0:
                value = rng.integers(0, np.power(2, num_qubits))
                op.condition = (cr, value)

            qc.append(op, register_operands)

    if measure:
        qc.measure(qr, cr)

    return qc

def generate_noisy_quantum_circuit(n, K, depth, backend, shots=1000):

    # Generate state vector with  random basis states
    basis_states = random.sample(range(2**n), K)
    state_vector = np.zeros(2**n)
    for state in basis_states:
        state_vector[state] = 1 / np.sqrt(K) # Equal amplitude for selected states

    # Generate quantum circuit that outputs desired states
    qc = QuantumCircuit(n,n)
    qc.initialize(state_vector, range(n)) # Use Qiskit's initialize function to prepare the desired state

    # Add random circuit and its inverse to introduce noise
    random_qc = random_circuit_custom(num_qubits=n, depth=depth//2, max_operands=2, measure=False)
    qc.compose(random_qc, inplace=True)
    qc.compose(random_qc.inverse(), inplace=True)
    qc.measure(range(n), range(n))

    # Add noise model
    noise_model = NoiseModel.from_backend(backend)
    noisy_simulator = AerSimulator(noise_model=noise_model)
    # qc_transpiled = transpile(qc, backend=backend, optimization_level=3)
    # qc_transpiled = transpile(qc, basis_gates=backend.basis_gates, optimization_level=3)
    qc_transpiled = qc
    noisy_counts = noisy_simulator.run(qc_transpiled, shots=shots).result().get_counts()
    
    return qc_transpiled, noisy_counts, basis_states

def noisy_circuit_output_parser(noisy_counts, basis_states):
    # Precompute the total number of rows and columns for the output array
    total_rows = sum(noisy_counts.values())
    num_columns = len(next(iter(noisy_counts)))

    # Create an array to store the results
    shots = np.zeros((total_rows, num_columns), dtype=int)

    # Iterate over the bitstrings and counts and store results
    current_index = 0
    for bitstring, count in noisy_counts.items():
        bit_vector = np.array([int(bit) for bit in bitstring], dtype=int)
        shots[current_index:current_index + count] = bit_vector
        current_index += count

    # Find the basis states that were measured
    basis_state_vectors = np.zeros((len(basis_states), num_columns), dtype=int)
    for i, basis_state in enumerate(basis_states):
        basis_state_vectors[i] = np.array([int(bit) for bit in format(basis_state, f"0{num_columns}b")], dtype=int)
    
    return shots, basis_state_vectors

def generate_data_store_csv(n, K, depth, backend, iter=1, shots=1000, folder=""):
    # Generate noisy quantum circuit
    qc, noisy_counts, basis_states = generate_noisy_quantum_circuit(n, K, depth, backend, shots)
    # qc, noisy_counts, basis_states = generate_noisy_quantum_circuit_twirling(n, K, depth, backend, shots, twirling_reps=10)

    ops = qc.count_ops()
    q1_gate_count = ops['rz'] + ops['sx'] + ops['x']
    q2_gate_count = ops['ecr']
    gate_count = pd.DataFrame({"1q_gate_count": [q1_gate_count], "2q_gate_count": [q2_gate_count]})
    gate_count.to_csv(folder+f"gate_count_n{n}_K{K}_depth{depth}_iter{iter}.csv", index=False)
    
    # Parse noisy circuit output
    shots, basis_state_vectors = noisy_circuit_output_parser(noisy_counts, basis_states)
    
    # Store data in CSV files
    np.savetxt(folder+f"shots_n{n}_K{K}_depth{depth}_iter{iter}.csv", shots, delimiter=",", fmt="%d")
    np.savetxt(folder+f"basis_states_n{n}_K{K}_depth{depth}_iter{iter}.csv", basis_state_vectors, delimiter=",", fmt="%d")
    
    return shots, basis_state_vectors


n_vals = [14]
K_vals = [4]
depth_vals = [700]

for n in n_vals:
    for K in K_vals:
        for depth in depth_vals:
            for i in range(5):
                start = time.time()
                generate_data_store_csv(n, K, depth, backend, iter=i, shots=10000, folder="data/noisy_circuit_data_kausthubh_march19/")
                # print('.', end='')
                end = time.time()
                print(f"n={n}, K={K}, depth={depth}, iter={i} took {end-start} seconds")
        print(f'K = {K} complete')
    print(f"n = {n} complete")
print("Phew, finally done!")
