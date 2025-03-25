#!/usr/bin/env python
# coding: utf-8


import numpy as np
import pandas as pd
import random
import warnings
import matplotlib.pyplot as plt

import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.circuit.random import random_circuit
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.visualization import plot_histogram


# #### **Noisy quantum circuit simulation and data formatting**


def generate_noisy_quantum_circuit(n, K, depth, shots=1000, use_machine=True, depolarizing_amplitude=0.05):

    # Generate state vector with  random basis states
    basis_states = random.sample(range(2**n), K)
    state_vector = np.zeros(2**n)
    for state in basis_states:
        state_vector[state] = 1 / np.sqrt(K) # Equal amplitude for selected states

    # Generate quantum circuit that outputs desired states
    qc = QuantumCircuit(n,n)
    qc.initialize(state_vector, range(n)) # Use Qiskit's initialize function to prepare the desired state

    # Add random circuit and its inverse to introduce noise
    random_qc = random_circuit(num_qubits=n, depth=depth//2, max_operands=2, measure=False)
    qc.compose(random_qc, inplace=True)
    qc.compose(random_qc.inverse(), inplace=True)
    qc.measure(range(n), range(n))

    # Add noise model
    if use_machine:
        service = QiskitRuntimeService()
        backend = service.backend("ibm_brisbane")
        noise_model = NoiseModel.from_backend(backend)
    else:
        noise_model = NoiseModel()
        noise_model.add_all_qubit_quantum_error(depolarizing_error(depolarizing_amplitude, 1), ['u1', 'u2', 'u3', 'u'])
        noise_model.add_all_qubit_quantum_error(depolarizing_error(depolarizing_amplitude, 2), ['cx'])
    noisy_simulator = AerSimulator(noise_model=noise_model)
    qc_transpiled = transpile(qc, backend=backend, optimization_level=None)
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

def generate_data_store_csv(n, K, depth, iter=1, shots=1000, use_machine=True, folder=""):
    # Generate noisy quantum circuit
    qc, noisy_counts, basis_states = generate_noisy_quantum_circuit(n, K, depth, shots, use_machine)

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


# #### **Data Generation Loops**


np.random.seed(38)



import os 
folder="./data/noisy_circuit_data_chris_march25/"
os.makedirs(folder, exist_ok=True)  # Create directory if it does not exist

n_vals = [8]
K_vals = [2, 4, 6, 8]
depth_vals = [500, 600, 700, 800]

from tqdm import tqdm

total_runs = len(n_vals) * len(K_vals) * len(depth_vals) * 15

with tqdm(total=total_runs, desc="Generating data") as pbar:
    for n in n_vals:
        for K in K_vals:
            for depth in depth_vals:
                for i in range(15):
                    generate_data_store_csv(n, K, depth, iter=i, shots=10000, folder=folder)
                    pbar.update(1)




