"""Small geometric input demonstrating the method API; no recorded results."""
import numpy as np
from hrac_sg.risk import select_neighbors, encode, barrier

subject = np.array([0, 0, 4.8, 1.9, 0, 10, 0])
neighbors = np.array([[14, 0, 4.8, 1.9, 0, 6, 0],
                      [0, 5, 4.5, 1.8, 0, 10, 0]])
observation, risk = select_neighbors(subject, neighbors)
print({"risk": risk, "h": float(barrier(risk)), "encoded_shape": encode(observation).shape})
