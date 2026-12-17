"""Offline comparison methods for the shared MA-CSQA evaluation."""

from collections import Counter
import re

import numpy as np

from mas_role_detector import ADAM_LEARNING_RATE, TRAIN_BATCH_SIZE, sigmoid


def reasoning_counts(text):
    reasoning = re.split(r"<\s*ANSWER\s*>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    reasoning = re.sub(r"<\s*/?\s*REASON(?:ING)?\s*>", "", reasoning, flags=re.IGNORECASE)
    return Counter(re.findall(r"\w+", reasoning.casefold()))


def bow_cosine(first, second):
    numerator = sum(count * second.get(word, 0) for word, count in first.items())
    denominator = np.sqrt(sum(n * n for n in first.values()) * sum(n * n for n in second.values()))
    return float(numerator / denominator) if denominator else 0.0


def fj_beta_scores(rounds, adjacency):
    """Final-round FJ-beta score (Yamazaki et al., 2026, Eq. 1)."""
    counts = [[reasoning_counts(text) for text in snapshot] for snapshot in rounds]
    scores = []
    for agent, edges in enumerate(adjacency):
        neighbors = np.flatnonzero(edges)
        if not len(neighbors):
            scores.append(0.5)
            continue
        ratios = []
        for round_number, snapshot in enumerate(counts[1:], start=1):
            neighbor_counts = Counter()
            for neighbor in neighbors:
                neighbor_counts.update(counts[round_number - 1][neighbor])
            persistence = bow_cosine(snapshot[agent], counts[0][agent])
            conformity = bow_cosine(snapshot[agent], neighbor_counts)
            total = persistence + conformity
            ratios.append(persistence / total if total else 0.5)
        scores.append(float(np.mean(ratios)))
    return np.asarray(scores)


class GRUClassifier:
    """Single-layer GRU with terminal-state binary classification and Adam."""

    def __init__(self, width, seed, hidden=32):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.weights = [
            rng.normal(0, width ** -0.5, (width, 3 * hidden)).astype(np.float32),
            rng.normal(0, hidden ** -0.5, (hidden, 2 * hidden)).astype(np.float32),
            rng.normal(0, hidden ** -0.5, (hidden, hidden)).astype(np.float32),
            rng.normal(0, hidden ** -0.5, (hidden, 1)).astype(np.float32),
            np.zeros(3 * hidden, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        ]

    def forward(self, sequence):
        w_in, w_gates, w_candidate, w_out, b_in, b_out = self.weights
        state = np.zeros((len(sequence), self.hidden), dtype=np.float32)
        cache = []
        for inputs in sequence.transpose(1, 0, 2):
            projected = inputs @ w_in + b_in
            gates = sigmoid(projected[:, :2 * self.hidden] + state @ w_gates)
            update, reset = np.split(gates, 2, axis=1)
            candidate = np.tanh(projected[:, 2 * self.hidden:] + (reset * state) @ w_candidate)
            cache.append((inputs, state, update, reset, candidate))
            state = (1.0 - update) * state + update * candidate
        return state @ w_out + b_out, state, cache

    def predict(self, sequence):
        return sigmoid(self.forward(sequence)[0]).ravel()

    def gradients(self, sequence, targets, positive_weight):
        _, w_gates, w_candidate, w_out, _, _ = self.weights
        logits, state, cache = self.forward(sequence)
        class_weights = np.where(targets == 1, positive_weight, 1.0)
        delta = (sigmoid(logits) - targets) * class_weights / len(sequence)
        back = delta @ w_out.T
        g_in, g_gates, g_candidate, g_out, gb_in, gb_out = [np.zeros_like(w) for w in self.weights]
        g_out[:] = state.T @ delta
        gb_out[:] = delta.sum(axis=0)
        for inputs, previous, update, reset, candidate in reversed(cache):
            d_candidate = back * update * (1.0 - candidate ** 2)
            d_gated_state = d_candidate @ w_candidate.T
            d_update = back * (candidate - previous) * update * (1.0 - update)
            d_reset = d_gated_state * previous * reset * (1.0 - reset)
            d_gates = np.concatenate((d_update, d_reset), axis=1)
            d_in = np.concatenate((d_gates, d_candidate), axis=1)
            g_in += inputs.T @ d_in
            gb_in += d_in.sum(axis=0)
            g_gates += previous.T @ d_gates
            g_candidate += (reset * previous).T @ d_candidate
            back = back * (1.0 - update) + d_gates @ w_gates.T + d_gated_state * reset
        return g_in, g_gates, g_candidate, g_out, gb_in, gb_out

    def fit(self, sequence, targets, epochs, seed, positive_weight):
        rng = np.random.default_rng(seed)
        first = [np.zeros_like(weight) for weight in self.weights]
        second = [np.zeros_like(weight) for weight in self.weights]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(sequence))
            for start in range(0, len(order), TRAIN_BATCH_SIZE):
                batch = order[start:start + TRAIN_BATCH_SIZE]
                target = targets[batch, None].astype(np.float32)
                gradients = self.gradients(sequence[batch], target, positive_weight)
                step += 1
                for weight, gradient, mean, variance in zip(self.weights, gradients, first, second):
                    mean *= 0.9
                    mean += 0.1 * gradient
                    variance *= 0.999
                    variance += 0.001 * gradient ** 2
                    corrected_mean = mean / (1.0 - 0.9 ** step)
                    corrected_variance = variance / (1.0 - 0.999 ** step)
                    weight -= ADAM_LEARNING_RATE * corrected_mean / (np.sqrt(corrected_variance) + 1e-8)
