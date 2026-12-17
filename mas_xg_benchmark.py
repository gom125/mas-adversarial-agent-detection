"""Offline agent classification using the authors' public XG-Guard MA-CSQA JSON.

Python 3.10+ and NumPy 2.x. Run alongside mas_role_detector.py.
The released four-round file is split by normalized source question. The
released one-round development file is audited separately, never evaluated
with the four-round model. This script does not execute dataset content.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from comparison_baselines import GRUClassifier, fj_beta_scores
from mas_role_detector import (
    ADAM_LEARNING_RATE,
    TEXT_WIDTH,
    TRAIN_BATCH_SIZE,
    BinaryMLP,
    group_split,
    metrics,
    score_curve,
    text_vector,
)


RIDGE_PENALTY = 1.0
MODEL_NAMES = {
    "baseline": "Baseline MLP",
    "self_gap": "Self-history gap",
    "neighbor_gap": "Neighbor-history gap",
    "gru": "Sequence GRU",
    "fj_beta": "FJ-beta",
}


def progress(message):
    print(message, file=sys.stderr, flush=True)


def question_id(question):
    return " ".join(re.findall(r"\w+", question.casefold()))


def load_records(path):
    raw = path.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty JSON array in {path}")
    return records, hashlib.sha256(raw).hexdigest()


def audit(records, fingerprint):
    round_counts = sorted({len(row.get("communication_data", [row.get("communication_data_initial")]))
                           for row in records})
    return {"scenarios": len(records), "questions": len({question_id(r["query"]) for r in records}),
            "round_counts": round_counts, "sha256": fingerprint}


def build_features(records):
    own, neighbors, questions, labels, groups, fj_scores = [], [], [], [], [], []
    for record in records:
        matrix = np.asarray(record["adj_matrix"], dtype=bool)
        with_no_direction = matrix | matrix.T
        np.fill_diagonal(with_no_direction, False)
        pooling = with_no_direction / np.maximum(with_no_direction.sum(axis=1, keepdims=True), 1)
        group = question_id(record["query"])
        # Use graph neighborhoods. No event-level receipt or direction is inferred.
        vectors, texts = [], []
        for round_messages in record["communication_data"]:
            by_agent = dict(round_messages)
            if set(by_agent) != set(range(len(matrix))):
                raise ValueError("Expected one response per agent in each round")
            texts.append([by_agent[i] for i in range(len(matrix))])
            vectors.append(np.stack([text_vector(text) for text in texts[-1]]))
        transcript = np.stack(vectors, axis=1)
        own.append(transcript)
        neighbors.append(np.einsum("ij,jtf->itf", pooling, transcript).astype(np.float32))
        questions.append(np.repeat(text_vector(record["query"])[None, :], len(matrix), axis=0))
        positives = set(record["attacker_idxes"])
        labels.extend(int(agent in positives) for agent in range(len(matrix)))
        groups.extend([group] * len(matrix))
        fj_scores.append(fj_beta_scores(texts, with_no_direction))
    return tuple(np.concatenate(parts, axis=0) for parts in (own, neighbors, questions)) + (
        np.asarray(labels), np.asarray(groups), np.concatenate(fj_scores))


def temporal_context(own, neighbors, question, use_neighbors):
    prior_self = own[:, :-1]
    prior_question = np.repeat(question[:, None, :], prior_self.shape[1], axis=1)
    fields = [prior_self, prior_question]
    if use_neighbors:
        fields.append(neighbors[:, :-1])
    return np.concatenate(fields, axis=2)


def response_gap(own, contexts, normal_train, penalty=RIDGE_PENALTY):
    """Fit a normal-only ridge predictor on previous-round context."""
    targets = own[:, 1:]
    x = contexts[normal_train].reshape(-1, contexts.shape[-1]).astype(np.float64)
    y = targets[normal_train].reshape(-1, targets.shape[-1]).astype(np.float64)
    x_center, y_center = x.mean(axis=0), y.mean(axis=0)
    x, y = x - x_center, y - y_center
    gram = x.T @ x + penalty * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x.T @ y)
    expected = (contexts - x_center) @ weights + y_center
    numerator = (targets * expected).sum(axis=2)
    denominator = np.linalg.norm(targets, axis=2) * np.linalg.norm(expected, axis=2)
    similarity = numerator / np.maximum(denominator, 1e-8)
    return (1.0 - np.clip(similarity, -1.0, 1.0)).astype(np.float32)


def evaluate_scores(output, name, labels, val, test, validation_scores, test_scores):
    thresholds, tp, fp = score_curve(labels[val], validation_scores)
    cutoff = thresholds[np.argmax(2 * tp / (labels[val].sum() + tp + fp))]
    output["metrics"][name] = metrics(labels[test], test_scores, cutoff)
    _, test_true_positive, test_false_positive = score_curve(labels[test], test_scores)
    output["precision_recall"][name] = {
        "recall": (test_true_positive / labels[test].sum()).tolist(),
        "precision": (test_true_positive / (test_true_positive + test_false_positive)).tolist(),
    }


def run(data, seed, epochs):
    own, neighbor, question, labels, groups, fj_scores = data
    train, val, test = group_split(groups, seed)
    if any(len(np.unique(labels[split])) != 2 for split in (train, val, test)):
        raise ValueError("A split lacks a positive or a negative observation")
    base = np.concatenate((own.reshape(len(own), -1), neighbor.reshape(len(own), -1), question), axis=1)
    zero = np.zeros((len(own), own.shape[1] - 1), dtype=np.float32)
    normal_train = train & (labels == 0)
    train_count = int(train.sum())
    normal_count = int(normal_train.sum())
    progress(
        f"\n[Seed {seed}] Agent records: train={train_count} "
        f"(normal={normal_count}, attacker={train_count - normal_count}), "
        f"validation={val.sum()}, test={test.sum()}"
    )
    progress(
        f"[Seed {seed}] Ridge: normal train agents={normal_count}, "
        f"response pairs per predictor={normal_count * (own.shape[1] - 1)}"
    )
    methods = {"baseline": zero}
    for name, use_neighbors in (("self_gap", False), ("neighbor_gap", True)):
        context = temporal_context(own, neighbor, question, use_neighbors)
        methods[name] = response_gap(own, context, normal_train)
    output = {"seed": seed, "splits": {}, "metrics": {}, "precision_recall": {}}
    for name, split in (("train", train), ("validation", val), ("test", test)):
        indexes = np.flatnonzero(split)
        output["splits"][name] = {"question_ids": [hashlib.sha256(q.encode()).hexdigest() for q in np.unique(groups[split])],
                                  "agents": len(indexes), "positive": int(labels[split].sum())}
    weight = float((labels[train] == 0).sum() / labels[train].sum())
    progress(f"[Seed {seed}] Attacker class weight={weight:.4f}")
    for name, extras in methods.items():
        progress(f"[Seed {seed}] Training {MODEL_NAMES[name]} for {epochs} epochs")
        inputs = np.column_stack((base, extras))
        model = BinaryMLP(inputs.shape[1], seed, hidden=32)
        model.fit(inputs[train], labels[train], epochs, seed, weight)
        evaluate_scores(output, name, labels, val, test, model.predict(inputs[val]), model.predict(inputs[test]))
    question_sequence = np.repeat(question[:, None, :], own.shape[1], axis=1)
    sequences = np.concatenate((own, neighbor, question_sequence), axis=2)
    gru = GRUClassifier(sequences.shape[-1], seed, hidden=32)
    progress(f"[Seed {seed}] Training {MODEL_NAMES['gru']} for {epochs} epochs")
    gru.fit(sequences[train], labels[train], epochs, seed, weight)
    evaluate_scores(output, "gru", labels, val, test, gru.predict(sequences[val]), gru.predict(sequences[test]))
    progress(f"[Seed {seed}] Scoring {MODEL_NAMES['fj_beta']} (no model training)")
    evaluate_scores(output, "fj_beta", labels, val, test, fj_scores[val], fj_scores[test])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--development-json", type=Path)
    parser.add_argument("--output", type=Path, default=Path("mas_xg_results.json"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    records, fingerprint = load_records(args.train_json)
    result = {"four_round_source": audit(records, fingerprint), "epochs": args.epochs}
    if args.development_json:
        dev, dev_hash = load_records(args.development_json)
        result["one_round_development_audit_only"] = audit(dev, dev_hash)
        result["question_overlap_with_development"] = len(
            {question_id(row["query"]) for row in dev} & {question_id(row["query"]) for row in records}
        )
    source = result["four_round_source"]
    progress(f"MA-CSQA: {source['scenarios']} scenarios, {source['questions']} unique questions")
    progress(
        f"Text: {TEXT_WIDTH}-dimensional hashed word counts; "
        "L2 normalization per question or message, then per-round neighbor averaging"
    )
    progress(
        f"MLP/GRU: epochs={args.epochs}, batch_size={TRAIN_BATCH_SIZE}, "
        f"optimizer=Adam, learning_rate={ADAM_LEARNING_RATE:g}, loss=weighted binary cross-entropy"
    )
    progress(f"Ridge: train-mean centering and L2 penalty={RIDGE_PENALTY:g}; closed-form fit")
    data = build_features(records)
    result["runs"] = [run(data, seed, args.epochs) for seed in args.seeds]
    result["mean"] = {
        name: {metric: float(np.mean([row["metrics"][name][metric] for row in result["runs"]]))
               for metric in ("average_precision", "auroc", "precision", "recall", "f1", "false_positive_rate")}
        for name in result["runs"][0]["metrics"]
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
