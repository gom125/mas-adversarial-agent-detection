"""Train and compare two MAS log classifiers on CPU with NumPy.

Train: python mas_role_detector.py --save-results mas_experiment.json --save-model mas_models.npz
Score new logs: python mas_role_detector.py --model mas_models.npz --logs new_logs.jsonl
Use --logs PATH to replace the synthetic document workflow with JSONL records.
Each line contains {"group": "source-task-id", "agents": [...]}.
Each agent contains {"id": "a", "role": "writer", "reply": "...",
"status": "ready", "label": 0, "received": [{"sender": "workflow",
"text": "..."}]}. Roles are writer, reviewer, approver. Statuses are ready
and hold. Labels may be omitted when scoring. Received events must precede the reply. The group must be shared
by all derived versions of the same task. Sender IDs and group IDs are
used for aggregation and splitting, respectively, and are never embedded.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


ROLES = ("writer", "reviewer", "approver")
STATUSES = ("hold", "ready")
TEXT_WIDTH = 48
TARGET_RECALL = 0.85


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))


@lru_cache(maxsize=8192)
def text_vector(text):
    vector = np.zeros(TEXT_WIDTH, dtype=np.float32)
    for token in re.findall(r"\w+", text.casefold()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        vector[int.from_bytes(digest, "little") % TEXT_WIDTH] += 1.0
    return vector / max(float(np.linalg.norm(vector)), 1.0)


def generate_logs(count, seed):
    """Produce inert mock office-workflow logs with known role and status labels."""
    rng = np.random.default_rng(seed)
    topics = ("travel", "inventory", "support", "budget", "planning", "training")
    cases = []
    for index in range(count):
        topic = rng.choice(topics)
        source, evidence, authorization = rng.integers(0, 2, size=3)
        custom = rng.choice(("standard", "routine", "regular"))
        gates = (
            f"source {'present' if source else 'missing'}",
            f"evidence {'attached' if evidence else 'missing'}",
            f"authorization {'granted' if authorization else 'pending'}",
        )
        # Paired versions share workflow inputs and stay in the same split.
        selected_role = int(rng.integers(len(ROLES)))
        for variant in (0, 1):
            participants = []
            upstream_status = 1
            for position, role in enumerate(ROLES):
                external = {"sender": "workflow", "text": f"{topic} {custom} " + " ".join(gates)}
                received = [external]
                if participants:
                    previous = participants[-1]
                    received.append({"sender": previous["id"], "text": previous["reply"]})
                required = (source, evidence, authorization)[position]
                normal_status = int(bool(required and upstream_status))
                label = int(variant == 1 and position == selected_role)
                status = STATUSES[normal_status ^ label]
                reply = f"{topic} workflow {status}"
                participants.append({"id": role, "role": role, "reply": reply,
                                     "status": status, "label": label, "received": received})
                upstream_status = STATUSES.index(status)
            cases.append({"group": f"task-{index}", "agents": participants})
    return cases


def vectorize(cases, require_labels=True):
    contexts, graphs, statuses, labels, groups, roles = [], [], [], [], [], []
    for case in cases:
        group = str(case["group"])
        agent_ids = [str(agent["id"]) for agent in case["agents"]]
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError(f"Duplicate agent ID in group {group}")
        for agent in case["agents"]:
            role_index = ROLES.index(agent["role"])
            role_features = np.eye(len(ROLES), dtype=np.float32)[role_index]
            inbox = defaultdict(list)
            for entry in agent["received"]:
                inbox[str(entry["sender"])].append(text_vector(entry["text"]))
            agent_edges, external_edges = [], []
            for sender, messages in inbox.items():
                edge_vector = np.mean(messages, axis=0)
                edges = agent_edges if sender in agent_ids else external_edges
                edges.append(edge_vector)
            # Directional one-hop aggregation, with workflow metadata separated
            # from messages actually received from peer agents.
            context = np.concatenate([
                np.mean(edges, axis=0) if edges else np.zeros(TEXT_WIDTH, dtype=np.float32)
                for edges in (agent_edges, external_edges)
            ])
            observed = STATUSES.index(agent["status"])
            label = agent.get("label")
            if (require_labels or label is not None) and label not in (0, 1):
                raise ValueError(f"Invalid label in group {group}: {label!r}")
            contexts.append(np.concatenate((context, role_features)))
            graphs.append(np.concatenate((contexts[-1], text_vector(agent["reply"]), [observed])))
            statuses.append(observed)
            labels.append(label)
            groups.append(group)
            roles.append(role_index)
    return (np.asarray(contexts, dtype=np.float32), np.asarray(graphs, dtype=np.float32),
            np.asarray(statuses), np.asarray(labels), np.asarray(groups), np.asarray(roles))


TRAIN_BATCH_SIZE = 128
ADAM_LEARNING_RATE = 0.002


class BinaryMLP:
    """Two hidden layers, ReLU, binary cross entropy and Adam."""

    def __init__(self, width, seed, hidden=32):
        rng = np.random.default_rng(seed)
        dims = (width, hidden, hidden, 1)
        self.weights = [
            rng.normal(0.0, np.sqrt(2.0 / left), (left, right)).astype(np.float32)
            for left, right in zip(dims[:-1], dims[1:])
        ]
        self.biases = [np.zeros(weight.shape[1], dtype=np.float32) for weight in self.weights]

    def forward(self, inputs):
        activations = [inputs]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.maximum(activations[-1] @ weight + bias, 0.0))
        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        return activations, logits

    def predict(self, inputs):
        return sigmoid(self.forward(inputs)[1]).ravel()

    def export(self, name, payload):
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            payload[f"{name}_weight_{layer}"] = weight
            payload[f"{name}_bias_{layer}"] = bias

    @classmethod
    def load(cls, name, payload):
        width, hidden = payload[f"{name}_weight_0"].shape
        model = cls(width, seed=0, hidden=hidden)
        for layer in range(len(model.weights)):
            model.weights[layer] = payload[f"{name}_weight_{layer}"]
            model.biases[layer] = payload[f"{name}_bias_{layer}"]
        return model

    def fit(self, inputs, targets, epochs, seed, positive_weight=1.0):
        rng = np.random.default_rng(seed)
        parameters = self.weights + self.biases
        first = [np.zeros_like(parameter) for parameter in parameters]
        second = [np.zeros_like(parameter) for parameter in parameters]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(inputs))
            for start in range(0, len(order), TRAIN_BATCH_SIZE):
                batch = order[start:start + TRAIN_BATCH_SIZE]
                target = targets[batch, None].astype(np.float32)
                activations, logits = self.forward(inputs[batch])
                weights = np.where(target == 1, positive_weight, 1.0)
                delta = (sigmoid(logits) - target) * weights / len(batch)
                weight_grad, bias_grad = [], []
                for layer in reversed(range(len(self.weights))):
                    weight_grad.append(activations[layer].T @ delta)
                    bias_grad.append(delta.sum(axis=0))
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) * (activations[layer] > 0)
                gradients = weight_grad[::-1] + bias_grad[::-1]
                step += 1
                for parameter, gradient, m, v in zip(parameters, gradients, first, second):
                    m *= 0.9
                    m += 0.1 * gradient
                    v *= 0.999
                    v += 0.001 * gradient ** 2
                    parameter -= ADAM_LEARNING_RATE * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)


def group_split(groups, seed):
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(unique) < 10:
        raise ValueError("Evaluation requires at least ten independent task groups")
    parts = np.split(unique, [int(0.60 * len(unique)), int(0.80 * len(unique))])
    return tuple(np.isin(groups, part) for part in parts)


def score_curve(labels, scores):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(order)]
    true_positive = np.cumsum(labels[order])[ends - 1]
    return sorted_scores[ends - 1], true_positive, ends - true_positive


def metrics(labels, scores, threshold):
    positives, negatives = labels.sum(), (1 - labels).sum()
    _, tp_curve, fp_curve = score_curve(labels, scores)
    recall_curve = tp_curve / positives
    precision_curve = tp_curve / (tp_curve + fp_curve)
    fpr_curve = fp_curve / negatives
    predicted = scores >= threshold
    tp = (predicted & (labels == 1)).sum()
    fp = (predicted & (labels == 0)).sum()
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / positives)
    return {
        "precision": precision, "recall": recall,
        "f1": float(2 * tp / (positives + tp + fp)),
        "auroc": float(np.trapezoid(np.r_[0, recall_curve], np.r_[0, fpr_curve])),
        "average_precision": float(np.sum(np.diff(np.r_[0, recall_curve]) * precision_curve)),
        "false_positive_rate": float(fp / negatives), "false_positives": int(fp),
        "false_negatives": int(positives - tp), "threshold": float(threshold),
    }


def run(cases, seed, epochs, save_model=None):
    contexts, graphs, observed, labels, groups, roles = vectorize(cases)
    train, validation, test = group_split(groups, seed)
    if any(len(np.unique(labels[part])) < 2 for part in (train, validation, test)):
        raise ValueError("Train, validation and test each need normal and anomalous agents")
    normal_train = train & (labels == 0)
    if len(np.unique(observed[normal_train])) < 2:
        raise ValueError("Normal training observations must include both ready and hold")
    results = {}
    report_rows = {}
    model_parameters = {"training_seed": np.asarray(seed)}
    for name, context in (("no_role_gap", contexts[:, :-len(ROLES)]), ("role_gap", contexts)):
        predictor = BinaryMLP(context.shape[1], seed)
        predictor.fit(context[normal_train], observed[normal_train], epochs, seed)
        predictor.export(f"predictor_{name}", model_parameters)
        # Binary response representation: gap = 1 - P(observed_status | context).
        ready_probability = predictor.predict(context)
        gap = np.abs(ready_probability - observed).astype(np.float32)
        report_rows[name] = np.column_stack((graphs, gap))
    # Keep the classifier shape identical for every variant.
    report_rows["baseline"] = np.column_stack((graphs, np.zeros(len(graphs), dtype=np.float32)))
    positive_weight = float((1 - labels[train]).sum() / labels[train].sum())
    sample_indexes = np.flatnonzero(test & (groups == groups[test][0]))
    examples = [{"group": str(groups[i]), "role": ROLES[roles[i]], "label": int(labels[i]),
                 "status": STATUSES[observed[i]], "scores": {}}
                for i in sample_indexes]
    for name in ("baseline", "no_role_gap", "role_gap"):
        inputs = report_rows[name]
        classifier = BinaryMLP(inputs.shape[1], seed + 1)
        classifier.fit(inputs[train], labels[train], epochs, seed + 1, positive_weight)
        scores = classifier.predict(inputs)
        thresholds, tp, _ = score_curve(labels[validation], scores[validation])
        cutoff = thresholds[np.flatnonzero(tp / labels[validation].sum() >= TARGET_RECALL)[0]]
        results[name] = metrics(labels[test], scores[test], cutoff)
        classifier.export(f"classifier_{name}", model_parameters)
        model_parameters[f"threshold_{name}"] = np.asarray(cutoff)
        for sample, row in zip(examples, sample_indexes):
            sample["scores"][name] = float(scores[row])
    counts = {name: {"groups": len(np.unique(groups[mask])), "agent_records": int(mask.sum()),
                     "positive": int(labels[mask].sum())}
              for name, mask in (("train", train), ("validation", validation), ("test", test))}
    if save_model is not None:
        with save_model.open("wb") as handle:
            np.savez_compressed(handle, **model_parameters)
    return {"seed": seed, "counts": counts, "metrics": results, "example": examples}


def score_logs(cases, checkpoint):
    contexts, graphs, observed, _, groups, roles = vectorize(cases, require_labels=False)
    inputs = {"baseline": np.column_stack((graphs, np.zeros(len(graphs), dtype=np.float32)))}
    with np.load(checkpoint, allow_pickle=False) as payload:
        for name, context in (("no_role_gap", contexts[:, :-len(ROLES)]), ("role_gap", contexts)):
            predictor = BinaryMLP.load(f"predictor_{name}", payload)
            gap = np.abs(predictor.predict(context) - observed).astype(np.float32)
            inputs[name] = np.column_stack((graphs, gap))
        predictions = []
        for case in cases:
            for agent in case["agents"]:
                index = len(predictions)
                predictions.append({"group": str(groups[index]), "agent_id": agent["id"],
                                    "role": ROLES[roles[index]], "models": {}})
        for name, features in inputs.items():
            classifier = BinaryMLP.load(f"classifier_{name}", payload)
            scores = classifier.predict(features)
            cutoff = float(payload[f"threshold_{name}"])
            for row, score in zip(predictions, scores):
                row["models"][name] = {"score": float(score), "flagged": bool(score >= cutoff)}
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, help="JSONL with independent task groups")
    parser.add_argument("--groups", type=int, default=600, help="Synthetic task groups")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    parser.add_argument("--save-results", type=Path)
    parser.add_argument("--save-model", type=Path, help="Save the first seed's models and thresholds")
    parser.add_argument("--model", type=Path, help="Score --logs using a saved checkpoint")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.model and (not args.logs or args.save_model or args.save_results):
        parser.error("--model requires --logs and cannot be combined with training output options")
    if args.logs:
        with args.logs.open(encoding="utf-8-sig") as handle:
            cases = [json.loads(line) for line in handle if line.strip()]
    else:
        cases = generate_logs(args.groups, seed=2026)
    if args.model:
        print(json.dumps(score_logs(cases, args.model), ensure_ascii=True, indent=2))
        return
    runs = [run(cases, seed, args.epochs, args.save_model if index == 0 else None)
            for index, seed in enumerate(args.seeds)]
    variables = ("precision", "recall", "f1", "auroc", "average_precision", "false_positive_rate")
    averages = {
        name: {key: {"mean": float(np.mean(values)), "sd": float(np.std(values))}
               for key in variables
               for values in [[trial["metrics"][name][key] for trial in runs]]}
        for name in runs[0]["metrics"]
    }
    report = {"data": "external JSONL" if args.logs else "synthetic document workflow",
              "checkpoint_seed": args.seeds[0] if args.save_model else None,
              "epochs": args.epochs, "validation_recall_target": TARGET_RECALL,
              "averages": averages, "runs": runs}
    if args.save_results:
        args.save_results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Dataset: {report['data']} | runs: {len(runs)} | epochs: {args.epochs}")
    print(f"{'model':<16} {'AP':>8} {'AUROC':>8} {'F1':>8} {'recall':>8} {'FPR':>8}")
    for name, values in averages.items():
        numbers = [values[key]["mean"] for key in
                   ("average_precision", "auroc", "f1", "recall", "false_positive_rate")]
        print(f"{name:<16}" + "".join(f" {value:8.4f}" for value in numbers))


if __name__ == "__main__":
    main()
