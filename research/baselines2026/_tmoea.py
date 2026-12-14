"""Tree-based decomposition and three-stage evolution adapted from Wang et al."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geo_llm_scheduler.domain.models import Candidate, Genotype
from geo_llm_scheduler.moead.variation import crossover
from research.baselines2026._baseline_common import ExactRun, Genome
from research.baselines2026._memetic import _balanced, _move


@dataclass
class _Node:
    point: Candidate
    left: _Node | None = None
    right: _Node | None = None
    height: int = 1

    @property
    def key(self) -> float:
        return self.point.evaluation.flow


def _height(node: _Node | None) -> int:
    return node.height if node else 0


def _refresh(node: _Node) -> _Node:
    node.height = 1 + max(_height(node.left), _height(node.right))
    return node


def _rotate_left(root: _Node) -> _Node:
    head = root.right
    assert head is not None
    root.right = head.left
    head.left = _refresh(root)
    return _refresh(head)


def _rotate_right(root: _Node) -> _Node:
    head = root.left
    assert head is not None
    root.left = head.right
    head.right = _refresh(root)
    return _refresh(head)


def _balance(root: _Node) -> _Node:
    _refresh(root)
    delta = _height(root.left) - _height(root.right)
    if delta > 1:
        left = root.left
        assert left is not None
        if _height(left.right) > _height(left.left):
            root.left = _rotate_left(left)
        return _rotate_right(root)
    if delta < -1:
        right = root.right
        assert right is not None
        if _height(right.left) > _height(right.right):
            root.right = _rotate_right(right)
        return _rotate_left(root)
    return root


def _insert(root: _Node | None, point: Candidate) -> _Node:
    if root is None:
        return _Node(point)
    key = point.evaluation.flow
    if key < root.key:
        root.left = _insert(root.left, point)
    elif key > root.key:
        root.right = _insert(root.right, point)
    else:
        root.point = point
    return _balance(root)


def _delete(root: _Node, key: float) -> _Node | None:
    if key < root.key and root.left is not None:
        root.left = _delete(root.left, key)
    elif key > root.key and root.right is not None:
        root.right = _delete(root.right, key)
    elif key == root.key:
        if root.left is None or root.right is None:
            return root.left or root.right
        successor = root.right
        while successor.left:
            successor = successor.left
        root.point = successor.point
        root.right = _delete(root.right, successor.key)
    return _balance(root)


class _FrontTree:
    """Native balanced, monotone biobjective archive with dominance-range deletion."""

    def __init__(self) -> None:
        self.root: _Node | None = None
        self.size = 0
        self.added = 0
        self.removed = 0

    def _bound(self, key: float, *, predecessor: bool) -> _Node | None:
        current, found = self.root, None
        while current is not None:
            if predecessor:
                if current.key <= key:
                    found = current
                    current = current.right
                else:
                    current = current.left
            elif current.key >= key:
                found = current
                current = current.left
            else:
                current = current.right
        return found

    def consider(self, point: Candidate) -> bool:
        """Insert a nondominated point and remove the dominated successor interval."""
        f, b = point.evaluation.objectives
        before = self._bound(f, predecessor=True)
        if before is not None and before.point.evaluation.bill <= b:
            return False
        after = self._bound(f, predecessor=False)
        while after is not None and after.point.evaluation.bill >= b:
            assert self.root is not None
            self.root = _delete(self.root, after.key)
            self.removed += 1
            self.size -= 1
            after = self._bound(f, predecessor=False)
        self.root = _insert(self.root, point)
        self.size += 1
        self.added += 1
        return True

    def points(self) -> list[Candidate]:
        """Return the native ordered front for TOPSIS parent selection."""
        ordered = []
        todo: list[_Node] = []
        cursor = self.root
        while todo or cursor:
            if cursor:
                todo.append(cursor)
                cursor = cursor.left
            else:
                cursor = todo.pop()
                ordered.append(cursor.point)
                cursor = cursor.right
        return ordered


def _opposition(run: ExactRun, value: Candidate) -> Genome:
    g = value.genotype
    ms: list[int] = []
    for j, legal in enumerate(run.legal):
        pair = g.ms[2 * j], g.ms[2 * j + 1]
        ms.extend(legal[-1 - legal.index(pair)])
    return Genome(Genotype(tuple(ms), g.os[::-1]), (0.0,) * len(run.legal))


def _topsis(pool: list[Candidate], weight: float) -> int:
    y = np.asarray([c.evaluation.objectives for c in pool])
    y = (y - y.min(axis=0)) / np.maximum(np.ptp(y, axis=0), 1e-12)
    y *= [weight, 1 - weight]
    ideal = np.linalg.norm(y - y.min(axis=0), axis=1)
    nadir = np.linalg.norm(y - y.max(axis=0), axis=1)
    return int(np.argmax(nadir / np.maximum(ideal + nadir, 1e-12)))


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Combine five local operators, TOPSIS crossover, neighbor exchange and opposition."""
    size = 50
    tree = _FrontTree()
    pool = []
    for i in range(size):
        member = run.initial[i] if run.initial else run.evaluate(_balanced(run, i), "tmoea:init")
        tree.consider(member)
        pool.append(member)
    run.init_seconds = run.clock() - run.started
    values = np.asarray([c.evaluation.objectives for c in pool])
    span = np.maximum(np.ptp(values, axis=0), 1e-9)
    ideal = values.min(axis=0)
    alphas = np.linspace(0.001, 0.999, size)
    weights = np.c_[alphas, 1 - alphas]
    stale = np.zeros(size, dtype=int)

    def consider(c: Candidate, i: int) -> bool:
        y = np.asarray(c.evaluation.objectives)
        np.minimum(ideal, y, out=ideal)
        tree.consider(c)
        old = np.asarray(pool[i].evaluation.objectives)
        if float(np.max((y - ideal) / span * weights[i])) < float(
            np.max((old - ideal) / span * weights[i])
        ):
            pool[i] = c
            return True
        return False

    try:
        while run.running():
            i = run.steps % size
            kind = run.random.randrange(5)
            genome = _move(run, pool[i], kind if kind < 4 else 0, cluster=kind == 4)
            child = run.evaluate(genome, f"tmoea:local_{kind}")
            improved = consider(child, i)
            run.stats["local_moves"] += 1
            front = tree.points()
            if len(front) > 20:
                front = run.random.sample(front, 20)
            parent = front[_topsis(front, float(alphas[i]))]
            g = crossover(pool[i].genotype, parent.genotype, run.random)
            child = run.evaluate(Genome(g, (0.0,) * len(run.legal)), "tmoea:topsis")
            improved = consider(child, i) or improved
            run.stats["topsis_crossovers"] += 1
            stale[i] = 0 if improved else stale[i] + 1
            if stale[i] >= 3:
                neighbor = (i + run.random.choice((-1, 1))) % size
                exchanged = consider(pool[neighbor], i)
                if not exchanged:
                    child = run.evaluate(_opposition(run, pool[i]), "tmoea:opposition")
                    consider(child, i)
                    run.stats["opposition_evaluations"] += 1
                else:
                    run.stats["neighbor_exchanges"] += 1
                stale[i] = 0
            run.steps += 1
    finally:
        diagnostics.update(
            tree_size=tree.size,
            tree_height=_height(tree.root),
            tree_insertions=tree.added,
            tree_removals=tree.removed,
            population_size=size,
        )
