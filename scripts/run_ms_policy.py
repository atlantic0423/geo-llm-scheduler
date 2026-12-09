"""Run the reviewed spatial policy with the frozen T1 and exact terminal pass."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import torch
from train_ms_ppo import configure_torch, init_model

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.ms_policy import MSProposer
from geo_llm_scheduler.neural_timing.ms_ppo import guarded_search
from geo_llm_scheduler.neural_timing.run2 import infer
from geo_llm_scheduler.neural_timing.terminal_neural import Expander, neural_terminal


def main() -> None:
    """Use one explicit input and three SHA-pinned artifacts in the research path."""
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("instance", "policy", "timing", "out"):
        p.add_argument(f"--{item}", type=Path, required=True)
    for item in ("instance", "policy", "timing"):
        p.add_argument(f"--{item}-sha256", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=float)
    p.add_argument("--mode", choices=("actor", "rule"), default="actor")
    args = p.parse_args()
    if any(x.lower() == "blind_90" for x in args.instance.resolve().parts):
        p.error("Use only approved instance paths")
    if args.out.exists():
        p.error("Output already exists")
    for item in ("instance", "policy", "timing"):
        path = getattr(args, item)
        if hashlib.sha256(path.read_bytes()).hexdigest() != getattr(args, f"{item}_sha256"):
            raise ValueError(f"{item} SHA256 differs")
    configure_torch()
    device = torch.device("cpu")
    model = init_model(args.seed, device)
    model.load_state_dict(torch.load(args.policy, map_location=device, weights_only=True)["model"])
    problem = load_instance(args.instance)
    jobs = len(problem.jobs)
    budget = args.budget or {50: 600, 100: 1200, 200: 2400}[jobs]
    proposer = MSProposer(
        model.scorer(),
        "actor" if args.mode == "actor" else "rule",
        horizon={50: 280_000, 100: 240_000, 200: 300_000}[jobs],
        collect=False,
    )

    def prepare() -> Expander:
        timing = TimingPolicy().to(device)
        state = torch.load(args.timing, map_location=device, weights_only=True)
        timing.load_state_dict(state["model"])
        timing.eval()
        cap = state["settings"]["run2_caps"][str(jobs)]

        def expand(engine: BatchEngine, group: NativeWitnesses):  # type: ignore[no-untyped-def]
            return infer(timing, engine, group, device, cap)

        return expand

    result = guarded_search(
        problem,
        args.seed,
        proposer,
        budget,
        terminal_polish=True,
        reclaim_tail=True,
        terminal_pass=partial(neural_terminal, prepare=prepare, deferred_sources=True),
        on_proposal=proposer.observe,
    )
    dump(args.out, result)


if __name__ == "__main__":
    main()
