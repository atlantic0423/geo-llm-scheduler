"""Command line for the sealed Stage 0A and 0B campaign."""

import argparse
import json
from pathlib import Path

from geo_llm_scheduler.experiments import stage0_campaign as campaign


def main(argv: list[str] | None = None) -> int:
    """Prepare, preflight, dispatch, monitor, analyze or inventory a shared campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "preflight", "run", "status", "analyze", "pack-manifest")
    )
    parser.add_argument("--cases-root", required=True, type=Path)
    parser.add_argument("--campaign-dir", required=True, type=Path)
    parser.add_argument("--phase", choices=campaign.PHASES)
    parser.add_argument("--shard", default="1/1", help="1-based k/n")
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args(argv)
    root, dest = a.cases_root.resolve(), a.campaign_dir.resolve()
    if a.command in ("run", "analyze") and a.phase is None:
        parser.error("--phase must explicitly name a phase or suffix mode")
    if a.workers < 1:
        parser.error("--workers must be positive")
    if a.command == "prepare":
        result = campaign.prepare(root, dest)
    elif a.command == "preflight":
        result = campaign.preflight(root, dest, a.workers)
    elif a.command == "run":
        campaign.run_phase(root, dest, a.phase, a.shard, a.workers)
        result = {"completed_shard": a.shard, "phase": a.phase}
    elif a.command == "status":
        result = campaign.status(dest)
    elif a.command == "analyze":
        result = campaign.analyze(root, dest, a.phase)
    else:
        result = campaign.pack_manifest(dest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
