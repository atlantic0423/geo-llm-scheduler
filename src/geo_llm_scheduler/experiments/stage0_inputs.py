"""Frozen formal case header hashes from the original irace campaign seal."""

import json
import math
from pathlib import Path
from typing import Any

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.experiments.irace_target import score_front, sha256, validate_case
from geo_llm_scheduler.io.loaders import load_instance


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


CASE_SHA256 = {
    "mx_n050_f01_r01": "95ae4baaae3ba7bf6f5cf37cb48edd889146c6f7fe6fe2327403e6e7c054a6c6",
    "mx_n050_f02_r01": "40a5024581328c335dc3c73acc60e77a0cb4be716b75e66711bba8fddde24c9f",
    "mx_n050_f04_r03": "995cab3c9064b307c4901cfc64453b62f3ba98c7e5a413a208551cc78848d70d",
    "mx_n050_f05_r01": "009599f4628fb968664750e1e12a152f912cc8a39058cc331f34005ad0ecc62d",
    "mx_n050_f06_r02": "0d6dd997d742cf8336a711d38ea0f0a1c884c594c9d2db5ff25c41a21cad269b",
    "mx_n050_f07_r02": "dc7a49a765db321b16eb445399648e6c56219b196059e9e44b78030d30d2a3b0",
    "mx_n100_f01_r01": "59e88ed8cfcbeae43937421fd437774d0a9e82183629c175cabe03ad060817fb",
    "mx_n100_f02_r01": "30e9a77dda63cbd57fa1bcdefe71dd6e8b459b6d0e984dc5a6f00ded3b4580c7",
    "mx_n100_f04_r03": "41aa46796e8da216c37f62af1d5b01b932b5069fe993e9889c838146da554af5",
    "mx_n100_f05_r01": "1c8391e2c9717081fe0fe0c890a4b07c68452632955e3b0c8ee530e4241b78f7",
    "mx_n100_f06_r02": "69ace9488397788941658d69b79a4861cb197ef98e6f8da488231554cfb45da7",
    "mx_n100_f07_r02": "cd9b6f5bcfcc2b77db67c75bf1949a2cd5656879375729af6fbc6f8ab41136e8",
    "mx_n200_f01_r01": "d85c943b09ae5a2a87e3828d6a9796f5b09f996590ed9fce8b8e3867d8dd8496",
    "mx_n200_f02_r01": "012c39c71753e17a640573aee006ff1a10c4c86842a507aa6111bcc08f0770d8",
    "mx_n200_f04_r03": "536aa061963dae133a2a038c641f6d431f2359e9e8f4d5810a40e6390b0b3aa6",
    "mx_n200_f05_r01": "8ffe5740ee96aaa9a9dae7ae1c9f94b61c95afb50fd4c7611de3c8577dd7efd6",
    "mx_n200_f06_r02": "e368286d35e5227c0abdbd87476bb0625ebdb0e02c9afa29268481d526e95b2f",
    "mx_n200_f07_r02": "85c3a952575fdcc39ab2c054abb306d500dd49f5d3574168a2a83ea2109318c0",
    "mx_n050_f09_r02": "c09d625891bbbf43fc18a966271fcdd2acb4ab1e35fb1e85d652d83d7b4e6581",
    "mx_n050_f10_r02": "15d67a31f50318258bdbfe5ec85815e474944e9fb9a016ec64c2d6d1c1e88801",
    "mx_n100_f09_r02": "4bf636373ee7e63579bbb6fae58497dd6dd2d1962b47ee79da411931d4116f64",
    "mx_n100_f10_r02": "1da3bb0c4a6cc8df557bff9a74c16bdce3c6e78c672b13a2627e88f3d2be53fd",
    "mx_n200_f09_r02": "1ed6c695f70cada8541106908bc7667c35734d094a9e927857e679c2464b1f95",
    "mx_n200_f10_r02": "1a6f5eeccfe686578d8b817520bf6567ac479035464e9d0b09142448b1c018f4",
}


def load_frozen_case(
    root: Path, i: str, *, expected_case_sha: str | None = None
) -> tuple[ProblemInstance, dict, dict, float]:
    """Load the signed input triple and compute the frozen positive reference HV."""
    folder = root / i
    path = folder / "case.json"
    if sha256(path) != (CASE_SHA256[i] if expected_case_sha is None else expected_case_sha):
        raise ValueError(f"Unrecognized frozen case SHA: {i}")
    case = validate_case(path)
    problem = load_instance(folder / case["instance"]["path"])
    if (case["instance_id"], case["split"], case["purpose"], case["seconds"]) != (
        i,
        "configuration",
        "formal",
        {50: 600, 100: 1200, 200: 2400}[int(i.split("_")[1][1:])],
    ) or len(problem.jobs) != int(i.split("_")[1][1:]):
        raise ValueError(f"Case identity, split or budget mismatch: {i}")
    metric = _json(folder / case["metric"]["path"])
    reference = folder / "reference.json"
    if sha256(reference) != metric["source"]["sha256"]:
        raise ValueError(f"Reference checksum mismatch: {i}")
    points = [
        (e["flow"], e["tou"] + sum(e["demand"]))
        for c in _json(reference)["archive"]
        for e in [c["evaluation"]]
    ]
    scale = -score_front(points, metric)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid frozen external scale: {i}")
    return problem, _json(folder / case["calibration"]["path"]), metric, scale
