"""Replay sealed real Fast and Slow outputs; score choices in a separate step."""
from argparse import ArgumentParser
import json
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--predictions", type=Path, required=True)
    replay.add_argument("--observations", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--decisions", type=Path, required=True)
    score.add_argument("--decisions-sha256", required=True)
    score.add_argument("--oracle", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        from hybrid_drive.experiments.hybrid_replay import replay_hybrid

        result = replay_hybrid(args.predictions, args.observations, args.output)
    else:
        from hybrid_drive.experiments.hybrid_replay_score import score_hybrid_replay

        result = score_hybrid_replay(args.decisions, args.decisions_sha256, args.oracle, args.output)
        result = result.get("summary", result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
