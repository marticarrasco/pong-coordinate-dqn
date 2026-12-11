import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinate-based DQN in Pong")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="score a policy on seeded points")
    evaluate.add_argument("policy", help="random, reactive or a trained policy.npz")
    evaluate.add_argument("run", type=Path)
    evaluate.add_argument("--seed", type=int, required=True)
    evaluate.add_argument("--points", type=int, default=100)
    training = commands.add_parser("train", help="train on CPU with atomic checkpoints")
    training.add_argument("config", type=Path)
    training.add_argument("run", type=Path)
    training.add_argument("--resume", action="store_true", help="restore trusted local checkpoint")
    play = commands.add_parser("demo", help="play or watch a saved policy")
    play.add_argument("policy", type=Path)
    play.add_argument("--mode", choices=["play", "watch"], default="play")
    play.add_argument("--seed", type=int, default=70000)
    play.add_argument("--gif", type=Path, help="export scripted play to an animated GIF")
    play.add_argument("--frames", type=int, default=180)
    web = commands.add_parser("web", help="play locally in a browser against saved policies")
    web.add_argument("--models", type=Path, default=Path("results/runs"),
                     help="directory containing run folders with policy.npz files")
    web.add_argument("--host", default="127.0.0.1", help="bind address (default: local machine only)")
    web.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import demo
        demo(args.policy, args.mode, args.seed, args.gif, args.frames)
        return
    if args.command == "web":
        from .web import serve
        serve(args.models, args.host, args.port)
        return
    if args.command == "train":
        from .dqn import Config
        from .storage import read_json
        from .training import train
        train(args.run, Config(**read_json(args.config)), args.resume)
    else:
        from .evaluation import baseline
        baseline(args.run, args.policy, args.seed, args.points)
