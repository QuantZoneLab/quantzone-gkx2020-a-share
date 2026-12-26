import argparse
import runpy
import sys
from pathlib import Path


def main():
    scripts = {p.name[:2]: p for p in Path(__file__).resolve().parent.glob("0[1-6]_*.py")}
    parser = argparse.ArgumentParser(description="按步骤运行 GKX 复现，演示仅使用离线样本")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--step", choices=sorted(scripts))
    parser.add_argument("--stage", choices=["quota", "train", "backtest", "report"])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if bool(args.stage) != (args.step in ("05", "06")):
        parser.error("仅步骤 05、06 需要 --stage")
    if args.report_only and args.step != "04":
        parser.error("--report-only 仅适用于步骤 04")
    if args.demo:
        from demo import run
        run()
        return
    script = scripts[args.step]
    sys.argv = [str(script)]
    if args.stage:
        sys.argv.extend(["--stage", args.stage])
    if args.report_only:
        sys.argv.append("--report-only")
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
