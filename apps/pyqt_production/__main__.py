from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    small_machine = "--small-machine" in args
    if small_machine:
        args.remove("--small-machine")
    if args == ["--check-launch"]:
        print("ClusterLens launcher is ready.")
        return 0
    if args[:1] == ["--worker"]:
        from apps.pyqt_production.worker import main as worker_main

        return int(worker_main(args[1:]))

    new_instance = "--new-instance" in args
    if new_instance:
        args.remove("--new-instance")

    from apps.pyqt_production.app import run

    return int(run(new_instance=new_instance, small_machine=True) if small_machine else run(new_instance=new_instance))


if __name__ == "__main__":
    raise SystemExit(main())
