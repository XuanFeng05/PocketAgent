"""Rebuild the local EFI2 experiment from existing PocketAgent archives."""
from pathlib import Path
import argparse,os,subprocess,sys
HERE=Path(__file__).resolve().parent
STAGES=("test_efi_zero","efi_data","efi_events","efi_daily","efi_match","efi_paths","efi_position",
        "efi_verify","efi_report")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--browser", action="store_true",help="Verify and export graphics in offline Edge")
    parser.add_argument("--verify", action="store_true",help="Run tests, verify existing results and refresh report")
    parser.add_argument("--list",action="store_true")
    args=parser.parse_args()
    if not __debug__:raise SystemExit("Run with assertions enabled")
    steps=STAGES if not args.verify else (STAGES[0],*STAGES[-2:])
    if args.list:print("\n".join(steps));return
    for name in steps:
        print(name,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/(name+".py"))],cwd=HERE.parents[1],check=True)
    if args.browser:
        node_modules=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        env=os.environ.copy()
        if node_modules.is_dir():env.setdefault("NODE_PATH",str(node_modules))
        subprocess.run(["node",str(HERE/"check_efi.cjs")],cwd=HERE.parents[1],env=env,check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/efi_zero_20261127"):
        main()
