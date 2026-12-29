"""Offline driver. Run after the existing EFI zero and turning signal archives have been built."""
from pathlib import Path
import argparse,os,subprocess,sys
HERE=Path(__file__).resolve().parent
SCRIPTS=("test_patterns","force_lab","force_screen","force_bench","force_match","force_groups",
         "force_clusters","volume_controls","force_overlay","sell_clock","sell_grade","probe_data",
         "probe_stats","probe_adjust","probe_benchmark","verify_patterns","force_report")


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--verify",action="store_true")
    arg.add_argument("--browser",action="store_true")
    arg.add_argument("--list",action="store_true")
    options=arg.parse_args()
    if not __debug__:raise SystemExit("Assertions are required")
    steps=(SCRIPTS[0],*SCRIPTS[-2:]) if options.verify else SCRIPTS
    if options.list:print("\n".join(steps));return
    for i,name in enumerate(steps):
        print(i+1,len(steps),name,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/(name+".py"))],cwd=HERE.parents[1],check=True)
    if options.browser:
        env=os.environ.copy()
        lib=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        if lib.is_dir():env.setdefault("NODE_PATH",str(lib))
        subprocess.run(["node",str(HERE/"check_investigation.cjs")],cwd=HERE.parents[1],env=env,check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/efi_patterns_20261127"):
        main()
