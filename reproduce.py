"""Replay the recorded coursework pipeline into a fresh local directory."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

REPOSITORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "verify"])
    parser.add_argument("--data", type=Path, required=True, help="Private, original CSV in original row order")
    parser.add_argument("--output", type=Path, required=True, help="Private replay directory outside this checkout")
    args = parser.parse_args()
    source, output = args.data.resolve(), args.output.resolve()
    if not __debug__:
        parser.error("Checks require standard Python; remove -O or PYTHONOPTIMIZE.")
    if source.is_relative_to(REPOSITORY) or output.is_relative_to(REPOSITORY):
        parser.error("Keep the input and all generated evidence outside this checkout.")
    if not source.is_file():
        parser.error("The authorised local source CSV could not be found.")
    if args.action == "replay" and output.exists():
        parser.error("Replay requires an unused output directory name.")
    if args.action == "verify" and not (output / "replay.json").is_file():
        parser.error("Select a completed local replay output for verification.")

    from threadpoolctl import threadpool_limits
    import audit
    import compare_models
    import final_test

    reference = compare_models.REFERENCE
    env = final_test.installed()
    if env["python"] != reference["python"]:
        parser.error("The recorded Python version is " + reference["python"])
    if final_test.digest(REPOSITORY / "stage2_config.toml") != reference["config_sha256"]:
        parser.error("Configuration bytes differ from the historical model lock.")
    if final_test.digest(source) != compare_models.CONFIG["data_sha256"]:
        parser.error("Use the unchanged original CSV, including its original row order.")

    if args.action == "verify":
        final_test.preflight(source, output)
        final_test.verify(source, output)
        print("Independent verification passed without model inference.")
        return

    # Publish the whole run only after both independent metric checks pass.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="case2-replay-") as temporary:
        work = Path(temporary) / "complete"
        work.mkdir()
        manifest = work / "results" / "split_manifest.csv"
        with threadpool_limits(limits=1):
            audit.run(source, work)
            compare_models.run(work / "results" / "stage2", source, manifest)
            check = final_test.preflight(source, work)
            final_test.evaluate(source, work, check)
            verification = final_test.verify(source, work)
            final_test.write_json(work / "results" / "stage3" / "verification.json", verification)
        (work / "replay.json").write_text(json.dumps({"workflow": "locked-replay-v1",
                  "locked_model": reference["locked_model"], "status": "verified"}, indent=2),
                  encoding="utf-8")
        work.rename(output)
    print("Completed and verified the historical replay.")


if __name__ == "__main__":
    main()
