import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dgl
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))

from data_processing.AAGExtractor import AAGExtractor, aag_to_dgl, find_standardization_stream, load_json, save_json_data


def main():
    parser = argparse.ArgumentParser(description="Preprocess STEP files into AAG JSON and DGL graphs")
    parser.add_argument("--step_dir", type=str, required=True, help="Directory containing STEP/STP files.")
    parser.add_argument("--output_dir", type=str, required=True, help="Root output directory.")
    parser.add_argument("--feature_list", type=str, default="feature_lists/all.json", help="Feature extraction config file.")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--max_faces", type=int, default=None)
    parser.add_argument("--simplify_name", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    aag_dir = output_dir / "aag_data"
    dgl_dir = output_dir / "dgl_graphs"

    output_dir.mkdir(parents=True, exist_ok=True)
    aag_dir.mkdir(parents=True, exist_ok=True)
    dgl_dir.mkdir(parents=True, exist_ok=True)

    run_pipeline(args, Path(args.step_dir), output_dir, aag_dir, dgl_dir)


def _make_rel_key_for_step(step_file: Path, step_root: Path, simplify_name: bool) -> Path:
    rel = step_file.relative_to(step_root)
    stem = rel.stem.split("_", 1)[0] if simplify_name else rel.stem
    return rel.with_name(stem).with_suffix("")


def _dgl_conversion_worker(args_tuple):
    aag_path, aag_base_dir, dgl_output_dir, attr_stat = args_tuple
    stem = aag_path.stem
    aag_data = load_json(aag_path)
    if aag_data is None:
        return stem, "LOAD_FAILED"

    graph, _ = aag_to_dgl(aag_data, attr_stat)
    if graph is None:
        return stem, "FEATURE_VALIDATION_FAILED"

    relative_path = aag_path.relative_to(aag_base_dir)
    save_path = dgl_output_dir / relative_path.with_suffix(".dgl")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(str(save_path), [graph])
    return stem, "SUCCESS"


def run_pipeline(args, step_dir, output_dir, aag_dir, dgl_dir):
    print("=== STEP to DGL preprocessing ===")
    print(f"STEP input: {step_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Workers: {args.num_workers}")

    with open(args.feature_list, "r") as f:
        feature_schema = json.load(f)

    all_step_files = list(step_dir.glob("**/*.st*p"))
    processed_aag_keys = {p.relative_to(aag_dir).with_suffix("") for p in aag_dir.glob("**/*.json")}

    files_to_process = []
    for step_file in all_step_files:
        rel_key = _make_rel_key_for_step(step_file, step_dir, args.simplify_name)
        if rel_key not in processed_aag_keys:
            files_to_process.append(step_file)

    print(f"STEP files: {len(all_step_files)} total, {len(files_to_process)} new")

    successful_aag_relpaths = []
    stats = defaultdict(int)

    if files_to_process:
        tasks = []
        for step_file in files_to_process:
            tasks.append((step_file, step_dir, feature_schema, args.simplify_name, args.max_faces, aag_dir))

        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            for aag_relpath, status in tqdm(executor.map(_process_wrapper, tasks), total=len(tasks), desc="Extracting AAG"):
                status_type = status.split(":", 1)[0]
                stats[status_type] += 1
                if status == "SUCCESS":
                    successful_aag_relpaths.append(aag_relpath)

        if not successful_aag_relpaths:
            raise RuntimeError("No AAG files were generated in this run.")

    all_aag_files = list(aag_dir.glob("**/*.json"))
    if not all_aag_files:
        raise RuntimeError("No AAG files are available for DGL conversion.")

    attr_stat = find_standardization_stream(tqdm(all_aag_files, desc="Calculating stats"))
    attr_stat_path = output_dir / "attr_stat.json"
    save_json_data(attr_stat_path, attr_stat)

    conversion_tasks = [(path, aag_dir, dgl_dir, attr_stat) for path in all_aag_files]
    conversion_stats = defaultdict(int)

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        for _, status in tqdm(executor.map(_dgl_conversion_worker, conversion_tasks), total=len(conversion_tasks), desc="Converting DGL"):
            conversion_stats[status] += 1

    print(f"AAG extraction: {dict(stats)}")
    print(f"DGL conversion: {dict(conversion_stats)}")
    print("Preprocessing finished.")


def _process_wrapper(args):
    step_file, step_root, feature_schema, simplify_name, max_faces, aag_output_path = args

    if not step_file.exists():
        rel_key = _make_rel_key_for_step(step_file, step_root, simplify_name)
        aag_relpath = str(rel_key.with_suffix(".json"))
        return aag_relpath, "FILE_NOT_EXISTS"

    rel_key = _make_rel_key_for_step(step_file, step_root, simplify_name)
    aag_file_path = aag_output_path / rel_key.parent / f"{rel_key.name}.json"
    aag_file_path.parent.mkdir(parents=True, exist_ok=True)
    aag_relpath = str(rel_key.with_suffix(".json"))

    extractor = AAGExtractor(step_file, feature_schema, max_faces=max_faces)
    aag_data, status_msg = extractor.process()

    if aag_data is None:
        return aag_relpath, f"FAILED:{status_msg}"

    save_json_data(aag_file_path, aag_data)
    return aag_relpath, "SUCCESS"


if __name__ == "__main__":
    main()
