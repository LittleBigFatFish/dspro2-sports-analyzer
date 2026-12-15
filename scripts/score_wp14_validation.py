"""Score saved WP14 depth and footpoint orders against manual reference labels."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile


KEY = ("frame_index", "track_a", "track_b", "source_timestamp_s", "reference_image")
METHODS = ("depth_order", "foot_order")
CLEAR = {"a_nearer", "b_nearer"}


def read_rows(data, source, columns):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if reader.fieldnames is None or not set((*KEY, *columns)).issubset(reader.fieldnames):
        raise ValueError(f"Missing CSV columns in {source}")
    rows = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed row {reader.line_num} in {source}")
        key = tuple(row[k] for k in KEY)
        if not all(key) or key in rows:
            raise ValueError(f"Empty or duplicate key at row {reader.line_num} in {source}")
        rows[key] = row
    return rows


def checked_inputs(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("The archive contains duplicate filenames.")
        checksums = dict(line.split("  ", 1)[::-1]
                         for line in archive.read("SHA256SUMS").decode("ascii").splitlines())
        files = {}
        for name in ("annotation/reference.csv", "annotation/predictions.csv",
                     "annotation/manifest.json"):
            data = archive.read(name)
            if checksums.get(name) != sha256(data).hexdigest():
                raise ValueError(f"Checksum mismatch: {name}")
            files[name] = data
    return files


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(template, predictions, references):
    if predictions.keys() != template.keys() or references.keys() != template.keys():
        raise ValueError("CSV pair keys must match the archived template exactly.")
    labels = {key: row["reference_order"].strip() for key, row in references.items()}
    if set(labels.values()) - (CLEAR | {"", "unclear"}):
        raise ValueError("Use a_nearer, b_nearer, unclear or a blank reference_order.")
    orders = {method: {key: row[method].strip() for key, row in predictions.items()}
              for method in METHODS}
    if any(set(values.values()) - (CLEAR | {""}) for values in orders.values()):
        raise ValueError("Unexpected prediction order.")
    available = {method: {key for key, order in values.items() if order in CLEAR}
                 for method, values in orders.items()}
    common = available[METHODS[0]] & available[METHODS[1]]
    clear = {key for key, label in labels.items() if label in CLEAR}
    paired = clear & common
    outcomes = {"both_correct": 0, "depth_only_correct": 0,
                "footpoint_only_correct": 0, "both_wrong": 0}
    for key in paired:
        depth, foot = (orders[method][key] == labels[key] for method in METHODS)
        outcome = ("both_correct" if depth and foot else "depth_only_correct" if depth
                   else "footpoint_only_correct" if foot else "both_wrong")
        outcomes[outcome] += 1
    methods = {}
    for method, keys in available.items():
        scored = clear & keys
        correct = sum(orders[method][key] == labels[key] for key in scored)
        common_correct = sum(orders[method][key] == labels[key] for key in paired)
        methods[method] = dict(available=len(keys), coverage=ratio(len(keys), len(template)),
                               clear_scored=len(scored), clear_coverage=ratio(len(scored), len(clear)),
                               correct=correct, agreement=ratio(correct, len(scored)),
                               common_correct=common_correct, common_agreement=ratio(common_correct, len(paired)))
    agreed = sum(orders[METHODS[0]][key] == orders[METHODS[1]][key] for key in common)
    return dict(pairs=len(template), clear_reference=len(clear),
                unclear_reference=list(labels.values()).count("unclear"),
                pending_reference=list(labels.values()).count(""), common_pairs=len(common),
                common_clear_pairs=len(paired), common_coverage=ratio(len(common), len(template)),
                common_clear_coverage=ratio(len(paired), len(clear)),
                methods=methods, paired_outcomes=outcomes,
                method_agreement=dict(pairs=agreed, fraction=ratio(agreed, len(common))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = checked_inputs(args.archive)
        manifest = json.loads(inputs["annotation/manifest.json"])
        template = read_rows(inputs["annotation/reference.csv"], "template", ("reference_order",))
        predictions = read_rows(inputs["annotation/predictions.csv"], "predictions", METHODS)
        reference_bytes = args.reference.read_bytes()
        references = read_rows(reference_bytes, args.reference, ("reference_order",))
        if len(template) != manifest["pairs"]:
            raise ValueError("Reference pair count differs from the manifest.")
        result = score(template, predictions, references)
        result["reference_sha256"] = sha256(reference_bytes).hexdigest()
        result["predictions_sha256"] = sha256(inputs["annotation/predictions.csv"]).hexdigest()
        result["run_manifest_sha256"] = sha256(inputs["annotation/manifest.json"]).hexdigest()
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"WP14 scoring failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
