#!/usr/bin/env python3
"""Check the citation sidecars of the vehicle library (stories 05 and 15).

A sidecar is `citations.json` in a module directory, or
`<file>.citations.json` beside a single-file module:

  {
    "module": "cosmos_propulsion::liquid_engine::nozzle",
    "derivation": "documents/derivations/NozzlePerformance.md",
    "sources": [
      {
        "slug": "Sutton-RocketPropulsionElements-9e",
        "artifact": "chapters/003-3-nozzle-theory-and-thermodynamic-relations.md",
        "equations": ["3-30"],
        "printed_pages": "62",
        "supports": "ideal thrust coefficient"
      },
      {
        "url": "https://...",
        "title": "...",
        "accessed": "2026-12-25",
        "supports": "..."
      }
    ]
  }

The shape of every sidecar is always checked. With --corpus-root, a directory
holding one subdirectory per slug, every artifact must exist and every equation
number must occur in it. A slug that is absent from the root is reported, not
failed: the corpora stay outside git and no machine holds all of them.
"""

import argparse
import json
import pathlib
import re
import sys

REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
SEARCHED = REPOSITORY / "Cosmos" / "Rust"


def sidecars():
    for path in sorted(SEARCHED.rglob("*citations.json")):
        if "target" not in path.parts and "node_modules" not in path.parts:
            yield path


def equation_occurs(tag, text):
    escaped = re.escape(tag)
    return re.search(r"\\tag\{\s*" + escaped + r"\s*\}|\(\s*" + escaped + r"\s*\)", text)


def check(path, corpus_root):
    failures, absent = [], set()
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        return [f"not JSON: {error}"], absent
    if not record.get("module"):
        failures.append("no module")
    derivation = record.get("derivation")
    if not derivation or not (REPOSITORY / derivation).is_file():
        failures.append(f"derivation note not found: {derivation}")
    sources = record.get("sources") or []
    if not sources:
        failures.append("no sources")
    for index, source in enumerate(sources):
        where = f"source {index}"
        if not source.get("supports"):
            failures.append(f"{where}: says nothing about what it supports")
        if "url" in source:
            for field in ("title", "accessed"):
                if not source.get(field):
                    failures.append(f"{where}: no {field}")
            continue
        slug = source.get("slug")
        if not slug:
            failures.append(f"{where}: neither slug nor url")
            continue
        if not source.get("equations") and not source.get("printed_pages"):
            failures.append(f"{where}: neither equations nor printed_pages")
        if corpus_root is None or not source.get("artifact"):
            continue
        book = corpus_root / slug
        if not book.is_dir():
            absent.add(slug)
            continue
        artifact = book / source["artifact"]
        if not artifact.is_file():
            failures.append(f"{where}: no artifact {slug}/{source['artifact']}")
            continue
        text = artifact.read_text(errors="replace")
        for tag in source.get("equations", []):
            if not equation_occurs(tag, text):
                failures.append(f"{where}: equation {tag} not in {source['artifact']}")
    return failures, absent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus-root", type=pathlib.Path)
    parser.add_argument("--only", help="check sidecars whose path contains this")
    arguments = parser.parse_args()
    checked, failed, absent = 0, 0, set()
    for path in sidecars():
        name = str(path.relative_to(REPOSITORY))
        if arguments.only and arguments.only not in name:
            continue
        checked += 1
        failures, missing = check(path, arguments.corpus_root)
        absent |= missing
        if failures:
            failed += 1
            for failure in failures:
                print(f"{name}: {failure}")
    for slug in sorted(absent):
        print(f"not on this machine, so not resolved: {slug}")
    print(f"{checked} sidecars checked, {failed} failed")
    return 1 if failed or checked == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
