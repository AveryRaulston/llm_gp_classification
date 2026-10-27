"""Convert Weka ARFF files to CSV.

Dependency-free and streaming: the input is read line by line and rows are
written as they are parsed, so memory use stays flat regardless of file size.

Handles: quoted attribute names and values (single or double quotes, with
backslash escapes), nominal/numeric/string/date attributes, '%' comments,
'?' missing values, sparse instances ({index value, ...}), and trailing
instance weights ({w}). Relational (multi-instance) attributes are rejected.
"""

from __future__ import annotations

import csv
from pathlib import Path

# Escape sequences Weka writes inside quoted values.
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "%": "%"}

_NUMERIC_TYPES = {"numeric", "real", "integer"}
_SCALAR_TYPES = _NUMERIC_TYPES | {"string", "date"}


def _read_value(s: str, i: int, stops: str) -> tuple[str, bool, int]:
    """Read one value starting at s[i].

    Returns (value, was_quoted, index_after_value). Surrounding whitespace is
    skipped. An unquoted value ends at the first character found in `stops`.
    `was_quoted` matters because '?' means "missing" but "'?'" is a literal.
    """
    n = len(s)
    while i < n and s[i] in " \t":
        i += 1

    if i < n and s[i] in "'\"":
        quote = s[i]
        i += 1
        buf = []
        while i < n and s[i] != quote:
            if s[i] == "\\" and i + 1 < n:
                buf.append(_ESCAPES.get(s[i + 1], s[i + 1]))
                i += 2
            else:
                buf.append(s[i])
                i += 1
        if i >= n:
            raise ValueError("unterminated quoted value")
        i += 1  # skip closing quote
        while i < n and s[i] in " \t":
            i += 1
        return "".join(buf), True, i

    start = i
    while i < n and s[i] not in stops:
        i += 1
    return s[start:i].strip(), False, i


def _split_values(s: str) -> list[tuple[str, bool]]:
    """Split a comma-separated ARFF value list, honouring quotes and % comments."""
    values: list[tuple[str, bool]] = []
    i, n = 0, len(s)
    while True:
        value, quoted, i = _read_value(s, i, stops=",%")
        values.append((value, quoted))
        if i >= n or s[i] == "%":
            return values
        if s[i] != ",":
            raise ValueError(f"expected ',' at column {i + 1}")
        i += 1


def _parse_attribute(line: str) -> tuple[str, str, list[str] | None]:
    """Parse '@attribute <name> <type>' into (name, kind, nominal_labels)."""
    rest = line[len("@attribute"):]
    name, _, i = _read_value(rest, 0, stops=" \t{")
    spec = rest[i:].strip()

    if spec.startswith("{"):
        close = spec.rfind("}")
        if close == -1:
            raise ValueError("nominal specification is missing its closing '}'")
        labels = [v for v, _ in _split_values(spec[1:close])]
        return name, "nominal", labels

    kind = spec.split(None, 1)[0].lower() if spec else ""
    if kind == "relational":
        raise NotImplementedError("relational (multi-instance) attributes are not supported")
    if kind not in _SCALAR_TYPES:
        raise ValueError(f"unknown attribute type {spec!r}")
    return name, kind, None


def _parse_sparse(line: str, defaults: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Parse a sparse instance like '{0 5.1, 3 "abc"}' into a dense row."""
    row = list(defaults)
    i, n = 1, len(line)  # skip the opening '{'
    while True:
        while i < n and line[i] in " \t":
            i += 1
        if i < n and line[i] == "}":
            return row  # anything after (e.g. an instance weight) is ignored
        start = i
        while i < n and line[i].isdigit():
            i += 1
        if start == i:
            raise ValueError(f"expected an attribute index at column {i + 1}")
        idx = int(line[start:i])
        value, quoted, i = _read_value(line, i, stops=",}")
        row[idx] = (value, quoted)
        if i < n and line[i] == ",":
            i += 1
        elif not (i < n and line[i] == "}"):
            raise ValueError(f"expected ',' or '}}' at column {i + 1}")


def arff_to_csv(
    arff_path: str | Path,
    csv_path: str | Path | None = None,
    *,
    missing: str = "",
    encoding: str = "utf-8",
) -> Path:
    """Convert an ARFF file to CSV.

    Args:
        arff_path: Input .arff file.
        csv_path: Output path. Defaults to `arff_path` with a .csv suffix.
        missing: Text written for ARFF missing values ('?'). The default
            empty string is read as NaN by pandas.read_csv.
        encoding: Text encoding for both files.

    Returns:
        Path to the written CSV file.

    Values are passed through as text rather than parsed, so numbers keep
    their exact original representation; type inference is left to whatever
    reads the CSV.
    """
    arff_path = Path(arff_path)
    csv_path = Path(csv_path) if csv_path is not None else arff_path.with_suffix(".csv")

    names: list[str] = []
    kinds: list[str] = []
    labels: list[list[str] | None] = []
    defaults: list[tuple[str, bool]] = []
    in_data = False

    with arff_path.open(encoding=encoding) as src, csv_path.open(
        "w", newline="", encoding=encoding
    ) as dst:
        writer = csv.writer(dst)

        for lineno, raw in enumerate(src, start=1):
            line = raw.lstrip("\ufeff").strip()  # tolerate a UTF-8 BOM
            if not line or line.startswith("%"):
                continue

            try:
                if not in_data:
                    keyword = line.split(None, 1)[0].lower()
                    if keyword == "@attribute":
                        name, kind, nominal = _parse_attribute(line)
                        names.append(name)
                        kinds.append(kind)
                        labels.append(nominal)
                    elif keyword == "@data":
                        if not names:
                            raise ValueError("@data appears before any @attribute")
                        writer.writerow(names)
                        # Weka treats values omitted from a sparse row as internal
                        # value 0: the number 0, or the first label of a nominal.
                        # For string/date that is rarely meaningful, so emit missing.
                        # Defaults are flagged as quoted so they never read as '?'.
                        defaults = [
                            ("0", True) if k in _NUMERIC_TYPES
                            else (lab[0], True) if k == "nominal" and lab
                            else ("?", False)
                            for k, lab in zip(kinds, labels)
                        ]
                        in_data = True
                    elif keyword != "@relation":
                        raise ValueError(f"unexpected header line {line!r}")
                    continue

                if line.startswith("{"):
                    row = _parse_sparse(line, defaults)
                else:
                    row = _split_values(line)
                    # A dense row may end with an instance weight, e.g. '...,{0.5}'.
                    if (
                        len(row) == len(names) + 1
                        and not row[-1][1]
                        and row[-1][0].startswith("{")
                    ):
                        row.pop()
                    if len(row) != len(names):
                        raise ValueError(f"expected {len(names)} values, got {len(row)}")

                writer.writerow(missing if (v == "?" and not q) else v for v, q in row)

            except (ValueError, IndexError) as exc:
                raise ValueError(f"{arff_path}:{lineno}: {exc}") from exc

    return csv_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python arff_to_csv.py INPUT.arff [OUTPUT.csv]")
    print(arff_to_csv(*sys.argv[1:]))
