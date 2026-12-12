"""Lossless JSON table encoding for repeated evidence rows; never truncates evidence."""

import json

VERSION = "columnar-evidence-v1"
INSTRUCTIONS = """
Evidence may use lossless columnar tables: {"$table":{"columns":[...],"rows":[...]}}.
Each row's cells follow the named column order. Nested tables follow the same rule.
No measurements or precision were removed. A $object encodes literal key/value pairs.
Use the evidence IDs in these rows exactly as you would in ordinary JSON objects.
"""


def compact(value):
    if isinstance(value, dict):
        if set(value) & {"$table", "$object"}:
            return {"$object": [[k, compact(v)] for k, v in value.items()]}
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) > 1 and all(isinstance(v, dict) for v in value):
            columns = list(value[0])
            if columns and all(set(v) == set(columns) for v in value):
                table = {
                    "$table": {
                        "columns": columns,
                        "rows": [[compact(v[k]) for k in columns] for v in value],
                    }
                }
                plain = [compact(v) for v in value]
                if len(json.dumps(table)) < len(json.dumps(plain)):
                    return table
                return plain
        return [compact(v) for v in value]
    return value


def expand(value):
    if isinstance(value, dict):
        if set(value) == {"$object"}:
            return {k: expand(v) for k, v in value["$object"]}
        if set(value) == {"$table"}:
            table = value["$table"]
            return [
                dict(zip(table["columns"], (expand(v) for v in row), strict=True))
                for row in table["rows"]
            ]
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value
