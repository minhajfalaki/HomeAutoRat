"""The part of JSON Schema that docs/house/*.schema.json uses, so that the checker needs no further package. Compared with the jsonschema package by tests/test_house_check.py where that is installed."""
from __future__ import annotations

import re

TYPES = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list), "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool), "null": lambda v: v is None,
         "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "integer": lambda v: isinstance(v, int) and not isinstance(v, bool) or isinstance(v, float) and v.is_integer()}
KNOWN = {"$ref", "$defs", "$schema", "title", "description", "type", "enum", "const", "not", "anyOf", "oneOf", "if", "then", "properties", "patternProperties", "additionalProperties", "required", "items", "prefixItems",
         "minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum", "minLength", "pattern"}


def same(a, b) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def errors(v, s: dict, root: dict | None = None, at: str = "") -> list[tuple[str, str]]:
    """[(place, what is wrong)], empty if v fits."""
    root = root or s; out = []
    if set(s) - KNOWN:
        raise ValueError(f"schema words not supported: {set(s) - KNOWN}")
    sub = lambda x, t, p=at: errors(x, t, root, p)
    if "$ref" in s: out += sub(v, root["$defs"][s["$ref"].rsplit("/", 1)[1]])
    if "type" in s and not TYPES[s["type"]](v): return out + [(at, f"has to be of type {s['type']}, is {v!r:.60}")]
    if "enum" in s and not any(same(v, e) for e in s["enum"]): out.append((at, f"is {v!r:.60}, allowed: {', '.join(map(str, s['enum']))}"))
    if "const" in s and not same(v, s["const"]): out.append((at, f"has to be {s['const']!r}, is {v!r:.60}"))
    if "not" in s and not sub(v, s["not"]): out.append((at, f"must not be {v!r:.60}"))
    if "anyOf" in s:
        e = [sub(v, t) for t in s["anyOf"]]
        if all(e): out += e[0]
    if "oneOf" in s:
        e = [sub(v, t) for t in s["oneOf"]]; ok = sum(not x for x in e)
        if ok != 1: out += min(e, key=len) if not ok else [(at, "fits more than one form")]
    if "if" in s and not sub(v, s["if"]): out += sub(v, s.get("then", {}))
    if isinstance(v, dict):
        P, Q = s.get("properties", {}), s.get("patternProperties", {})
        out += [(at, f"field '{k}' is missing") for k in s.get("required", []) if k not in v]
        for k, x in v.items():
            p = f"{at}.{k}" if at else str(k); hit = [t for q, t in Q.items() if re.search(q, str(k))]
            if k in P: out += sub(x, P[k], p)
            for t in hit: out += sub(x, t, p)
            if k not in P and not hit and s.get("additionalProperties") is False: out.append((at, f"unknown field '{k}' (own fields start with x_)"))
    if isinstance(v, list):
        pre = s.get("prefixItems", [])
        name = lambda i: f"{at}[{v[i]['name']}]" if isinstance(v[i], dict) and isinstance(v[i].get("name"), str) else f"{at}[{i}]"
        for i, x in enumerate(v): out += sub(x, pre[i] if i < len(pre) else s.get("items", {}), name(i))
        if len(v) < s.get("minItems", 0): out.append((at, f"needs at least {s['minItems']} entries, has {len(v)}"))
        if len(v) > s.get("maxItems", 1e9): out.append((at, f"may have at most {s['maxItems']} entries, has {len(v)}"))
    if TYPES["number"](v):
        if v < s.get("minimum", v) or v > s.get("maximum", v) or "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]: out.append((at, f"value {v} is out of range"))
    if isinstance(v, str) and (len(v) < s.get("minLength", 0) or "pattern" in s and not re.search(s["pattern"], v)): out.append((at, f"{v!r:.60} is not a valid name" if "pattern" in s else "is empty"))
    return list(dict.fromkeys(out))
