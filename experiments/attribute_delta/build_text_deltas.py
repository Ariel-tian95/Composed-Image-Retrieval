"""Text-only differences. The parser accepts reference evidence and captions only."""

import itertools
import re

import numpy as np

from .core import check, save, unit


def clean(s):
    return re.sub(r"[-\s]+", " ", str(s).lower()).strip()


def canonical(a, v, cfg):
    v = clean(v)
    if v in ("none", "unknown", "unspecified", "n/a", ""):
        return None
    for k, aliases in cfg["states"].get(a, {}).items():
        if v in [clean(k), *aliases]:
            return k
    return v


SLEEVE_RELATIVE = re.compile(
    r"\b(?:(longer|shorter) (?:length )?sleeves?|sleeves? (?:are |is |should be |look |a bit )*(longer|shorter))\b"
)
NEGATED = r"\b(?:no|not|without|same|keep|except|never|unchanged|less|more|darker|lighter|brighter|rather than|isn't|doesn't|don't|remove|instead(?! of))\b"
EXCLUDED = r"\b(?:green|pink|purple|orange|yellow|brown|grey|gray|gold|silver|navy|beige|maroon|multi|multicolor|dark|light|stripes?|floral|pockets?|writing|letters?|graphic|lace|three quarter|3/4|puff|bell|cap sleeves?|striped|polka|trim|logo|print|pattern|buttons?|dots?)\b"


def parse_detail(captions, reference, cfg):
    """Only reference evidence and caption strings cross this boundary."""
    text = clean(" ; ".join(captions))
    hits = {}
    patterns = {}
    for a, states in cfg["states"].items():
        aliases = {clean(v): k for k, vs in states.items() for v in [k, *vs]}
        pattern = (
            r"\b("
            + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
            + r")\b"
        )
        patterns[a] = pattern, aliases
        matches = {aliases[m] for m in re.findall(pattern, text)}
        if matches:
            hits[a] = matches
    relative = list(SLEEVE_RELATIVE.finditer(text))
    comparatives = re.findall(r"\b(?:longer|shorter)\b", text)
    fields = set(hits)
    if relative or re.search(r"\bsleeves?\b", text):
        fields.add("sleeve")
    if re.search(r"\b(?:neck|neckline|collar)\b", text):
        fields.add("neckline")
    if re.search(
        r"\b(?:colou?r|green|yellow|pink|purple|orange|grey|gray|brown|navy)\b", text
    ):
        fields.add("color")
    attr = (
        next(iter(fields))
        if len(fields) == 1
        else ("multiple" if fields else "unknown")
    )
    kind = (
        "relative"
        if comparatives
        else (
            "explicit_pair"
            if re.search(r"\b(from|instead of)\b", text)
            else ("absolute" if hits else "other")
        )
    )
    record = reference.get(attr)
    if isinstance(record, str):
        record = {"label": record, "source": "verified_reference", "reliable": True}
    record = record or {}
    old = canonical(attr, record.get("label"), cfg)
    source = record.get("source", "unavailable")
    confidence = record.get("confidence")
    reliable = record.get("reliable", False) and old in cfg["states"].get(attr, {})
    if source == "step5b":
        reliable = (
            reliable
            and confidence is not None
            and confidence >= cfg["confidence"]
            and record.get("margin", 0) >= cfg["margin"]
        )

    def result(reason=None, new=None):
        return {
            "attribute": attr,
            "modification_type": kind,
            "reference_source": source,
            "reference_confidence": confidence,
            "reference_state": old,
            "supported": reason is None,
            "skip_reason": reason,
            "change": (attr, old, new) if reason is None else None,
        }

    if re.search(NEGATED, text):
        return result("negation_or_keep")
    if len(fields) > 1:
        return result("multiple_attributes")
    if re.search(EXCLUDED, text):
        return result("unmodeled_modifier")
    if comparatives:
        if not relative or len(relative) != len(comparatives):
            return result("unbound_comparative")
        if len(set(comparatives)) != 1:
            return result("conflicting_order")
        order = comparatives[0]
        kind = "sleeve_" + order
        # Accept only isolated sleeve statements in both captions.
        rest = SLEEVE_RELATIVE.sub(" ", text)
        rest = re.sub(r"\b(?:long|short) sleeve(?:s|d)?\b", " ", rest)
        retained = bool(re.search(r"\bstill has sleeves\b", rest))
        rest = re.sub(r"\bstill has sleeves\b", " ", rest)
        if re.sub(
            r"\b(?:it|the|a|has|have|with|is|are|and|make|its|this|shirt|dress|top|tee|should|be|slightly|much|bit)\b|[\s.,;!]",
            "",
            rest,
        ):
            return result("other_modification")
        if not reliable:
            return result("unreliable_reference" if record else "missing_reference")
        named = hits.get("sleeve", set())
        if order == "longer" and old == "short-sleeved":
            new = "long-sleeved"
        elif (
            order == "shorter"
            and old == "long-sleeved"
            and (retained or named == {"short-sleeved"})
        ):
            new = "short-sleeved"
        else:
            return result("ambiguous_or_impossible_order")
        if named and named != {new}:
            return result("conflicting_state")
        return result(new=new)
    if not hits:
        return result("no_modeled_change")
    pattern, aliases = patterns[attr]
    states = hits[attr]
    pairs = set()
    for rx, rev in [
        (r"\bfrom " + pattern + r" to " + pattern, False),
        (pattern + r" instead of " + pattern, True),
    ]:
        for x, y in re.findall(rx, text):
            pair = (aliases[x], aliases[y])
            pairs.add(pair[::-1] if rev else pair)
    if len(pairs) == 1:
        before, new = pairs.pop()
        if states != {before, new} or (reliable and old != before):
            return result("conflicting_state")
        old, source, confidence = before, "explicit_caption", None
    elif len(states) == 1 and kind == "absolute":
        if not reliable:
            return result("unreliable_reference" if record else "missing_reference")
        new = next(iter(states))
    else:
        return result("ambiguous_states")
    if old == new:
        return result("no_change")
    return result(new=new)


def parse(captions, reference, cfg):
    return parse_detail(captions, reference, cfg)["change"]


def differences(old, new):
    check(old.shape == new.shape and old.ndim == 2, "template mismatch")
    d = unit(new) - unit(old)
    check(
        np.all(np.linalg.norm(d, axis=1) > 1e-8) and np.linalg.norm(d.mean(0)) > 1e-8,
        "zero difference",
    )
    return d


def build(store, encoder):
    cfg = store.cfg
    prompts = {
        (v, i): t.format(state=v)
        for states in cfg["states"].values()
        for v in states
        for i, t in enumerate(cfg["templates"])
    }
    strings = list(dict.fromkeys(prompts.values()))
    mat = store.cache(
        "templates",
        strings,
        lambda: {"text": encoder.text(strings)},
        {"text": (len(strings), store.space["dim"])},
    )["text"]
    lut = dict(zip(strings, mat))

    def features(v):
        return np.stack([lut[prompts[v, i]] for i in range(len(cfg["templates"]))])

    keys = [
        (a, x, y)
        for a, states in cfg["states"].items()
        for x, y in itertools.permutations(states, 2)
    ]

    def compute():
        d = np.stack([differences(features(x), features(y)) for _, x, y in keys])
        return {"delta_templates": d, "delta_mean": d.mean(1)}

    bank = store.cache(
        "directions",
        [keys, strings],
        compute,
        {
            "delta_templates": (len(keys), len(cfg["templates"]), store.space["dim"]),
            "delta_mean": (len(keys), store.space["dim"]),
        },
    )
    ds = dict(zip(keys, bank["delta_templates"]))
    save(
        store.out / "directions.json",
        [
            {
                "key": k,
                "template_norms": np.linalg.norm(d, axis=1),
                "mean_norm": float(np.linalg.norm(d.mean(0))),
            }
            for k, d in ds.items()
        ],
    )
    return ds
