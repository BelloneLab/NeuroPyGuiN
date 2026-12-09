"""Run order of the preprocessing pipeline steps.

The Preprocessing tab lets users reorder the pipeline steps, and the CLI
accepts ``--step-order``. Not every order makes sense, because some steps
rewrite files that later steps read:

* **Locked head.** CatGT (or its extract-only pass), Kilosort and Kilosort
  postprocessing always run first and in that order. CatGT writes the binary
  Kilosort sorts, and postprocessing rewrites ``spike_times.npy``,
  ``spike_clusters.npy``, ``amplitudes.npy`` and ``pc_features.npy``, so any
  step that reads them must come after it.
* **Free tail.** Noise templates, mean waveforms, quality metrics, TPrime,
  py_bombcell and SLAy can run in any order, with one rule: Noise Templates
  looks templates up by cluster id and rewrites ``cluster_group.tsv``, so it
  cannot follow a SLAy merge (merged clusters get ids above every template).

The ecephys quality-metrics and mean-waveform modules are curation aware
(they map clusters to templates through ``spike_templates.npy``), and
py_bombcell is forced to recompute after a merge, so running SLAy before them
is valid and gives metrics for the merged units.

Everything here is pure Python (no Qt), so the GUI, the CLI and the worker
share one implementation and it can be unit tested directly.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

#: The order the pipeline has always run in. A config without a saved order
#: (older installs, ``--no-saved-settings``) runs exactly this.
DEFAULT_STEP_ORDER: Tuple[str, ...] = (
    "catgt",
    "catgt_extract_only",
    "kilosort",
    "kilosort_postproc",
    "noise_templates",
    "mean_waveforms",
    "quality_metrics",
    "tprime",
    "pybombcell",
    "slay",
)

#: Steps pinned to the top, in this order, whatever the user asks for.
LOCKED_STEPS: Tuple[str, ...] = DEFAULT_STEP_ORDER[:4]

#: Steps the user may reorder (everything after the locked head).
MOVABLE_STEPS: Tuple[str, ...] = DEFAULT_STEP_ORDER[4:]

#: Why each locked step cannot move (shown as a tooltip on its card).
LOCK_REASONS: Dict[str, str] = {
    "catgt": "CatGT writes the filtered binary that Kilosort sorts, so it always runs first.",
    "catgt_extract_only": "CatGT event extraction runs with CatGT, before sorting.",
    "kilosort": "Every step below reads Kilosort's output, so sorting always comes before them.",
    "kilosort_postproc": (
        "Postprocessing rewrites spike_times, spike_clusters, amplitudes and pc_features, "
        "so every step that reads them must come after it."
    ),
}

#: Pairwise rules for the movable steps: (must run first, must run later, why).
ORDER_RULES: Tuple[Tuple[str, str, str], ...] = (
    (
        "noise_templates",
        "slay",
        "Noise Templates looks templates up by cluster id and rewrites cluster_group.tsv, "
        "so it must run before SLAy can merge clusters.",
    ),
)

StepOrderInput = Union[str, Iterable[str], None]


def parse_step_order(order: StepOrderInput) -> List[str]:
    """Split a stored or typed order into step names, keeping their sequence.

    Accepts a list/tuple of names or a string separated by commas, spaces or
    ``>``. Names are stripped and lower-cased; nothing is validated here.
    """
    if order is None:
        return []
    if isinstance(order, str):
        parts = re.split(r"[,\s>]+", order)
    else:
        parts = [str(item) for item in order]
    return [part.strip().lower() for part in parts if part and part.strip()]


def normalize_step_order(order: StepOrderInput) -> List[str]:
    """Return a complete, valid run order built from ``order``.

    Lenient by design (QSettings and config files may hold old or hand-edited
    values): unknown names and duplicates are dropped, locked steps are put
    back at the top, missing movable steps are inserted where they sit in the
    default order, and any broken :data:`ORDER_RULES` pair is repaired by
    moving the "first" step to just before the "later" one.
    """
    seen: set[str] = set()
    movable: List[str] = []
    for name in parse_step_order(order):
        if name in MOVABLE_STEPS and name not in seen:
            seen.add(name)
            movable.append(name)

    # Insert each missing step right after its nearest default-order
    # predecessor that is already placed (or at the front when none is).
    for position, name in enumerate(MOVABLE_STEPS):
        if name in seen:
            continue
        insert_at = 0
        for previous in reversed(MOVABLE_STEPS[:position]):
            if previous in movable:
                insert_at = movable.index(previous) + 1
                break
        movable.insert(insert_at, name)
        seen.add(name)

    for first, later, _reason in ORDER_RULES:
        if movable.index(first) > movable.index(later):
            movable.remove(first)
            movable.insert(movable.index(later), first)

    return list(LOCKED_STEPS) + movable


def step_order_problems(order: StepOrderInput) -> List[str]:
    """Explain why a user-typed order is not acceptable (empty list = fine).

    Strict counterpart of :func:`normalize_step_order` for the command line:
    a typo or an impossible order must fail loudly instead of being repaired
    silently. Partial orders are allowed (missing steps keep their default
    place), and locked steps may be listed as long as they stay in their
    fixed order ahead of every movable step.
    """
    names = parse_step_order(order)
    problems: List[str] = []
    unknown = [name for name in names if name not in DEFAULT_STEP_ORDER]
    if unknown:
        problems.append(
            f"Unknown step(s): {', '.join(unknown)}. Valid steps: {', '.join(DEFAULT_STEP_ORDER)}."
        )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        problems.append(f"Listed more than once: {', '.join(duplicates)}.")
    known = [name for name in names if name in DEFAULT_STEP_ORDER]

    locked_listed = [name for name in known if name in LOCKED_STEPS]
    expected_locked = [name for name in LOCKED_STEPS if name in locked_listed]
    first_movable = next((i for i, name in enumerate(known) if name in MOVABLE_STEPS), len(known))
    late_locked = [name for name in known[first_movable:] if name in LOCKED_STEPS]
    if locked_listed != expected_locked or late_locked:
        problems.append(
            f"{', '.join(LOCKED_STEPS)} always run first, in that order; "
            "only the steps after them can be reordered."
        )

    for first, later, reason in ORDER_RULES:
        if first in known and later in known and known.index(first) > known.index(later):
            problems.append(f"{first} must run before {later}: {reason}")
    return problems


def runnable_order(order: StepOrderInput, enabled: Mapping[str, bool]) -> List[str]:
    """The steps that will actually run, in run order.

    ``enabled`` maps step name to whether it is switched on (missing = off).
    """
    return [step for step in normalize_step_order(order) if bool(enabled.get(step, False))]


def can_move_step(order: Sequence[str], step: str, delta: int) -> Tuple[bool, str]:
    """Whether ``step`` may move ``delta`` places (-1 up, +1 down) in ``order``.

    Returns ``(allowed, reason)``; ``reason`` explains a refusal (or is empty).
    ``order`` is normalized first, so any stored value can be passed.
    """
    current = normalize_step_order(order)
    if step not in current:
        return False, f"Unknown step {step!r}."
    if step in LOCKED_STEPS:
        return False, LOCK_REASONS.get(step, "This step has a fixed place.")
    index = current.index(step)
    target = index + int(delta)
    if target < len(LOCKED_STEPS):
        return False, "The steps above are fixed: CatGT, Kilosort and postprocessing always run first."
    if target >= len(current):
        return False, "This step already runs last."
    candidate = list(current)
    candidate[index], candidate[target] = candidate[target], candidate[index]
    for first, later, reason in ORDER_RULES:
        if candidate.index(first) > candidate.index(later):
            return False, reason
    return True, ""


def move_step(order: Sequence[str], step: str, delta: int) -> List[str]:
    """Return a new order with ``step`` moved ``delta`` places, if allowed.

    An illegal move returns the normalized order unchanged.
    """
    current = normalize_step_order(order)
    allowed, _reason = can_move_step(current, step, delta)
    if not allowed:
        return current
    index = current.index(step)
    target = index + int(delta)
    current[index], current[target] = current[target], current[index]
    return current


def can_place_step(order: Sequence[str], step: str, index: int) -> Tuple[bool, str]:
    """Whether ``step`` may be dropped at position ``index`` of ``order``.

    Drag-and-drop counterpart of :func:`can_move_step`: ``index`` is the
    0-based place the step would take in the resulting order (indices past
    the end mean "last"). Returns ``(allowed, reason)``; ``reason`` explains a
    refusal (or is empty). ``order`` is normalized first.
    """
    current = normalize_step_order(order)
    if step not in current:
        return False, f"Unknown step {step!r}."
    if step in LOCKED_STEPS:
        return False, LOCK_REASONS.get(step, "This step has a fixed place.")
    if int(index) < len(LOCKED_STEPS):
        return False, "The steps above are fixed: CatGT, Kilosort and postprocessing always run first."
    others = [name for name in current if name != step]
    index = min(int(index), len(others))
    candidate = others[:index] + [step] + others[index:]
    for first, later, reason in ORDER_RULES:
        if candidate.index(first) > candidate.index(later):
            return False, reason
    return True, ""


def place_step(order: Sequence[str], step: str, index: int) -> List[str]:
    """Return a new order with ``step`` dropped at position ``index``, if allowed.

    An illegal drop returns the normalized order unchanged.
    """
    current = normalize_step_order(order)
    allowed, _reason = can_place_step(current, step, index)
    if not allowed:
        return current
    others = [name for name in current if name != step]
    index = min(int(index), len(others))
    return others[:index] + [step] + others[index:]


def format_step_order(order: StepOrderInput) -> str:
    """Comma-separated normalized order, the form stored in QSettings."""
    return ",".join(normalize_step_order(order))


def step_runs_before(order: StepOrderInput, first: str, later: str) -> Optional[bool]:
    """True when ``first`` runs before ``later`` in ``order`` (None if unknown)."""
    current = normalize_step_order(order)
    if first not in current or later not in current:
        return None
    return current.index(first) < current.index(later)
