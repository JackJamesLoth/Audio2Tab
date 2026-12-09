"""Measure-layer helpers vendored from guitar-tablature-transcription (`src/data/components/measure_tokens.py`).

Kept behaviourally identical to the GTT originals so that Audio2Tab and GTT score full songs and chunks on the
same footing: `score_stream` removes `new_measure` tokens and merges a note tied across a barline back into the
note it continues, so a held note counts once in the note metrics.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from train import is_note_token

NEW_MEASURE_TOKEN = "new_measure"
MEASURE_TOKEN_PREFIX = "measure:"
TIE_TOKEN = "nfx:tie"
REST_TOKEN = "rest"
WAIT_PREFIX = "wait:"


def is_measure_token(token: str) -> bool:
    return token == NEW_MEASURE_TOKEN or token.startswith(MEASURE_TOKEN_PREFIX)


def is_param_token(token: str) -> bool:
    return token.startswith("param:")


def wait_ticks(token: str) -> Optional[int]:
    if not token.startswith(WAIT_PREFIX):
        return None
    try:
        return int(token[len(WAIT_PREFIX) :])
    except ValueError:
        return None


def total_ticks(tokens: Sequence[str]) -> int:
    return sum(wait_ticks(token) or 0 for token in tokens)


def _note_string(token: str) -> Optional[int]:
    try:
        tail = token[token.index("note:") + len("note:") :]
        return int(tail.split(":")[0][1:])
    except (ValueError, IndexError):
        return None


@dataclass
class _Group:
    """One event and the tokens attached to it (a note with its `nfx:`/`param:` tail)."""

    kind: str  # "note" | "rest" | "bfx" | "measure" | "other"
    head: str
    attached: List[str] = field(default_factory=list)
    dropped: bool = False

    @property
    def tokens(self) -> List[str]:
        return [self.head, *self.attached]

    @property
    def nfx_tokens(self) -> set:
        return {token for token in self.attached if token.startswith("nfx:")}

    @property
    def is_tied(self) -> bool:
        return TIE_TOKEN in self.attached


@dataclass
class _Position:
    """The events sharing one point in time, plus the `wait` token that ends it."""

    groups: List[_Group] = field(default_factory=list)
    wait: Optional[str] = None

    def has_kind(self, kind: str) -> bool:
        return any(group.kind == kind and not group.dropped for group in self.groups)

    def notes(self) -> List[_Group]:
        return [group for group in self.groups if group.kind == "note" and not group.dropped]

    def opens_measure(self) -> bool:
        return any(group.head == NEW_MEASURE_TOKEN for group in self.groups)


def _parse_positions(tokens: Sequence[str]) -> List[_Position]:
    positions: List[_Position] = []
    current = _Position()
    open_group: Optional[_Group] = None

    for token in tokens:
        if token.startswith(WAIT_PREFIX):
            current.wait = token
            positions.append(current)
            current = _Position()
            open_group = None
            continue

        if is_param_token(token):
            if open_group is not None:
                open_group.attached.append(token)
            else:
                open_group = _Group("other", token)
                current.groups.append(open_group)
            continue

        if token.startswith("nfx:"):
            if open_group is not None and open_group.kind == "note":
                open_group.attached.append(token)
            else:
                open_group = _Group("other", token)
                current.groups.append(open_group)
            continue

        if token.startswith("bfx:"):
            open_group = _Group("bfx", token)
        elif is_note_token(token):
            open_group = _Group("note", token)
        elif token == REST_TOKEN or token.endswith(":rest"):
            open_group = _Group("rest", token)
        elif is_measure_token(token):
            open_group = _Group("measure", token)
        else:
            open_group = _Group("other", token)
        current.groups.append(open_group)

    positions.append(current)
    return positions


def _continues_across_barline(group: _Group, sounding: Dict[int, _Group]) -> bool:
    string = _note_string(group.head)
    if string is None:
        return False
    origin = sounding.get(string)
    if origin is None or origin.head != group.head:
        return False
    return (group.nfx_tokens - {TIE_TOKEN}).issubset(origin.nfx_tokens)


def strip_measure_tokens(tokens: Sequence[str]) -> List[str]:
    """Remove measure tokens and merge away the ties a barline forced.

    Never raises: it also runs over raw model output. On an unexpected failure it falls back to dropping the
    measure tokens and nothing else.
    """
    try:
        return _strip_measure_tokens(tokens)
    except Exception:
        return [token for token in tokens if not is_measure_token(token)]


def _strip_measure_tokens(tokens: Sequence[str]) -> List[str]:
    positions = _parse_positions(list(tokens))
    sounding: Dict[int, _Group] = {}

    for position in positions:
        tied = [group for group in position.notes() if group.is_tied]
        fresh = [group for group in position.notes() if not group.is_tied]

        barline_only = (
            position.opens_measure()
            and tied
            and not fresh
            and not position.has_kind("rest")
            and not position.has_kind("bfx")
        )
        if barline_only and all(_continues_across_barline(group, sounding) for group in tied):
            for group in tied:
                group.dropped = True
        else:
            for group in tied:
                string = _note_string(group.head)
                if string is not None:
                    sounding[string] = group

        for group in position.groups:
            if group.dropped:
                continue
            if group.kind == "rest":
                sounding.clear()
            elif group.kind == "note" and not group.is_tied:
                string = _note_string(group.head)
                if string is not None:
                    sounding[string] = group

        position.groups = [group for group in position.groups if not group.dropped and group.kind != "measure"]

    stripped: List[str] = []
    for position in positions:
        for group in position.groups:
            stripped.extend(group.tokens)
        if position.wait is not None:
            stripped.append(position.wait)
    return stripped


def sounding_notes(tokens: Sequence[str], initial: Optional[Dict[int, str]] = None) -> Dict[int, str]:
    """Return the note still ringing on each string at the end of a stream (string number -> note token)."""
    sounding: Dict[int, str] = dict(initial or {})
    for position in _parse_positions(list(tokens)):
        for group in position.groups:
            if group.kind == "rest":
                sounding.clear()
            elif group.kind == "note":
                string = _note_string(group.head)
                if string is not None:
                    sounding[string] = group.head
    return sounding


def drop_incompatible_ties(tokens: Sequence[str], sounding: Dict[int, str]) -> List[str]:
    """Delete ties that continue a note nothing is holding, keeping the note itself."""
    try:
        return _drop_incompatible_ties(tokens, sounding)
    except Exception:
        return list(tokens)


def _drop_incompatible_ties(tokens: Sequence[str], sounding: Dict[int, str]) -> List[str]:
    held = dict(sounding)
    repaired: List[str] = []

    for position in _parse_positions(list(tokens)):
        for group in position.groups:
            string = _note_string(group.head) if group.kind == "note" else None
            if group.is_tied and held.get(string) != group.head:
                repaired.extend(token for token in group.tokens if token != TIE_TOKEN)
            else:
                repaired.extend(group.tokens)

            if group.kind == "rest":
                held.clear()
            elif string is not None:
                held[string] = group.head

        if position.wait is not None:
            repaired.append(position.wait)

    return repaired


def score_stream(text: str) -> str:
    """Return a reference or prediction as the string the metrics score, with the measure layer removed."""
    return " ".join(strip_measure_tokens([token for token in str(text).split() if token]))
