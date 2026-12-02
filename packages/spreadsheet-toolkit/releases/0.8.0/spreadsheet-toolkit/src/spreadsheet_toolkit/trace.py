"""Trace dependencies among spreadsheet formulas.

Python port of the Wolfram Language function ``SpreadsheetTrace`` 2.0.0 by
Daniele Gregori, the Tracing section of the package
``DanieleGregori`SpreadsheetToolkit```. The definitions follow the Wolfram
ones, with their names in snake case; the globals that the Wolfram code sets
in the ``Block`` of the main function are here the attributes of a
``_Tracer``.

The output closely mirrors that of the Wolfram Language ``Trace``, cut before
the spreadsheet evaluations occur: a cell with dependencies gives
``[cell, formula, subtraces...]`` and any other cell ``[cell, value]``.
"""

from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from typing import Any, NamedTuple

from spreadsheet_toolkit.conversion import _column_letters
from spreadsheet_toolkit.importing import spreadsheet_import

# ===========================================================================
# Output expressions
# ===========================================================================


class Missing:
    """A reference that cannot be resolved (``Missing[reason]``).

    The reason is ``"UnknownSheet"`` for a sheet that is not in the workbook
    and ``"UnknownName"`` for a name that is not defined.
    """

    __slots__ = ("reason",)

    def __init__(self, reason: str):
        self.reason = reason

    def __eq__(self, other):
        return isinstance(other, Missing) and other.reason == self.reason

    def __hash__(self):
        return hash((Missing, self.reason))

    def __repr__(self):
        return f"Missing({self.reason!r})"


class _Aborted:
    """The value of the cells left untraced by ``max_steps`` (``$Aborted``)."""

    __slots__ = ()

    def __repr__(self):
        return "$Aborted"

    def __reduce__(self):
        return "ABORTED"


ABORTED = _Aborted()


class FormalS:
    """The symbol ``s[k]`` of a shared sub-trace (``\\[FormalS][k]``)."""

    __slots__ = ("index",)

    def __init__(self, index: int):
        self.index = index

    def __eq__(self, other):
        return isinstance(other, FormalS) and other.index == self.index

    def __hash__(self):
        return hash((FormalS, self.index))

    def __repr__(self):
        return f"s[{self.index}]"


class ConditionalExpression(NamedTuple):
    """A trace written with symbols for its shared sub-traces.

    Mirrors ``ConditionalExpression[expr, s[1] == ... && s[2] == ...]``:
    ``expr`` is the trace, where each shared sub-trace is a :class:`FormalS`,
    and ``condition`` maps each symbol to its sub-trace, in order of first
    appearance.
    """

    expr: Any
    condition: dict


class _Ref:
    """``ref[k, label]``: the cell with dependencies number ``k``, as written at one place."""

    __slots__ = ("k", "label")

    def __init__(self, k: int, label: str):
        self.k = k
        self.label = label


class _Unresolved(NamedTuple):
    """``unresolved[label, why]``: a reference the parser could not resolve."""

    label: str
    why: str


class _Open:
    """A cell with dependencies while its references are traced."""

    __slots__ = ("k", "label", "si", "parse", "node")

    def __init__(self, k: int, label: str, si: int, parse, node: list):
        self.k = k
        self.label = label
        self.si = si
        self.parse = parse
        self.node = node


# ===========================================================================
# Resolution
# ===========================================================================

# --- Cell resolution -------------------------------------------------------

_ADDRESS_RE = re.compile(r"\$?([^\W\d_]+)\$?(\d+)")


def _ind2pos(cell: str) -> tuple:
    """Cell address -> (row, column): ``B78`` -> ``(78, 2)`` (``ssInd2Pos``).

    Absolute references are read too. Letters are read in upper case, as
    Excel does (the Wolfram code reads upper-case letters only, which the
    references of a formula always are).
    """
    letters, row = _ADDRESS_RE.fullmatch(cell).groups()
    column = 0
    for char in letters.upper():
        column = 26 * column + ord(char) - 64
    return (int(row), column)


# column number -> letters, 28 -> AB (pos2SsInd)
_pos2ind = _column_letters


# --- Sheet resolution ------------------------------------------------------


def _split(string: str, separator: str) -> list:
    """``StringSplit[string, separator]``: without the empty strings at the two ends."""
    parts = string.split(separator)
    start, end = 0, len(parts)
    while start < end and parts[start] == "":
        start += 1
    while end > start and parts[end - 1] == "":
        end -= 1
    return parts[start:end]


def sheet_name(s: str) -> str:
    """Sheet name without quotes: ``'O''Brien'`` -> ``O'Brien`` (``sheetName``).

    Formulas quote a name only when needed, so quoted and plain forms are
    compared this way.
    """
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def quote_sheet(s: str) -> str:
    """Sheet name quoted as in formulas: ``O'Brien`` -> ``'O''Brien'`` (``quoteSheet``)."""
    return "'" + sheet_name(s).replace("'", "''") + "'"


# --- Cross-sheet resolution ------------------------------------------------


def clean_cell_ref(cell: str) -> str:
    """The cell without its sheet (``cleanCellRef``)."""
    if "!" in cell:
        parts = _split(cell, "!")
        return parts[-1] if parts else ""
    return cell


# ===========================================================================
# Parsing
# ===========================================================================

# --- Main patterns ---------------------------------------------------------

# a column: optional $ and at most 3 letters (last column XFD), so Tasso1 or ATAN2 are not cells
_COL = r"\$?[^\W\d_]{1,3}"

# a cell: column, optional $, row
_CELL = _COL + r"\$?\d+"

# argument of spreadsheet_trace: a cell, optionally with its sheet
CELL_GEN_RE = re.compile(r"(?:.+!)?" + _CELL, re.DOTALL)

# word: function or defined name, plain sheet name, number, TRUE, ...
_WORD = r"[\w.]+"

# quoted sheet name, '' escapes an apostrophe
_QUOTED = r"'(?:[^']|'')+'"

# sheet as written before "!": 'any name', plain name, or a 3D span Jan:Mar
_SHEET = rf"(?:{_QUOTED}|{_WORD}(?::{_WORD})?)"


# --- Range expansion -------------------------------------------------------


def range_cells(a: str, b: str) -> list:
    """Cells of the range a:b, row by row: ``B2:C3`` -> B2, C2, B3, C3 (``rangeCells``)."""
    (ra, ca), (rb, cb) = _ind2pos(a.replace("$", "")), _ind2pos(b.replace("$", ""))
    # min and max since Excel is not sensitive to the order of the corners
    columns = [_pos2ind(c) for c in range(min(ca, cb), max(ca, cb) + 1)]
    return [col + str(r) for r in range(min(ra, rb), max(ra, rb) + 1) for col in columns]


def column_cells(a: str, b: str, nr: int) -> list:
    """Cells of the columns a:b down to row nr, column by column (``columnCells``).

    ``A:B`` -> A1, ..., Anr, B1, ..., Bnr.
    """
    ca = _ind2pos(a.replace("$", "") + "1")[1]
    cb = _ind2pos(b.replace("$", "") + "1")[1]
    return [
        _pos2ind(c) + str(r)
        for c in range(min(ca, cb), max(ca, cb) + 1)
        for r in range(1, nr + 1)
    ]


# --- Formula parser --------------------------------------------------------


@lru_cache(maxsize=16)
def _parse_rules(names: tuple = ()):
    """The references, tried in this order at each position of the formula.

    ``refRules`` and, with defined names, ``parseRules[]``: the two rules for
    the names, written ``Sheet!name`` or ``name``, come after the first three.
    Built once for the names of a trace and kept (the pattern is compiled).
    """
    rules = [
        # Sheet!A1:B2, Sheet!A:C, Sheet!A1
        rf"(?P<cells_p>(?P<p1>{_SHEET})!(?P<a1>{_CELL}):(?:{_SHEET}!)?(?P<b1>{_CELL})\b)",
        rf"(?P<columns_p>(?P<p2>{_SHEET})!(?P<a2>{_COL}):(?:{_SHEET}!)?(?P<b2>{_COL})\b)",
        rf"(?P<cell_p>(?P<p3>{_SHEET})!(?P<c3>{_CELL})\b)",
    ]
    if names:
        nm = "|".join(re.escape(n) for n in names)
        rules += [
            rf"(?P<name_p>(?P<p4>{_SHEET})!(?P<n4>{nm})\b)",
            rf"(?P<name>(?P<n5>{nm})\b)",
        ]
    rules += [
        # A1:B2, A:C, A1 on the formula's sheet
        rf"(?P<cells>(?P<a6>{_CELL}):(?P<b6>{_CELL})\b)",
        rf"(?P<columns>(?P<a7>{_COL}):(?P<b7>{_COL})\b)",
        rf"(?P<cell>(?P<c8>{_CELL})\b)",
        # anything else is skipped whole: numbers, TRUE, sheet-prefixed items that are
        # not cells, ...
        rf"(?P<skip>{_WORD}|{_QUOTED})",
    ]
    return re.compile("|".join(rules))


def _reference(match) -> tuple:
    """The reference found by a rule: (type, sheet, first, last) or ("name", sheet, name)."""
    rule = match.lastgroup
    if rule == "cell":
        return ("cells", "", match["c8"], match["c8"])
    if rule == "cells":
        return ("cells", "", match["a6"], match["b6"])
    if rule == "cell_p":
        return ("cells", match["p3"], match["c3"], match["c3"])
    if rule == "cells_p":
        return ("cells", match["p1"], match["a1"], match["b1"])
    if rule == "name":
        return ("name", "", match["n5"])
    if rule == "name_p":
        return ("name", match["p4"], match["n4"])
    if rule == "columns":
        return ("columns", "", match["a7"], match["b7"])
    if rule == "columns_p":
        return ("columns", match["p2"], match["a2"], match["b2"])
    return ()


# text in double quotes and function names are dropped, keeping quoted sheet names whole
_DROP_RE = re.compile(rf"(?P<quoted>{_QUOTED})|(?P<text>\"[^\"]*\")|{_WORD}\(")


def _drop(match) -> str:
    if match["quoted"] is not None:
        return match["quoted"]
    return "" if match["text"] is not None else "("


# reference of a defined name: Sheet!A1:B2, Sheet!A1
_NAME_RANGE_RE = re.compile(rf"(?P<p>{_SHEET})!(?P<a>{_CELL}):(?P<b>{_CELL})")
_NAME_CELL_RE = re.compile(rf"(?P<p>{_SHEET})!(?P<a>{_CELL})")


# ===========================================================================
# The globals of a trace
# ===========================================================================


class _Tracer:
    """The globals of a trace, read by the parser and the tracing functions.

    ss_sheets: the sheets as written in formulas, all quoted if any name has
        whitespace;
    ss_sheet_names: the sheet names without quotes, compared with the sheets
        written in formulas (``sheet_name``);
    ss_data, ss_formulas, ss_rows: values, formulas and number of rows of
        each sheet (the Wolfram ssDims is not needed: a cell is looked for in
        its row);
    defined_names: label -> (sheet index, first cell position, last cell
        position), for names of one rectangular range; the label of a
        workbook name is the name, of a sheet name ``Sheet!name`` with the
        sheet as in ss_sheets (Excel allows one workbook name and one name
        per sheet with the same text);
    explsheets, tracedup: the options ``explicit_sheets`` and
        ``trace_duplicates`` (False drops repeated references within a
        formula);
    traced, leaves, refs, labels, nodes, active, cyclic, done, steps,
        maxsteps: the state of the recursion.

    Without arguments there is no workbook: sheets are kept as written, as in
    ``spreadsheet_parse``.
    """

    def __init__(self, sheets=(), data=(), formulas=(), names=(),
                 tracedup=True, maxsteps=math.inf, explsheets=False):
        self.ss_sheets = list(sheets)
        self.ss_sheet_names = [sheet_name(s) for s in self.ss_sheets]
        self._sheet_index = {}
        for k, name in enumerate(self.ss_sheet_names, 1):
            self._sheet_index.setdefault(name, k)
        self.ss_data = data
        self.ss_formulas = formulas
        self.ss_rows = [len(grid) for grid in data]
        self.tracedup = tracedup
        self.maxsteps = maxsteps
        self.explsheets = explsheets
        self.steps = 0
        self.traced = {}
        self.leaves = {}
        self.refs = {}
        self.labels = {}
        self.nodes = {}
        self.active = {}
        self.cyclic = {}
        self.done = []
        # labels of sheet names use the sheets as written in the trace
        self.defined_names = self.named_cells(names)
        # the names as written in formulas: the labels end with the name
        self._names = tuple(
            dict.fromkeys((_split(label, "!") or [label])[-1] for label in self.defined_names)
        )

    def sheet_index(self, name: str):
        """Index of a sheet, None for a sheet that is not in the workbook."""
        return self._sheet_index.get(name)

    # --- Defined names -----------------------------------------------------

    def named_cells(self, names) -> dict:
        """The defined names by label (``namedCells``).

        Names from xl/workbook.xml are ``(name, scope, reference)``: label
        ``name`` for a workbook name, ``Sheet!name`` for a sheet name (skipped
        if its sheet is not in the workbook). Names as the Wolfram Import of
        "NamedRanges" are ``{sheet: {name: ((first row, last row), (first
        column, last column))}}``, taken as workbook names; sheet index None
        for a sheet not in the workbook: the name stays unresolved.
        """
        named = {}
        if isinstance(names, dict):
            for sheet, ranges in names.items():
                k = self.sheet_index(sheet_name(sheet))
                for name, rng in ranges.items():
                    if _is_span_pair(rng):
                        (r1, r2), (c1, c2) = rng
                        named[name] = (k, (r1, c1), (r2, c2))
            return named
        for entry in names:
            if not (
                isinstance(entry, (tuple, list))
                and len(entry) == 3
                and all(isinstance(x, str) for x in entry)
            ):
                continue
            name, scope, ref = entry
            if scope == "":
                label = name
            else:
                k = self.sheet_index(sheet_name(scope))
                label = None if k is None else self.ss_sheets[k - 1] + "!" + name
            rng = self.name_range(ref)
            if label is not None and rng is not None:
                named[label] = rng
        return named

    def name_range(self, ref: str):
        """Reference of a name -> (sheet index, first position, last position) (``nameRange``).

        ``Sheet!A1`` or ``Sheet!A1:B2``, with sheet index None for a sheet not
        in the workbook (the name stays unresolved); None for anything else:
        constants, formulas, several ranges, whole rows or columns, #REF!
        """
        match = _NAME_RANGE_RE.fullmatch(ref)
        if match is not None:
            a, b = match["a"], match["b"]
        else:
            match = _NAME_CELL_RE.fullmatch(ref)
            if match is None:
                return None
            a = b = match["a"]
        k = self.sheet_index(sheet_name(match["p"]))
        pa, pb = _ind2pos(a.replace("$", "")), _ind2pos(b.replace("$", ""))
        first = (min(pa[0], pb[0]), min(pa[1], pb[1]))
        last = (max(pa[0], pb[0]), max(pa[1], pb[1]))
        return (k, first, last)

    # --- Cross-sheet resolution --------------------------------------------

    def cell_sheet_index(self, cell: str, default: int = 1):
        """Index of the sheet of a cell, ``default`` if written without (``cellSheetIndex``)."""
        if cell in self.defined_names:
            return self.defined_names[cell][0]
        if "!" in cell:
            parts = _split(cell, "!")
            return self.sheet_index(sheet_name(parts[0])) if parts else None
        return default

    # --- Explicit sheets ---------------------------------------------------

    def qualified_label(self, cell: str, k: int) -> str:
        """Label of a shared definition (``qualifiedLabel``).

        The cell on its sheet k, with the sheet as in ss_sheets whether or not
        the reference wrote one; defined names keep their name.
        """
        if cell in self.defined_names:
            return cell
        return self.ss_sheets[k - 1] + "!" + clean_cell_ref(cell)

    def cell_label(self, cell: str, k: int) -> str:
        """Label of a cell in the trace (``cellLabel``).

        As written, or with explicit sheets a cell written without its sheet
        gets the sheet k it resolves to, in the form used for shared
        definitions; defined names keep their name.
        """
        if self.explsheets and "!" not in cell:
            return self.qualified_label(cell, k)
        return cell

    # --- Sheet references --------------------------------------------------

    def sheet_refs(self, p: str, si: int) -> list:
        """Sheet as written -> [(label prefix, sheet index), ...] (``sheetRefs``).

        One sheet, or each sheet of a 3D span; "" is the formula's sheet si.
        A sheet not in the workbook, or a 3D span with such an end, gives
        index None: the reference is kept as written, unresolved.
        """
        if p == "":
            return [("", si)]
        # possible 3D span of sheets
        ks = [self.sheet_index(s) for s in _split(sheet_name(p), ":")]
        if len(ks) == 1:
            return [(p + "!", ks[0])]
        if None in ks:
            return [(p + "!", None)]
        if not ks:
            return []
        quoted = p.startswith("'")
        return [
            ((quote_sheet(name) if quoted else name) + "!", k)
            for k, name in enumerate(self.ss_sheet_names[min(ks) - 1 : max(ks)], min(ks))
        ]

    # --- Labels of references ----------------------------------------------

    def ref_labels(self, ref: tuple, si: int) -> list:
        """Labels of a reference found by the parser, complete of sheet references (``refLabels``).

        Prefix as written + cell, on each sheet of the reference; on a sheet
        not in the workbook the rows of whole columns are unknown, so A:C
        stays as written.
        """
        if ref[0] == "name":
            return self._name_labels(ref[1], ref[2], si)
        kind, p, a, b = ref
        labels = []
        for prefix, k in self.sheet_refs(p, si):
            if kind == "columns" and k is None:
                cells = [a.replace("$", "") + ":" + b.replace("$", "")]
            elif kind == "columns":
                # rows of sheet k
                rows = self.ss_rows[k - 1] if 1 <= k <= len(self.ss_rows) else 0
                cells = column_cells(a, b, rows)
            elif a == b:
                cells = [a.replace("$", "")]
            else:
                cells = range_cells(a, b)
            labels += [prefix + cell for cell in cells]
        return labels

    def name_label(self, p: str, n: str, si: int):
        """Label of the name n, written p!n or n (p ""), in a formula on sheet si (``nameLabel``).

        As in Excel, the name of sheet p, or of the formula's sheet, if there
        is one, else the workbook name; None if neither exists. With a sheet
        p not in the workbook the label is p!n as written, unresolved.
        """
        k = si if p == "" else self.sheet_index(sheet_name(p))
        if k is None:
            return p + "!" + n
        if 1 <= k <= len(self.ss_sheets) and self.ss_sheets[k - 1] + "!" + n in self.defined_names:
            return self.ss_sheets[k - 1] + "!" + n
        return n if n in self.defined_names else None

    def _name_labels(self, p: str, n: str, si: int) -> list:
        label = self.name_label(p, n, si)
        # no name of that sheet nor workbook name (Excel shows #NAME?): kept as written,
        # unresolved
        if label is None:
            return [_Unresolved(n if p == "" else p + "!" + n, "UnknownName")]
        # written with a sheet not in the workbook, or a name of cells on such a sheet:
        # one label, unresolved
        if label not in self.defined_names or self.defined_names[label][0] is None:
            return [label]
        k, first, last = self.defined_names[label]
        # a name of one cell is labelled with its name, Sheet!name for a sheet name;
        # a name of a range gives its cells
        if first == last:
            return [label]
        corners = (_pos2ind(pos[1]) + str(pos[0]) for pos in (first, last))
        return [self.ss_sheets[k - 1] + "!" + cell for cell in range_cells(*corners)]

    # --- Formula parser ----------------------------------------------------

    def formula_parse(self, form, si: int = 0) -> list:
        """The cells a formula refers to (``spreadsheetFormulaParse``).

        si: sheet of the formula, for whole-column ranges without a sheet.
        """
        if not isinstance(form, str):
            return []
        labels = []
        for match in _parse_rules(self._names).finditer(_DROP_RE.sub(_drop, form)):
            ref = _reference(match)
            if ref:
                labels += self.ref_labels(ref, si)
        return labels

    # --- Operations --------------------------------------------------------

    def formula_q(self, pos: tuple, si: int) -> bool:
        return self.ss_formulas[si - 1][pos[0] - 1][pos[1] - 1] != ""

    def get_formula(self, fq: bool, pos: tuple, si: int):
        grid = self.ss_formulas if fq else self.ss_data
        return grid[si - 1][pos[0] - 1][pos[1] - 1]

    def get_parsing(self, fq: bool, form, si: int = 0) -> list:
        if not fq:
            return []
        parse = self.formula_parse(form, si)
        return parse if self.tracedup else list(dict.fromkeys(parse))

    def get_position(self, cell: str) -> tuple:
        if cell in self.defined_names:
            return self.defined_names[cell][1]
        return _ind2pos(clean_cell_ref(cell))

    # --- Cell pipeline -----------------------------------------------------

    def cell_pipeline(self, cell: str, si: int) -> tuple:
        """(form, parse, sheet index) of a cell (``cellPipeline``).

        Its formula, or its value if it has none ("" beyond the used range,
        ABORTED after ``max_steps`` steps); the references the formula parses
        to; the sheet the cell resolves to.
        """
        pos = self.get_position(cell)
        nsi = self.cell_sheet_index(cell, si)
        grid = self.ss_data[nsi - 1]
        # cells beyond the used range are empty
        test = not (1 <= pos[0] <= len(grid) and 1 <= pos[1] <= len(grid[pos[0] - 1]))
        fq = not test and self.formula_q(pos, nsi)
        form = "" if test else self.get_formula(fq, pos, nsi)
        parse = self.get_parsing(fq, form, nsi)

        self.steps += 1

        if self.steps <= self.maxsteps:
            return form, parse, nsi
        return ABORTED, [], nsi

    # --- Core recursion ----------------------------------------------------

    def trace(self, cell, psi: int):
        """Trace a cell (``iSpreadsheetTrace``).

        psi is the sheet of the formula that refers to the cell (1 for the
        starting cell); each cell is traced once. The output is not the trace
        tree but one of:
            [label, value]: a cell without dependencies (a value, an empty
                cell, a formula without cell references);
            _Ref(k, label): a cell with dependencies, k numbering the cells
                with dependencies in the order they are first traced (the
                starting cell, if it has dependencies, is 1);
            [label, Missing(reason)]: a reference that cannot be resolved
                (sheet not in the workbook, unknown name).
        The label is the cell as written at that place (``cell_label``). The
        tree is kept in the attributes: nodes[k] = [form, child outputs...],
        labels[k] = the sheet-qualified label of the cell k, refs[k] = how
        many times the cell k is referred to, cyclic[k] = True when k refers
        back to itself (circular reference, found through active, the cells
        still being traced); traced and leaves map each resolved cell
        (sheet, position) to its k or value. ``build_trace`` writes the tree
        from the output of the starting cell, expanding every _Ref(k, label)
        to [label, form, child traces...] or to a symbol defined in a
        ConditionalExpression.

        The recursion of the Wolfram code is written with the stack of the
        cells being traced, as a chain of dependencies can be longer than the
        recursion limit of Python; done lists the cells with dependencies in
        the order their traces are completed.
        """
        out = self._trace_cell(cell, psi)
        if not isinstance(out, _Open):
            return out
        stack = [out]
        while True:
            top = stack[-1]
            # recursion: the outputs of the referenced cells, on the sheet of this formula
            for child in top.parse:
                out = self._trace_cell(child, top.si)
                if isinstance(out, _Open):
                    stack.append(out)
                    break
                top.node.append(out)
            else:
                self.nodes[top.k] = top.node
                del self.active[top.k]
                self.done.append(top.k)
                stack.pop()
                out = _Ref(top.k, top.label)
                if not stack:
                    return out
                stack[-1].node.append(out)

    def _trace_cell(self, cell, psi: int):
        """The output of a cell, or the cell left open until its references are traced."""
        # a reference the parser could not resolve: kept as written
        if isinstance(cell, _Unresolved):
            return [cell.label, Missing(cell.why)]

        si = self.cell_sheet_index(cell, psi)

        # a sheet that is not in the workbook: the reference stays as written, unresolved
        if si is None:
            return [cell, Missing("UnknownSheet")]

        key = (si, self.get_position(cell))
        label = self.cell_label(cell, si)

        # a cell with dependencies traced before, or being traced (circular reference)
        k = self.traced.get(key)
        if k is not None:
            self.refs[k] += 1
            if k in self.active:
                self.cyclic[k] = True
            return _Ref(k, label)

        # a value read before
        if key in self.leaves:
            return [label, self.leaves[key]]

        form, parse, si = self.cell_pipeline(cell, psi)

        # value, empty cell, or formula without cell references
        if not parse:
            self.leaves[key] = form
            return [label, form]

        k = len(self.traced) + 1
        self.traced[key] = k
        self.refs[k] = 1  # first appearance of a cell
        # label of a shared definition: sheet-qualified cell, or the defined name
        self.labels[k] = self.qualified_label(cell, si)
        self.active[k] = True
        return _Open(k, label, si, iter(parse), [form])

    # --- Trace building ----------------------------------------------------

    def build_trace(self, root, symq: bool):
        """The trace, written from the output of the starting cell (``buildTrace``).

        symq: cells referenced more than once become s[1], s[2], ... in order
        of first appearance, defined with their sheet-qualified label in the
        condition of a ConditionalExpression; the others stay in place.
        not symq: every reference is written in full, as in a plain trace,
        except references closing a circular dependency.
        """
        keep = [k for k, n in self.refs.items() if n > 1] if symq else sorted(self.cyclic)
        sym = {k: FormalS(i) for i, k in enumerate(keep, 1)}
        kids = {}

        def expand(x):
            if isinstance(x, _Ref):
                return sym[x.k] if x.k in sym else [x.label] + kids[x.k]
            return x

        # each cell after the cells it refers to: these are expanded already, or symbols
        for k in self.done:
            kids[k] = [expand(x) for x in self.nodes[k]]
        tree = expand(root)

        if not keep:
            return tree
        return ConditionalExpression(tree, {sym[k]: [self.labels[k]] + kids[k] for k in keep})

    def trace_size(self, root):
        """Number of nodes of the trace written without shared sub-traces (``traceSize``).

        That is the recursion steps of a plain trace; infinite for circular
        references.
        """
        sizes = {}
        for k in self.done:
            size = math.inf if k in self.cyclic else 1
            for x in self.nodes[k][1:]:
                if size == math.inf:
                    break
                if not isinstance(x, _Ref):
                    size += 1
                elif x.k in self.cyclic or sizes[x.k] == math.inf:
                    size = math.inf
                else:
                    size += sizes[x.k]
            sizes[k] = size
        return sizes[root.k] if isinstance(root, _Ref) else 1


def _is_span_pair(rng) -> bool:
    return (
        isinstance(rng, (tuple, list))
        and len(rng) == 2
        and all(
            isinstance(span, (tuple, list))
            and len(span) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in span)
            for span in rng
        )
    )


# ===========================================================================
# Main
# ===========================================================================

_CELL_AT_END_RE = re.compile(_CELL + r"\Z")
_SHEET_AND_CELL_RE = re.compile(r"(?P<sheet>.+)!(?P<cell>[^!]+)", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s")


def spreadsheet_trace(
    source,
    cell: str,
    trace_duplicates: bool = True,
    *,
    max_steps=math.inf,
    symbolic_subtraces="auto",
    explicit_sheets="auto",
):
    """Trace the dependencies of a cell in a spreadsheet.

    Mirrors ``SpreadsheetTrace[file, cell]`` and
    ``SpreadsheetTrace[{sheets, data, formulas, names}, cell]``.

    Parameters
    ----------
    source : str, Path, or tuple
        A spreadsheet file, or its ``(sheets, data, formulas, names)`` as
        given by :func:`spreadsheet_toolkit.spreadsheet_import` (the names
        can be left out).
    cell : str
        The starting cell, such as ``"D1"``, ``"$B$10"`` or ``"Summary!B3"``;
        without a sheet it is on the first one.
    trace_duplicates : bool
        Keep duplicate dependency branches (``"TraceDuplicates"``); False
        traces each cell a formula refers to only once.
    max_steps : int
        Trace at most this number of cells (``MaxSteps``); the value of the
        others is ``ABORTED``.
    symbolic_subtraces : bool or "auto"
        Write each sub-trace that occurs more than once as a symbol
        ``s[k]``, defined in the condition of a ``ConditionalExpression``
        (``"SymbolicSubtraces"``). The default ``"auto"`` does so when the
        plain trace would take more than 1000 steps. A circular reference is
        always a symbol.
    explicit_sheets : bool or "auto"
        Write every cell with its sheet (``"ExplicitSheets"``). The default
        ``"auto"`` does so when the workbook has more than one sheet. With
        False a cell is written as in its formula, and the starting cell has
        its sheet if the trace reaches other sheets.

    Returns
    -------
    list or ConditionalExpression
        The trace ``[cell, formula, subtraces...]``, where a cell without
        dependencies gives ``[cell, value]`` and a reference that cannot be
        resolved ``[cell, Missing(reason)]``; with symbolic sub-traces,
        ``ConditionalExpression(trace, {s[1]: subtrace, ...})``. Equal
        sub-traces of a plain trace are the same list.

    Examples
    --------
    >>> spreadsheet_trace("book.xlsx", "D1")  # doctest: +SKIP
    ['D1', 'C1*2', ['C1', 'A1+B1', ['A1', 10.0], ['B1', 20.0]]]
    """
    if not isinstance(cell, str):
        raise TypeError(f"Cell must be a string, got {type(cell).__name__}")
    if CELL_GEN_RE.fullmatch(cell) is None:
        raise ValueError(f"Invalid cell: {cell!r}")
    options = {"symbolic_subtraces": symbolic_subtraces, "explicit_sheets": explicit_sheets}
    for option, value in options.items():
        if not (value is True or value is False or value == "auto"):
            raise ValueError(f"{option} must be True, False or 'auto', got {value!r}")

    if isinstance(source, (str, os.PathLike)):
        sheets, data, formulas, names = spreadsheet_import(source)
    elif isinstance(source, (tuple, list)) and len(source) in (3, 4):
        sheets, data, formulas = source[:3]
        names = source[3] if len(source) == 4 else {}
        _validate_book(sheets, data, formulas, names)
    else:
        raise TypeError(
            "source must be a spreadsheet file or (sheets, data, formulas, names)"
        )

    explsheets = explicit_sheets is True or (explicit_sheets == "auto" and len(sheets) != 1)

    # the cell in upper case, b5 -> B5; the sheet stays as written
    cl = _CELL_AT_END_RE.sub(lambda match: match.group().upper(), cell, count=1)
    ss_sheets = list(sheets)
    if any(_WHITESPACE_RE.search(s) for s in ss_sheets):
        # quoted as in formulas, apostrophes doubled: O'Brien -> 'O''Brien';
        # quote_sheet leaves a quoted name as it is
        ss_sheets = [quote_sheet(s) for s in ss_sheets]
        match = _SHEET_AND_CELL_RE.fullmatch(cl)
        if match is not None:
            cl = quote_sheet(match["sheet"]) + "!" + match["cell"]

    tracer = _Tracer(
        ss_sheets, data, formulas, names,
        tracedup=bool(trace_duplicates),
        maxsteps=math.inf if max_steps is None else max_steps,
        explsheets=explsheets,
    )

    # 1: the sheet of a starting cell written without one; a starting cell on a
    # sheet not in the workbook is returned unresolved
    root = tracer.trace(cl, 1)

    # without explicit sheets the starting cell drops its sheet when the trace
    # stays on that sheet, as the cells on it, and is labelled as with explicit
    # sheets when the trace reaches other sheets (the sheets of the cells in
    # traced and leaves); a sheet not in the workbook stays as written
    if not explsheets:
        if len({key[0] for key in tracer.traced} | {key[0] for key in tracer.leaves}) > 1:
            label = cl if "!" in cl else tracer.qualified_label(cl, 1)
        else:
            label = clean_cell_ref(cl)
        if isinstance(root, _Ref):
            root = _Ref(root.k, label)
        elif not isinstance(root[1], Missing):
            root = [label, root[1]]

    # "auto": symbolic sub-traces when the plain trace would take more than 1000 recursion steps
    if symbolic_subtraces == "auto":
        symq = tracer.trace_size(root) > 1000
    else:
        symq = symbolic_subtraces is not False
    return tracer.build_trace(root, symq)


def _validate_book(sheets, data, formulas, names) -> None:
    """The conditions of the Wolfram definition on the list form: flat sheet
    names, 2D grids of data and formulas per sheet, names as a list or a dict."""
    if not isinstance(sheets, (list, tuple)) or not all(isinstance(s, str) for s in sheets):
        raise ValueError("sheets must be a list of sheet names")
    for name, grids in (("data", data), ("formulas", formulas)):
        if not isinstance(grids, (list, tuple)) or not all(
            isinstance(grid, (list, tuple)) and all(isinstance(row, (list, tuple)) for row in grid)
            for grid in grids
        ):
            raise ValueError(f"{name} must be a list of 2D grids, one per sheet")
    if not (len(sheets) == len(data) == len(formulas) >= 1):
        raise ValueError("sheets, data and formulas must have one entry per sheet")
    if not isinstance(names, (list, tuple, dict)):
        raise ValueError("names must be a list of (name, scope, reference) or a dict")
