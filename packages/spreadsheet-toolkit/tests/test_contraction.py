"""Tests of the contraction functions.

The tests of ``wolfram/Tests/Contraction.wlt``: ``spreadsheet_contract``,
``contract_spreadsheet_columns``, ``contract_spreadsheet_rows``,
``contract_spreadsheet_column_ranges`` and ``contract_spreadsheet_row_ranges``.
The test names carry the TestIDs. Outputs are compared as sets (``sorted`` on
both sides): the order of the ranges is not tested.
"""

from itertools import combinations

from spreadsheet_toolkit import (
    contract_spreadsheet_column_ranges,
    contract_spreadsheet_columns,
    contract_spreadsheet_row_ranges,
    contract_spreadsheet_rows,
    spreadsheet_contract,
    spreadsheet_expand,
    spreadsheet_parse,
)

# ---------------------------------------------------------------------------
# Helpers, independent of the package code
# ---------------------------------------------------------------------------


def flatten(items):
    """``Flatten``: the strings, and the strings of the lists, in one list."""
    flat = []
    for item in items:
        flat += item if isinstance(item, list) else [item]
    return flat


def column_number(letters):
    """Column letters -> number: "A" -> 1, "AA" -> 27, "XFD" -> 16384."""
    number = 0
    for letter in letters:
        number = 26 * number + ord(letter) - 64
    return number


def cell_address(address):
    """Address -> (row, column), with or without $: "$B$7" -> (7, 2)."""
    address = address.replace("$", "")
    letters = address.rstrip("0123456789")
    return (int(address[len(letters):]), column_number(letters))


def block_of(label):
    """Cell or range -> (sheet, ((first row, last row), (first column, last column)))."""
    sheet, _, address = label.rpartition("!")
    rows, columns = zip(*(cell_address(a) for a in address.split(":")))
    return (sheet, ((min(rows), max(rows)), (min(columns), max(columns))))


def cells_of(label):
    """Cell or range -> its cells, each as (sheet, (row, column))."""
    sheet, ((r1, r2), (c1, c2)) = block_of(label)
    return [(sheet, (r, c)) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]


def exact_cover(ranges, cells):
    """The ranges cover exactly the given cells, each cell once."""
    covered = flatten(cells_of(label) for label in ranges)
    return len(set(covered)) == len(covered) and set(covered) == set(flatten(cells_of(c) for c in cells))


# two blocks of one sheet that touch and together would make one rectangle
def touch_vertically(a, b):
    (s, ((r1, r2), cs)), (t, ((q1, q2), ds)) = a, b
    return s == t and cs == ds and (r2 + 1 == q1 or q2 + 1 == r1)


def touch_horizontally(a, b):
    (s, (rs, (c1, c2))), (t, (qs, (d1, d2))) = a, b
    return s == t and rs == qs and (c2 + 1 == d1 or d2 + 1 == c1)


def no_touching_pair(touch, ranges):
    return not any(touch(a, b) for a, b in combinations([block_of(label) for label in ranges], 2))


def one_column(label):
    first, last = block_of(label)[1][1]
    return first == last


def one_row(label):
    first, last = block_of(label)[1][0]
    return first == last


def is_range(label):
    return ":" in label


def count_ranges(labels):
    """The numbers of ranges and of single cells."""
    ranges = sum(map(is_range, labels))
    return [ranges, len(labels) - ranges]


# the pipelines of spreadsheet_contract: one direction, then the other on the cells left single
def columns_then_rows(cells):
    runs = contract_spreadsheet_columns(cells)
    return [r for r in runs if is_range(r)] + contract_spreadsheet_rows([r for r in runs if not is_range(r)])


def rows_then_columns(cells):
    runs = contract_spreadsheet_rows(cells)
    return [r for r in runs if is_range(r)] + contract_spreadsheet_columns([r for r in runs if not is_range(r)])


# ---------------------------------------------------------------------------
# Example 11: the inputs of '6 - Ratios'!C73
# ---------------------------------------------------------------------------

# The 321 cells with a numeric value in
# spreadsheet_trace(file11, "6 - Ratios!C73", trace_duplicates=False), in the
# order of the trace. Only cell addresses: no defined names.
C73_CELLS = [
    "'C - Taxes'!C27", "'C - Taxes'!C28", "'C - Taxes'!C38", "'A - Working Capital'!C9",
    "'Administrative Data'!B72", "'Administrative Data'!B73", "'A - Working Capital'!C21",
    "'Administrative Data'!B74", "'Administrative Data'!B76", "'Administrative Data'!B77",
    "'Administrative Data'!B78", "'Technical Data'!B38", "'Prices and Occupancy (2025)'!C5",
    "'Prices and Occupancy (2025)'!B15", "'Prices and Occupancy (2025)'!E5",
    "'Prices and Occupancy (2025)'!D5", "'Monthly Revenue (1st year, €)'!B61",
    "'Prices and Occupancy (2025)'!C15", "'Monthly Revenue (1st year, €)'!C61",
    "'Prices and Occupancy (2025)'!D15", "'Monthly Revenue (1st year, €)'!D61",
    "'Prices and Occupancy (2025)'!E15", "'Monthly Revenue (1st year, €)'!E61",
    "'Prices and Occupancy (2025)'!F15", "'Monthly Revenue (1st year, €)'!F61",
    "'Prices and Occupancy (2025)'!G15", "'Monthly Revenue (1st year, €)'!G61",
    "'Prices and Occupancy (2025)'!H15", "'Monthly Revenue (1st year, €)'!H61",
    "'Prices and Occupancy (2025)'!I15", "'Monthly Revenue (1st year, €)'!I61",
    "'Prices and Occupancy (2025)'!J15", "'Monthly Revenue (1st year, €)'!J61",
    "'Prices and Occupancy (2025)'!K15", "'Monthly Revenue (1st year, €)'!K61",
    "'Prices and Occupancy (2025)'!L15", "'Monthly Revenue (1st year, €)'!L61",
    "'Prices and Occupancy (2025)'!M15", "'Monthly Revenue (1st year, €)'!M61",
    "'Prices and Occupancy (2025)'!C6", "'Prices and Occupancy (2025)'!B16",
    "'Prices and Occupancy (2025)'!E6", "'Prices and Occupancy (2025)'!D6",
    "'Prices and Occupancy (2025)'!C16", "'Prices and Occupancy (2025)'!D16",
    "'Prices and Occupancy (2025)'!E16", "'Prices and Occupancy (2025)'!F16",
    "'Prices and Occupancy (2025)'!G16", "'Prices and Occupancy (2025)'!H16",
    "'Prices and Occupancy (2025)'!I16", "'Prices and Occupancy (2025)'!J16",
    "'Prices and Occupancy (2025)'!K16", "'Prices and Occupancy (2025)'!L16",
    "'Prices and Occupancy (2025)'!M16", "'Prices and Occupancy (2025)'!C7",
    "'Prices and Occupancy (2025)'!B17", "'Prices and Occupancy (2025)'!E7",
    "'Prices and Occupancy (2025)'!D7", "'Prices and Occupancy (2025)'!C17",
    "'Prices and Occupancy (2025)'!D17", "'Prices and Occupancy (2025)'!E17",
    "'Prices and Occupancy (2025)'!F17", "'Prices and Occupancy (2025)'!G17",
    "'Prices and Occupancy (2025)'!H17", "'Prices and Occupancy (2025)'!I17",
    "'Prices and Occupancy (2025)'!J17", "'Prices and Occupancy (2025)'!K17",
    "'Prices and Occupancy (2025)'!L17", "'Prices and Occupancy (2025)'!M17",
    "'Prices and Occupancy (2025)'!C8", "'Prices and Occupancy (2025)'!B18",
    "'Prices and Occupancy (2025)'!E8", "'Prices and Occupancy (2025)'!D8",
    "'Prices and Occupancy (2025)'!C18", "'Prices and Occupancy (2025)'!D18",
    "'Prices and Occupancy (2025)'!E18", "'Prices and Occupancy (2025)'!F18",
    "'Prices and Occupancy (2025)'!G18", "'Prices and Occupancy (2025)'!H18",
    "'Prices and Occupancy (2025)'!I18", "'Prices and Occupancy (2025)'!J18",
    "'Prices and Occupancy (2025)'!K18", "'Prices and Occupancy (2025)'!L18",
    "'Prices and Occupancy (2025)'!M18", "'Prices and Occupancy (2025)'!C9",
    "'Prices and Occupancy (2025)'!B19", "'Prices and Occupancy (2025)'!E9",
    "'Prices and Occupancy (2025)'!D9", "'Prices and Occupancy (2025)'!C19",
    "'Prices and Occupancy (2025)'!D19", "'Prices and Occupancy (2025)'!E19",
    "'Prices and Occupancy (2025)'!F19", "'Prices and Occupancy (2025)'!G19",
    "'Prices and Occupancy (2025)'!H19", "'Prices and Occupancy (2025)'!I19",
    "'Prices and Occupancy (2025)'!J19", "'Prices and Occupancy (2025)'!K19",
    "'Prices and Occupancy (2025)'!L19", "'Prices and Occupancy (2025)'!M19",
    "'Prices and Occupancy (2025)'!C10", "'Prices and Occupancy (2025)'!B20",
    "'Prices and Occupancy (2025)'!E10", "'Prices and Occupancy (2025)'!D10",
    "'Prices and Occupancy (2025)'!C20", "'Prices and Occupancy (2025)'!D20",
    "'Prices and Occupancy (2025)'!E20", "'Prices and Occupancy (2025)'!F20",
    "'Prices and Occupancy (2025)'!G20", "'Prices and Occupancy (2025)'!H20",
    "'Prices and Occupancy (2025)'!I20", "'Prices and Occupancy (2025)'!J20",
    "'Prices and Occupancy (2025)'!K20", "'Prices and Occupancy (2025)'!L20",
    "'Prices and Occupancy (2025)'!M20", "'Prices and Occupancy (2025)'!C11",
    "'Prices and Occupancy (2025)'!B21", "'Prices and Occupancy (2025)'!E11",
    "'Prices and Occupancy (2025)'!D11", "'Prices and Occupancy (2025)'!C21",
    "'Prices and Occupancy (2025)'!D21", "'Prices and Occupancy (2025)'!E21",
    "'Prices and Occupancy (2025)'!F21", "'Prices and Occupancy (2025)'!G21",
    "'Prices and Occupancy (2025)'!H21", "'Prices and Occupancy (2025)'!I21",
    "'Prices and Occupancy (2025)'!J21", "'Prices and Occupancy (2025)'!K21",
    "'Prices and Occupancy (2025)'!L21", "'Prices and Occupancy (2025)'!M21",
    "'Prices and Occupancy (2025)'!C25", "'Prices and Occupancy (2025)'!E25",
    "'Prices and Occupancy (2025)'!D25", "'Prices and Occupancy (2025)'!C26",
    "'Prices and Occupancy (2025)'!E26", "'Prices and Occupancy (2025)'!D26",
    "'Prices and Occupancy (2025)'!C27", "'Prices and Occupancy (2025)'!E27",
    "'Prices and Occupancy (2025)'!D27", "'Prices and Occupancy (2025)'!C28",
    "'Prices and Occupancy (2025)'!E28", "'Prices and Occupancy (2025)'!D28",
    "'Prices and Occupancy (2025)'!C31", "'Prices and Occupancy (2025)'!E31",
    "'Prices and Occupancy (2025)'!D31", "'Prices and Occupancy (2025)'!C32",
    "'Prices and Occupancy (2025)'!E32", "'Prices and Occupancy (2025)'!D32",
    "'Prices and Occupancy (2025)'!C33", "'Prices and Occupancy (2025)'!E33",
    "'Prices and Occupancy (2025)'!D33", "'Prices and Occupancy (2025)'!C34",
    "'Prices and Occupancy (2025)'!E34", "'Prices and Occupancy (2025)'!D34",
    "'Prices and Occupancy (2025)'!C35", "'Prices and Occupancy (2025)'!E35",
    "'Prices and Occupancy (2025)'!D35", "'Prices and Occupancy (2025)'!C36",
    "'Prices and Occupancy (2025)'!E36", "'Prices and Occupancy (2025)'!D36",
    "'Prices and Occupancy (2025)'!C37", "'Prices and Occupancy (2025)'!E37",
    "'Prices and Occupancy (2025)'!D37", "'Prices and Occupancy (2025)'!C38",
    "'Prices and Occupancy (2025)'!E38", "'Prices and Occupancy (2025)'!D38",
    "'Prices and Occupancy (2025)'!C41", "'Prices and Occupancy (2025)'!E41",
    "'Prices and Occupancy (2025)'!D41", "'Staff Costs (1st year)'!C50",
    "'Staff Costs (1st year)'!C51", "'Staff Costs (1st year)'!B7", "'Staff Costs (1st year)'!C5",
    "'Staff Costs (1st year)'!C6", "'Staff Costs (1st year)'!C7", "'Staff Costs (1st year)'!D7",
    "'Staff Costs (1st year)'!E7", "'Staff Costs (1st year)'!F7", "'Staff Costs (1st year)'!G7",
    "'Staff Costs (1st year)'!H7", "'Staff Costs (1st year)'!I7", "'Staff Costs (1st year)'!J7",
    "'Staff Costs (1st year)'!K7", "'Staff Costs (1st year)'!L7", "'Staff Costs (1st year)'!M7",
    "'Staff Costs (1st year)'!B13", "'Staff Costs (1st year)'!C11",
    "'Staff Costs (1st year)'!C12", "'Staff Costs (1st year)'!C13",
    "'Staff Costs (1st year)'!D13", "'Staff Costs (1st year)'!E13",
    "'Staff Costs (1st year)'!F13", "'Staff Costs (1st year)'!G13",
    "'Staff Costs (1st year)'!H13", "'Staff Costs (1st year)'!I13",
    "'Staff Costs (1st year)'!J13", "'Staff Costs (1st year)'!K13",
    "'Staff Costs (1st year)'!L13", "'Staff Costs (1st year)'!M13",
    "'Staff Costs (1st year)'!B19", "'Staff Costs (1st year)'!C17",
    "'Staff Costs (1st year)'!C18", "'Staff Costs (1st year)'!C19",
    "'Staff Costs (1st year)'!D19", "'Staff Costs (1st year)'!E19",
    "'Staff Costs (1st year)'!F19", "'Staff Costs (1st year)'!G19",
    "'Staff Costs (1st year)'!H19", "'Staff Costs (1st year)'!I19",
    "'Staff Costs (1st year)'!J19", "'Staff Costs (1st year)'!K19",
    "'Staff Costs (1st year)'!L19", "'Staff Costs (1st year)'!M19",
    "'Staff Costs (1st year)'!B25", "'Staff Costs (1st year)'!C23",
    "'Staff Costs (1st year)'!C24", "'Staff Costs (1st year)'!C25",
    "'Staff Costs (1st year)'!D25", "'Staff Costs (1st year)'!E25",
    "'Staff Costs (1st year)'!F25", "'Staff Costs (1st year)'!G25",
    "'Staff Costs (1st year)'!H25", "'Staff Costs (1st year)'!I25",
    "'Staff Costs (1st year)'!J25", "'Staff Costs (1st year)'!K25",
    "'Staff Costs (1st year)'!L25", "'Staff Costs (1st year)'!M25",
    "'Staff Costs (1st year)'!B31", "'Staff Costs (1st year)'!C29",
    "'Staff Costs (1st year)'!C30", "'Staff Costs (1st year)'!C31",
    "'Staff Costs (1st year)'!D31", "'Staff Costs (1st year)'!E31",
    "'Staff Costs (1st year)'!F31", "'Staff Costs (1st year)'!G31",
    "'Staff Costs (1st year)'!H31", "'Staff Costs (1st year)'!I31",
    "'Staff Costs (1st year)'!J31", "'Staff Costs (1st year)'!K31",
    "'Staff Costs (1st year)'!L31", "'Staff Costs (1st year)'!M31",
    "'Staff Costs (1st year)'!B37", "'Staff Costs (1st year)'!C35",
    "'Staff Costs (1st year)'!C36", "'Staff Costs (1st year)'!C37",
    "'Staff Costs (1st year)'!D37", "'Staff Costs (1st year)'!E37",
    "'Staff Costs (1st year)'!F37", "'Staff Costs (1st year)'!G37",
    "'Staff Costs (1st year)'!H37", "'Staff Costs (1st year)'!I37",
    "'Staff Costs (1st year)'!J37", "'Staff Costs (1st year)'!K37",
    "'Staff Costs (1st year)'!L37", "'Staff Costs (1st year)'!M37",
    "'Monthly Costs (1st year,€)'!F11", "'Monthly Costs (1st year,€)'!G11",
    "'Monthly Costs (1st year,€)'!H11", "'Monthly Costs (1st year,€)'!I11",
    "'Monthly Costs (1st year,€)'!J11", "'Monthly Costs (1st year,€)'!F9",
    "'Monthly Costs (1st year,€)'!G9", "'Monthly Costs (1st year,€)'!H9",
    "'Monthly Costs (1st year,€)'!I9", "'Monthly Costs (1st year,€)'!J9",
    "'Monthly Costs (1st year,€)'!B10", "'Monthly Costs (1st year,€)'!B15",
    "'Monthly Costs (1st year,€)'!F16", "'Monthly Costs (1st year,€)'!G16",
    "'Monthly Costs (1st year,€)'!H16", "'Monthly Costs (1st year,€)'!I16",
    "'Monthly Costs (1st year,€)'!J16", "'Monthly Costs (1st year,€)'!B19",
    "'Monthly Costs (1st year,€)'!E20", "'Monthly Costs (1st year,€)'!K20", "'input Leasing'!I20",
    "'input Leasing'!J20", "'input Leasing'!I21", "'input Leasing'!J21", "'input Leasing'!I22",
    "'input Leasing'!J22", "'Administrative Data'!B1", "'Administrative Data'!B101",
    "'Administrative Data'!B75", "'Technical Data'!B14", "'Technical Data'!F14",
    "'Technical Data'!B15", "'Technical Data'!F15", "'Technical Data'!B16",
    "'Technical Data'!F16", "'Technical Data'!B17", "'Technical Data'!F17",
    "'Technical Data'!B18", "'Technical Data'!F18", "'Technical Data'!B19",
    "'Technical Data'!F19", "'Technical Data'!B20", "'Technical Data'!F20",
    "'Technical Data'!B21", "'Technical Data'!F21", "'Technical Data'!B22",
    "'Technical Data'!F22", "'Technical Data'!B23", "'Technical Data'!F23",
    "'Technical Data'!B24", "'Technical Data'!F24", "'Technical Data'!B25",
    "'Technical Data'!F25", "'Technical Data'!C34", "'Technical Data'!C14",
    "'Technical Data'!C15", "'Technical Data'!C16", "'Technical Data'!C17",
    "'Technical Data'!C18", "'Technical Data'!C19", "'Technical Data'!C20",
    "'Technical Data'!C21", "'Technical Data'!C22", "'Technical Data'!C23",
    "'Technical Data'!C24", "'Technical Data'!C25", "'Technical Data'!B36",
]

# contract_spreadsheet_column_ranges after columns_then_rows, and
# contract_spreadsheet_row_ranges after rows_then_columns, on C73_CELLS, both
# checked against a separate implementation.
C73_RANGES_BY_COLUMNS = [
    "'Administrative Data'!B1", "'Administrative Data'!B72:B78", "'Administrative Data'!B101",
    "'A - Working Capital'!C9", "'A - Working Capital'!C21", "'C - Taxes'!C27:C28",
    "'C - Taxes'!C38", "'input Leasing'!I20:J22", "'Monthly Costs (1st year,€)'!F9:J9",
    "'Monthly Costs (1st year,€)'!B10", "'Monthly Costs (1st year,€)'!F11:J11",
    "'Monthly Costs (1st year,€)'!B15", "'Monthly Costs (1st year,€)'!F16:J16",
    "'Monthly Costs (1st year,€)'!B19", "'Monthly Costs (1st year,€)'!E20",
    "'Monthly Costs (1st year,€)'!K20", "'Monthly Revenue (1st year, €)'!B61:M61",
    "'Prices and Occupancy (2025)'!C5:E11", "'Prices and Occupancy (2025)'!B15:M21",
    "'Prices and Occupancy (2025)'!C25:E28", "'Prices and Occupancy (2025)'!C31:E38",
    "'Prices and Occupancy (2025)'!C41:E41", "'Staff Costs (1st year)'!C5:C7",
    "'Staff Costs (1st year)'!B7", "'Staff Costs (1st year)'!D7:M7",
    "'Staff Costs (1st year)'!C11:C13", "'Staff Costs (1st year)'!B13",
    "'Staff Costs (1st year)'!D13:M13", "'Staff Costs (1st year)'!C17:C19",
    "'Staff Costs (1st year)'!B19", "'Staff Costs (1st year)'!D19:M19",
    "'Staff Costs (1st year)'!C23:C25", "'Staff Costs (1st year)'!B25",
    "'Staff Costs (1st year)'!D25:M25", "'Staff Costs (1st year)'!C29:C31",
    "'Staff Costs (1st year)'!B31", "'Staff Costs (1st year)'!D31:M31",
    "'Staff Costs (1st year)'!C35:C37", "'Staff Costs (1st year)'!B37",
    "'Staff Costs (1st year)'!D37:M37", "'Staff Costs (1st year)'!C50:C51",
    "'Technical Data'!B14:C25", "'Technical Data'!F14:F25", "'Technical Data'!C34",
    "'Technical Data'!B36", "'Technical Data'!B38",
]

C73_RANGES_BY_ROWS = [
    "'Administrative Data'!B1", "'Administrative Data'!B72:B78", "'Administrative Data'!B101",
    "'A - Working Capital'!C9", "'A - Working Capital'!C21", "'C - Taxes'!C27:C28",
    "'C - Taxes'!C38", "'input Leasing'!I20:J22", "'Monthly Costs (1st year,€)'!F9:J9",
    "'Monthly Costs (1st year,€)'!B10", "'Monthly Costs (1st year,€)'!F11:J11",
    "'Monthly Costs (1st year,€)'!B15", "'Monthly Costs (1st year,€)'!F16:J16",
    "'Monthly Costs (1st year,€)'!B19", "'Monthly Costs (1st year,€)'!E20",
    "'Monthly Costs (1st year,€)'!K20", "'Monthly Revenue (1st year, €)'!B61:M61",
    "'Prices and Occupancy (2025)'!C5:E11", "'Prices and Occupancy (2025)'!B15:M21",
    "'Prices and Occupancy (2025)'!C25:E28", "'Prices and Occupancy (2025)'!C31:E38",
    "'Prices and Occupancy (2025)'!C41:E41", "'Staff Costs (1st year)'!C5:C6",
    "'Staff Costs (1st year)'!B7:M7", "'Staff Costs (1st year)'!C11:C12",
    "'Staff Costs (1st year)'!B13:M13", "'Staff Costs (1st year)'!C17:C18",
    "'Staff Costs (1st year)'!B19:M19", "'Staff Costs (1st year)'!C23:C24",
    "'Staff Costs (1st year)'!B25:M25", "'Staff Costs (1st year)'!C29:C30",
    "'Staff Costs (1st year)'!B31:M31", "'Staff Costs (1st year)'!C35:C36",
    "'Staff Costs (1st year)'!B37:M37", "'Staff Costs (1st year)'!C50:C51",
    "'Technical Data'!B14:C25", "'Technical Data'!F14:F25", "'Technical Data'!C34",
    "'Technical Data'!B36", "'Technical Data'!B38",
]


class TestContractSpreadsheetColumns:
    def test_ContractSpreadsheetColumns_consecutive_rows_make_one_range(self):
        cells = ["Data!B2", "Data!B3", "Data!B4"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(["Data!B2:B4"])

    def test_ContractSpreadsheetColumns_gaps_split_the_column(self):
        cells = ["Data!B2", "Data!B3", "Data!B5", "Data!B7", "Data!B8", "Data!B9"]
        expected = ["Data!B2:B3", "Data!B5", "Data!B7:B9"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_unsorted_and_repeated_cells(self):
        cells = ["Data!C9", "Data!C7", "Data!C8", "Data!C7"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(["Data!C7:C9"])

    def test_ContractSpreadsheetColumns_neighbouring_columns_stay_apart(self):
        cells = ["Data!B2", "Data!C2", "Data!B3", "Data!C3"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(["Data!B2:B3", "Data!C2:C3"])

    def test_ContractSpreadsheetColumns_cells_in_a_row_stay_single(self):
        cells = ["Data!B2", "Data!C2", "Data!D2"]
        expected = ["Data!B2", "Data!C2", "Data!D2"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_sheets_stay_apart(self):
        cells = ["Jan!B2", "Jan!B3", "Feb!B4", "Feb!B5"]
        expected = ["Jan!B2:B3", "Feb!B4:B5"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_quoted_sheet_names(self):
        cells = ["'6 - Ratios'!C73", "'6 - Ratios'!C74", "'O''Brien'!B2", "'O''Brien'!B3",
                 "'2024'!B2", "'Extra \"Q1\" (year''s end)'!B3", "'Extra \"Q1\" (year''s end)'!B4"]
        expected = ["'6 - Ratios'!C73:C74", "'O''Brien'!B2:B3", "'2024'!B2",
                    "'Extra \"Q1\" (year''s end)'!B3:B4"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_columns_after_Z(self):
        cells = ["Data!Z5", "Data!Z6", "Data!AA5", "Data!AA6", "Data!AF10", "Data!AF11",
                 "Data!AF12", "Data!XFD1", "Data!XFD2"]
        expected = ["Data!Z5:Z6", "Data!AA5:AA6", "Data!AF10:AF12", "Data!XFD1:XFD2"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_long_row_numbers(self):
        cells = ["Data!B99", "Data!B100", "Data!B101", "Data!A1048575", "Data!A1048576"]
        expected = ["Data!B99:B101", "Data!A1048575:A1048576"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumns_absolute_references(self):
        cells = ["Data!$B$2", "Data!B2", "Data!B$3", "Data!$B4"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(["Data!B2:B4"])

    def test_ContractSpreadsheetColumns_no_cells(self):
        assert contract_spreadsheet_columns([]) == []



class TestContractSpreadsheetRows:
    def test_ContractSpreadsheetRows_consecutive_columns_make_one_range(self):
        cells = ["Data!B2", "Data!C2", "Data!D2"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["Data!B2:D2"])

    def test_ContractSpreadsheetRows_gaps_split_the_row(self):
        cells = ["Data!B2", "Data!C2", "Data!E2", "Data!G2", "Data!H2"]
        expected = ["Data!B2:C2", "Data!E2", "Data!G2:H2"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_unsorted_and_repeated_cells(self):
        cells = ["Data!D7", "Data!B7", "Data!C7", "Data!B7"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["Data!B7:D7"])

    def test_ContractSpreadsheetRows_neighbouring_rows_stay_apart(self):
        cells = ["Data!B2", "Data!C2", "Data!B3", "Data!C3"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["Data!B2:C2", "Data!B3:C3"])

    def test_ContractSpreadsheetRows_cells_in_a_column_stay_single(self):
        cells = ["Data!B2", "Data!B3", "Data!B4"]
        expected = ["Data!B2", "Data!B3", "Data!B4"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_sheets_stay_apart(self):
        cells = ["Jan!B2", "Jan!C2", "Feb!D2", "Feb!E2"]
        expected = ["Jan!B2:C2", "Feb!D2:E2"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_quoted_sheet_names(self):
        cells = ["'6 - Ratios'!C73", "'6 - Ratios'!D73", "'O''Brien'!B2", "'O''Brien'!C2",
                 "'2024'!B2", "'2024'!C2", "'Extra \"Q1\" (year''s end)'!B3",
                 "'Extra \"Q1\" (year''s end)'!C3"]
        expected = ["'6 - Ratios'!C73:D73", "'O''Brien'!B2:C2", "'2024'!B2:C2",
                    "'Extra \"Q1\" (year''s end)'!B3:C3"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_runs_after_Z(self):
        cells = ["Data!Y5", "Data!Z5", "Data!AA5", "Data!AB5", "Data!XFC9", "Data!XFD9"]
        expected = ["Data!Y5:AB5", "Data!XFC9:XFD9"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_thirty_year_columns(self):
        columns = [chr(c) for c in range(ord("C"), ord("Z") + 1)] + ["A" + c for c in "ABCDEF"]
        cells = [f"Data!{column}6" for column in columns]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["Data!C6:AF6"])

    def test_ContractSpreadsheetRows_absolute_references(self):
        cells = ["Data!$B$2", "Data!B2", "Data!C$2", "Data!$D2"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["Data!B2:D2"])

    def test_ContractSpreadsheetRows_no_cells(self):
        assert contract_spreadsheet_rows([]) == []



class TestContractSpreadsheetColumnRanges:
    def test_ContractSpreadsheetColumnRanges_same_rows_in_neighbouring_columns_merge(self):
        cells = ["Data!B2:B4", "Data!C2:C4", "Data!D2:D4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["Data!B2:D4"])

    def test_ContractSpreadsheetColumnRanges_unsorted_columns(self):
        cells = ["Data!E2:E4", "Data!C2:C4", "Data!D2:D4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["Data!C2:E4"])

    def test_ContractSpreadsheetColumnRanges_a_run_and_a_range_apart(self):
        cells = ["Data!B2:B4", "Data!C2:C4", "Data!F2:F4"]
        expected = ["Data!B2:C4", "Data!F2:F4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_two_runs_with_the_same_rows(self):
        cells = ["Data!B2:B4", "Data!C2:C4", "Data!F2:F4", "Data!G2:G4"]
        expected = ["Data!B2:C4", "Data!F2:G4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_different_rows_stay_apart(self):
        cells = ["Data!B2:B4", "Data!C3:C5", "Data!D2:D5"]
        expected = ["Data!B2:B4", "Data!C3:C5", "Data!D2:D5"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_row_ranges_in_consecutive_rows_stay_apart(self):
        cells = ["Data!B2:D2", "Data!B3:D3"]
        expected = ["Data!B2:D2", "Data!B3:D3"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_single_cells_pass_through(self):
        cells = ["Data!B2:B4", "Data!C2:C4", "Data!E7", "Data!G9"]
        expected = ["Data!B2:C4", "Data!E7", "Data!G9"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_sheets_stay_apart(self):
        cells = ["Jan!B2:B4", "Feb!C2:C4", "Jan!C2:C4"]
        expected = ["Jan!B2:C4", "Feb!C2:C4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_quoted_sheet_names(self):
        cells = ["'6 - Ratios'!C70:C73", "'6 - Ratios'!D70:D73", "'O''Brien'!B2:B3",
                 "'O''Brien'!C2:C3"]
        expected = ["'6 - Ratios'!C70:D73", "'O''Brien'!B2:C3"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_columns_after_Z(self):
        cells = ["Data!AA5:AA9", "Data!Z5:Z9", "Data!AB5:AB9", "Data!XFD1:XFD3", "Data!XFC1:XFC3"]
        expected = ["Data!Z5:AB9", "Data!XFC1:XFD3"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetColumnRanges_absolute_references(self):
        cells = ["Data!$B$2:$B$4", "Data!C2:C4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["Data!B2:C4"])

    def test_ContractSpreadsheetColumnRanges_no_ranges(self):
        assert contract_spreadsheet_column_ranges([]) == []



class TestContractSpreadsheetRowRanges:
    def test_ContractSpreadsheetRowRanges_same_columns_in_consecutive_rows_merge(self):
        cells = ["Data!B2:D2", "Data!B3:D3", "Data!B4:D4"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["Data!B2:D4"])

    def test_ContractSpreadsheetRowRanges_unsorted_rows(self):
        cells = ["Data!B10:D10", "Data!B9:D9", "Data!B11:D11"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["Data!B9:D11"])

    def test_ContractSpreadsheetRowRanges_a_run_and_a_range_apart(self):
        cells = ["Data!B2:D2", "Data!B3:D3", "Data!B6:D6"]
        expected = ["Data!B2:D3", "Data!B6:D6"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_two_runs_with_the_same_columns(self):
        cells = ["Data!B2:D2", "Data!B3:D3", "Data!B6:D6", "Data!B7:D7"]
        expected = ["Data!B2:D3", "Data!B6:D7"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_different_columns_stay_apart(self):
        cells = ["Data!B2:D2", "Data!C3:E3", "Data!B4:E4"]
        expected = ["Data!B2:D2", "Data!C3:E3", "Data!B4:E4"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_column_ranges_in_neighbouring_columns_stay_apart(self):
        cells = ["Data!B2:B4", "Data!C2:C4"]
        expected = ["Data!B2:B4", "Data!C2:C4"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_single_cells_pass_through(self):
        cells = ["Data!B2:D2", "Data!B3:D3", "Data!F7", "Data!H9"]
        expected = ["Data!B2:D3", "Data!F7", "Data!H9"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_sheets_stay_apart(self):
        cells = ["Jan!B2:D2", "Feb!B3:D3", "Jan!B3:D3"]
        expected = ["Jan!B2:D3", "Feb!B3:D3"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_quoted_sheet_names(self):
        cells = ["'6 - Ratios'!C70:F70", "'6 - Ratios'!C71:F71", "'O''Brien'!B2:C2",
                 "'O''Brien'!B3:C3"]
        expected = ["'6 - Ratios'!C70:F71", "'O''Brien'!B2:C3"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_columns_after_Z(self):
        cells = ["Data!Y5:AB5", "Data!Y6:AB6", "Data!XFC9:XFD9", "Data!XFC10:XFD10"]
        expected = ["Data!Y5:AB6", "Data!XFC9:XFD10"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(expected)

    def test_ContractSpreadsheetRowRanges_absolute_references(self):
        cells = ["Data!$B$2:$D$2", "Data!B3:D3"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["Data!B2:D3"])

    def test_ContractSpreadsheetRowRanges_no_ranges(self):
        assert contract_spreadsheet_row_ranges([]) == []



class TestExample11C73:
    def test_ex11_C73_321_distinct_cells(self):
        assert [len(C73_CELLS), len(set(flatten(cells_of(cell) for cell in C73_CELLS)))] == [321, 321]

    def test_ex11_C73_ContractSpreadsheetColumns(self):
        expected = [True, True, True, 35, 109]
        out = contract_spreadsheet_columns(C73_CELLS)
        assert [exact_cover(out, C73_CELLS), all(map(one_column, out)),
                no_touching_pair(touch_vertically, out), *count_ranges(out)] == expected

    def test_ex11_C73_ContractSpreadsheetRows(self):
        expected = [True, True, True, 52, 48]
        out = contract_spreadsheet_rows(C73_CELLS)
        assert [exact_cover(out, C73_CELLS), all(map(one_row, out)),
                no_touching_pair(touch_horizontally, out), *count_ranges(out)] == expected

    def test_ex11_C73_columns_then_rows(self):
        expected = [True, 46, 19]
        out = columns_then_rows(C73_CELLS)
        assert [exact_cover(out, C73_CELLS), *count_ranges(out)] == expected

    def test_ex11_C73_rows_then_columns(self):
        expected = [True, 62, 13]
        out = rows_then_columns(C73_CELLS)
        assert [exact_cover(out, C73_CELLS), *count_ranges(out)] == expected

    def test_ex11_C73_ContractSpreadsheetColumnRanges(self):
        out = contract_spreadsheet_column_ranges(columns_then_rows(C73_CELLS))
        assert sorted(out) == sorted(C73_RANGES_BY_COLUMNS)

    def test_ex11_C73_ContractSpreadsheetColumnRanges_exact_cover(self):
        expected = [True, True, 27, 19]
        out = contract_spreadsheet_column_ranges(columns_then_rows(C73_CELLS))
        assert [exact_cover(out, C73_CELLS), no_touching_pair(touch_horizontally, out),
                *count_ranges(out)] == expected

    def test_ex11_C73_ContractSpreadsheetColumnRanges_second_pass_changes_nothing(self):
        assert sorted(contract_spreadsheet_column_ranges(C73_RANGES_BY_COLUMNS)) == sorted(C73_RANGES_BY_COLUMNS)

    def test_ex11_C73_ContractSpreadsheetRowRanges(self):
        out = contract_spreadsheet_row_ranges(rows_then_columns(C73_CELLS))
        assert sorted(out) == sorted(C73_RANGES_BY_ROWS)

    def test_ex11_C73_ContractSpreadsheetRowRanges_exact_cover(self):
        expected = [True, True, 27, 13]
        out = contract_spreadsheet_row_ranges(rows_then_columns(C73_CELLS))
        assert [exact_cover(out, C73_CELLS), no_touching_pair(touch_vertically, out),
                *count_ranges(out)] == expected

    def test_ex11_C73_ContractSpreadsheetRowRanges_second_pass_changes_nothing(self):
        assert sorted(contract_spreadsheet_row_ranges(C73_RANGES_BY_ROWS)) == sorted(C73_RANGES_BY_ROWS)

    def test_ex11_C73_Scope_example_of_ResourceDefinition(self):
        expected = [321, 100, 75, 40]
        runs = rows_then_columns(C73_CELLS)
        assert [len(C73_CELLS), len(contract_spreadsheet_rows(C73_CELLS)), len(runs),
                len(contract_spreadsheet_row_ranges(runs))] == expected

    def test_ex11_C73_SpreadsheetParse_expands_the_row_ranges_back(self):
        ranges = contract_spreadsheet_row_ranges(rows_then_columns(C73_CELLS))
        assert sorted(flatten(map(spreadsheet_parse, ranges))) == sorted(C73_CELLS)

    def test_ex11_C73_SpreadsheetParse_expands_the_column_ranges_back(self):
        ranges = contract_spreadsheet_column_ranges(columns_then_rows(C73_CELLS))
        assert sorted(flatten(map(spreadsheet_parse, ranges))) == sorted(C73_CELLS)



class TestSpreadsheetContract:
    def test_SpreadsheetContract_ex11_C73_shorter_pipeline(self):
        assert sorted(spreadsheet_contract(C73_CELLS)) == sorted(C73_RANGES_BY_ROWS)

    def test_SpreadsheetContract_no_cells(self):
        assert spreadsheet_contract([]) == []

    def test_SpreadsheetContract_ex11_C73_with_defined_names(self):
        out = spreadsheet_contract(C73_CELLS + ["start", "end"])
        assert sorted(out) == sorted(C73_RANGES_BY_ROWS + ["start", "end"])

    def test_SpreadsheetContract_workbook_and_sheet_names_pass_through(self):
        cells = ["start", "Data!B2", "end", "Data!B3", "start",
                 "'E - Bank Loan Schedule'!Loan_amount"]
        expected = ["Data!B2:B3", "start", "end", "'E - Bank Loan Schedule'!Loan_amount"]
        assert sorted(spreadsheet_contract(cells)) == sorted(expected)

    def test_SpreadsheetContract_ex11_C73_SpreadsheetExpand_gives_the_labels_back(self):
        labels = C73_CELLS + ["start", "end"]
        assert sorted(flatten(map(spreadsheet_expand, spreadsheet_contract(labels)))) == sorted(labels)



class TestCellsWithoutSheet:
    def test_ContractSpreadsheetColumns_cells_without_sheet(self):
        assert sorted(contract_spreadsheet_columns(["B2", "B3", "C5"])) == sorted(["B2:B3", "C5"])

    def test_ContractSpreadsheetRows_cells_without_sheet(self):
        assert sorted(contract_spreadsheet_rows(["B2", "C2", "E5"])) == sorted(["B2:C2", "E5"])

    def test_ContractSpreadsheetColumnRanges_ranges_without_sheet(self):
        cells = ["B2:B4", "C2:C4", "E5"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["B2:C4", "E5"])

    def test_ContractSpreadsheetRowRanges_ranges_without_sheet(self):
        cells = ["B2:D2", "B3:D3", "F5"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["B2:D3", "F5"])



class TestExclamationMarkInSheetName:
    def test_ContractSpreadsheetColumns_exclamation_mark_in_sheet_name(self):
        cells = ["'Q1!'!B2", "'Q1!'!B3"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(["'Q1!'!B2:B3"])

    def test_ContractSpreadsheetRows_exclamation_mark_in_sheet_name(self):
        cells = ["'Q1!'!B2", "'Q1!'!C2"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(["'Q1!'!B2:C2"])

    def test_ContractSpreadsheetColumnRanges_exclamation_mark_in_sheet_name(self):
        cells = ["'Q1!'!B2:B3", "'Q1!'!C2:C3"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["'Q1!'!B2:C3"])

    def test_ContractSpreadsheetRowRanges_exclamation_mark_in_sheet_name(self):
        cells = ["'Q1!'!B2:C2", "'Q1!'!B3:C3"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["'Q1!'!B2:C3"])



class TestRangesMoreThanOneCellThick:
    def test_ContractSpreadsheetColumnRanges_wider_ranges_side_by_side(self):
        cells = ["Data!B2:C4", "Data!D2:D4", "Data!E2:F4"]
        assert sorted(contract_spreadsheet_column_ranges(cells)) == sorted(["Data!B2:F4"])

    def test_ContractSpreadsheetRowRanges_taller_ranges_on_top_of_each_other(self):
        cells = ["Data!B2:D3", "Data!B4:D4", "Data!B5:D6"]
        assert sorted(contract_spreadsheet_row_ranges(cells)) == sorted(["Data!B2:D6"])



class TestDefinedNamesAmongTheCells:
    def test_ContractSpreadsheetColumns_defined_names_pass_through(self):
        cells = ["start", "Data!B2", "end", "Data!B3", "start",
                 "'E - Bank Loan Schedule'!Loan_amount"]
        expected = ["Data!B2:B3", "start", "end", "'E - Bank Loan Schedule'!Loan_amount"]
        assert sorted(contract_spreadsheet_columns(cells)) == sorted(expected)

    def test_ContractSpreadsheetRows_defined_names_pass_through(self):
        cells = ["start", "Data!B2", "end", "Data!C2", "start",
                 "'E - Bank Loan Schedule'!Loan_amount"]
        expected = ["Data!B2:C2", "start", "end", "'E - Bank Loan Schedule'!Loan_amount"]
        assert sorted(contract_spreadsheet_rows(cells)) == sorted(expected)
