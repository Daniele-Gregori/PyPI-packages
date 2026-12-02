"""Tests of ``spreadsheet_trace``.

The 124 ``VerificationTest`` of the definition notebook of the Wolfram
resource function ``SpreadsheetTrace`` 2.0.0 (``wolfram/Tests/Tracing.wlt``),
in the same order, one class for each of its sections; the test names carry
the TestIDs. The expected values are the Wolfram ones: ``s(k)`` stands for
``\\[FormalS][k]`` and ``ConditionalExpression(expr, {s(1): ..., ...})`` for
``ConditionalExpression[expr, s[1] == ... && ...]``. The last class is not in
the Wolfram suite.
"""

import pytest

from spreadsheet_toolkit import (
    ABORTED,
    ConditionalExpression,
    FormalS,
    Missing,
    import_all,
    spreadsheet_import,
    spreadsheet_trace,
)

s = FormalS


def wl_depth(expr):
    """Wolfram Language ``Depth``: 1 for atoms, 2 for ``s[k]``."""
    if isinstance(expr, list):
        return 1 + max((wl_depth(e) for e in expr), default=1)
    return 2 if isinstance(expr, (FormalS, Missing)) else 1


def wl_length(expr):
    """Wolfram Language ``Length``: 0 for atoms (strings, numbers)."""
    if isinstance(expr, list):
        return len(expr)
    return 1 if isinstance(expr, (FormalS, Missing)) else 0


def count_cells(trace):
    """``Count[trace, {_String, ___}, {0, Infinity}]``: the cells of a plain trace."""
    count, stack = 0, [trace]
    while stack:
        e = stack.pop()
        if isinstance(e, list):
            count += bool(e) and isinstance(e[0], str)
            stack.extend(e)
    return count


def plain(ce):
    """``ce[[1]] //. definitions``: the trace with each symbol replaced by its sub-trace."""
    expanded = {}

    def expand(e):
        if isinstance(e, FormalS):
            if e not in expanded:
                expanded[e] = expand(ce.condition[e])
            return expanded[e]
        return [expand(x) for x in e] if isinstance(e, list) else e

    return expand(ce.expr)


def plain_size(ce):
    """The number of cells of the plain trace, counted on the symbolic one."""
    sizes = {}  # of the symbols, and of the lists by id
    stack = [ce.expr]
    while stack:
        e = stack[-1]
        parts = [x for x in (ce.condition[e] if isinstance(e, FormalS) else e)[2:] if isinstance(x, (list, FormalS))]
        keys = [x if isinstance(x, FormalS) else id(x) for x in parts]
        missing = [x for x, key in zip(parts, keys) if key not in sizes]
        if missing:
            stack.extend(missing)
        else:
            sizes[e if isinstance(e, FormalS) else id(e)] = 1 + sum(sizes[key] for key in keys)
            stack.pop()
    return sizes[id(ce.expr)]


# the defined names of example 11 as the Wolfram Import of "NamedRanges"
NAMED_RANGES_11 = {
    "input Leasing": {"start": ((10, 10), (5, 5)),
                      "end": ((10, 10), (9, 9)),
                      "Rate1": ((12, 12), (5, 5)),
                      "term": ((12, 12), (2, 2))},
    "E - Bank Loan Schedule": {"Loan_amount": ((11, 11), (3, 3)),
                               "Annual_rate": ((12, 12), (3, 3)),
                               "Years": ((13, 13), (3, 3)),
                               "Payments_per_year": ((14, 14), (3, 3)),
                               "Grace_years": ((15, 15), (3, 3)),
                               "Payment": ((18, 18), (3, 3))},
    "F - VAT Loan Schedule": {"Loan_amount": ((11, 11), (3, 3)),
                              "Annual_rate": ((12, 12), (3, 3)),
                              "Years": ((13, 13), (3, 3)),
                              "Payments_per_year": ((14, 14), (3, 3)),
                              "Grace_years": ((15, 15), (3, 3)),
                              "Payment": ((18, 18), (3, 3))},
}


class TestValidation:
    def test_validation_bad_cell_unevaluated(self, file1):
        with pytest.raises((TypeError, ValueError)):
            spreadsheet_trace(file1, "ZZZ")

    def test_validation_empty_string_unevaluated(self, file1):
        with pytest.raises((TypeError, ValueError)):
            spreadsheet_trace(file1, "")

    def test_validation_numeric_string_unevaluated(self, file1):
        with pytest.raises((TypeError, ValueError)):
            spreadsheet_trace(file1, 123)



class TestLeafs:
    def test_ex1_A1_numeric_leaf(self, file1):
        assert spreadsheet_trace(file1, "A1") == ["A1", 10.0]

    def test_ex1_A5_string_leaf(self, file1):
        assert spreadsheet_trace(file1, "A5") == ["A5", "hello"]

    def test_ex1_C3_two_branches_shared_leaf(self, file1):
        expected = ["C3", "B3-A3", ["B3", "A3^2", ["A3", 5.0]], ["A3", 5.0]]
        assert spreadsheet_trace(file1, "C3") == expected



class TestFirstLevel:
    def test_ex1_C1_two_deps(self, file1):
        assert spreadsheet_trace(file1, "C1") == ["C1", "A1+B1", ["A1", 10.0], ["B1", 20.0]]

    def test_ex1_B3_single_dep(self, file1):
        assert spreadsheet_trace(file1, "B3") == ["B3", "A3^2", ["A3", 5.0]]

    def test_ex1_B5_LEN_text(self, file1):
        assert spreadsheet_trace(file1, "B5") == ["B5", "LEN(A5)", ["A5", "hello"]]



class TestHigherLevels:
    def test_ex1_D1_two_level_chain(self, file1):
        expected = ["D1", "C1*2", ["C1", "A1+B1", ["A1", 10.0], ["B1", 20.0]]]
        assert spreadsheet_trace(file1, "D1") == expected

    def test_ex1_E1_three_level_chain(self, file1):
        expected = ["E1", "D1+A1", ["D1", "C1*2", ["C1", "A1+B1", ["A1", 10.0], ["B1", 20.0]]],
                    ["A1", 10.0]]
        assert spreadsheet_trace(file1, "E1") == expected

    def test_ex2_D1_deep_converging_5_levels(self, file2):
        expected = ["D1", "C1+C5",
                    ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                     ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                    ["C5", "IF(C4>0,C4,0)",
                     ["C4", "C1-C3",
                      ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                       ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                      ["C3", "B4*2",
                       ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0],
                        ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]]],
                     ["C4", "C1-C3",
                      ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                       ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                      ["C3", "B4*2",
                       ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0],
                        ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]]]]]
        assert spreadsheet_trace(file2, "D1") == expected

    def test_ex3_B18_IF_formula_string(self, file3):
        expected = ["B18", 'IF(B17>0.5,"Dominant","Minor")',
                    ["B17", "B16/E9",
                     ["B16", 'SUMIF(B2:B7,"Electronics",E2:E7)', ["B2", "Electronics"],
                      ["B3", "Electronics"], ["B4", "Home"], ["B5", "Home"], ["B6", "Industrial"],
                      ["B7", "Industrial"], ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                      ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]],
                      ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                      ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]],
                      ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]],
                      ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]]],
                     ["E9", "SUM(E2:E7)", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                      ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]],
                      ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                      ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]],
                      ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]],
                      ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]]]]]
        assert spreadsheet_trace(file3, "B18") == expected



class TestDollar:
    def test_ex3_F2_absolute_ref_leaf(self, file3):
        expected = ["F2", "E2*$B$10", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]], ["B10", 0.22]]
        assert spreadsheet_trace(file3, "F2") == expected

    def test_ex3_G2_chain_through_absolute_ref(self, file3):
        expected = ["G2", "E2+F2", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                    ["F2", "E2*$B$10", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]], ["B10", 0.22]]]
        assert spreadsheet_trace(file3, "G2") == expected

    def test_ex3_F9_SUM_of_absolute_ref_formulas(self, file3):
        expected = ["F9", "SUM(F2:F7)",
                    ["F2", "E2*$B$10", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]], ["B10", 0.22]],
                    ["F3", "E3*$B$10", ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]], ["B10", 0.22]],
                    ["F4", "E4*$B$10", ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                     ["B10", 0.22]],
                    ["F5", "E5*$B$10", ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]], ["B10", 0.22]],
                    ["F6", "E6*$B$10", ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]], ["B10", 0.22]],
                    ["F7", "E7*$B$10", ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]], ["B10", 0.22]]]
        assert spreadsheet_trace(file3, "F9") == expected



class TestDuplicates:
    def test_ex2_C5_IF_deep_duplicate_branches(self, file2):
        expected = ["C5", "IF(C4>0,C4,0)",
                    ["C4", "C1-C3",
                     ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                      ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                     ["C3", "B4*2",
                      ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0],
                       ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]]],
                    ["C4", "C1-C3",
                     ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                      ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                     ["C3", "B4*2",
                      ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0],
                       ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]]]]
        assert spreadsheet_trace(file2, "C5") == expected

    def test_ex2_C5_IF_deep_no_duplicate_branches(self, file2):
        expected = ["C5", "IF(C4>0,C4,0)",
                    ["C4", "C1-C3",
                     ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                      ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                     ["C3", "B4*2",
                      ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0],
                       ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]]]]
        assert spreadsheet_trace(file2, "C5", trace_duplicates=False) == expected



class TestCellRanges:
    def test_ex2_B1_SUM_range(self, file2):
        expected = ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]]
        assert spreadsheet_trace(file2, "B1") == expected

    def test_ex2_B4_AVERAGE_full_range(self, file2):
        expected = ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0], ["A4", 31.0],
                    ["A5", 12.0], ["A6", 19.0]]
        assert spreadsheet_trace(file2, "B4") == expected

    def test_ex2_B5_MAX_range(self, file2):
        expected = ["B5", "MAX(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0], ["A4", 31.0],
                    ["A5", 12.0], ["A6", 19.0]]
        assert spreadsheet_trace(file2, "B5") == expected

    def test_ex2_C4_two_deep_branches(self, file2):
        expected = ["C4", "C1-C3",
                    ["C1", "B1+B2", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                     ["B2", "SUM(A4:A6)", ["A4", 31.0], ["A5", 12.0], ["A6", 19.0]]],
                    ["C3", "B4*2",
                     ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0], ["A4", 31.0],
                      ["A5", 12.0], ["A6", 19.0]]]]
        assert spreadsheet_trace(file2, "C4") == expected

    def test_ex2_D3_diamond_shared_leaves(self, file2):
        expected = ["D3", "B1*B4", ["B1", "SUM(A1:A3)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0]],
                    ["B4", "AVERAGE(A1:A6)", ["A1", 15.0], ["A2", 22.0], ["A3", 8.0], ["A4", 31.0],
                     ["A5", 12.0], ["A6", 19.0]]]
        assert spreadsheet_trace(file2, "D3") == expected

    def test_ex3_E9_SUM_of_formulas(self, file3):
        expected = ["E9", "SUM(E2:E7)", ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                    ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]],
                    ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                    ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]],
                    ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]],
                    ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]]]
        assert spreadsheet_trace(file3, "E9") == expected

    def test_ex3_B15_COUNTIF_string_range(self, file3):
        expected = ["B15", 'COUNTIF(B2:B7,"Electronics")', ["B2", "Electronics"],
                    ["B3", "Electronics"], ["B4", "Home"], ["B5", "Home"], ["B6", "Industrial"],
                    ["B7", "Industrial"]]
        assert spreadsheet_trace(file3, "B15") == expected

    def test_ex3_B16_SUMIF_two_ranges(self, file3):
        expected = ["B16", 'SUMIF(B2:B7,"Electronics",E2:E7)', ["B2", "Electronics"],
                    ["B3", "Electronics"], ["B4", "Home"], ["B5", "Home"], ["B6", "Industrial"],
                    ["B7", "Industrial"], ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                    ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]],
                    ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                    ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]],
                    ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]],
                    ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]]]
        assert spreadsheet_trace(file3, "B16") == expected

    def test_ex4_D14_SUM_12_formulas_length_14(self, file4):
        assert len(spreadsheet_trace(file4, "D14")) == 14

    def test_ex4_D14_first_subtree_D2(self, file4):
        expected = ["Input!D2", "B2-C2", ["Input!B2", 12000.0],
                    ["Input!C2", "B2*0.65", ["Input!B2", 12000.0]]]
        assert spreadsheet_trace(file4, "D14")[2] == expected



class TestCrossSheet:
    def test_ex4_C2_single_dep_first_sheet(self, file4):
        assert spreadsheet_trace(file4, "C2") == ["Input!C2", "B2*0.65", ["Input!B2", 12000.0]]

    def test_compat_ex4_B14_first_sheet_default(self, file4):
        expected = ["Input!B14", "SUM(B2:B13)", ["Input!B2", 12000.0], ["Input!B3", 15000.0],
                    ["Input!B4", 13500.0], ["Input!B5", 16000.0], ["Input!B6", 18000.0],
                    ["Input!B7", 22000.0], ["Input!B8", 25000.0], ["Input!B9", 24000.0],
                    ["Input!B10", 20000.0], ["Input!B11", 17000.0], ["Input!B12", 14000.0],
                    ["Input!B13", 19000.0]]
        assert spreadsheet_trace(file4, "B14") == expected

    def test_ex4_Summary_B3_cross_sheet_SUM(self, file4):
        expected = ["Summary!B3", "Input!B14",
                    ["Input!B14", "SUM(B2:B13)", ["Input!B2", 12000.0], ["Input!B3", 15000.0],
                     ["Input!B4", 13500.0], ["Input!B5", 16000.0], ["Input!B6", 18000.0],
                     ["Input!B7", 22000.0], ["Input!B8", 25000.0], ["Input!B9", 24000.0],
                     ["Input!B10", 20000.0], ["Input!B11", 17000.0], ["Input!B12", 14000.0],
                     ["Input!B13", 19000.0]]]
        assert spreadsheet_trace(file4, "Summary!B3") == expected

    def test_ex4_Summary_B8_cross_sheet_AVERAGE_range(self, file4):
        expected = ["Summary!B8", "AVERAGE(Input!B2:Input!B13)", ["Input!B2", 12000.0],
                    ["Input!B3", 15000.0], ["Input!B4", 13500.0], ["Input!B5", 16000.0],
                    ["Input!B6", 18000.0], ["Input!B7", 22000.0], ["Input!B8", 25000.0],
                    ["Input!B9", 24000.0], ["Input!B10", 20000.0], ["Input!B11", 17000.0],
                    ["Input!B12", 14000.0], ["Input!B13", 19000.0]]
        assert spreadsheet_trace(file4, "Summary!B8") == expected

    def test_ex4_Summary_B5_subtree_has_12_formulas(self, file4):
        assert len(spreadsheet_trace(file4, "Summary!B5")[2]) == 14

    def test_ex4_Summary_B6_two_branches(self, file4):
        assert len(spreadsheet_trace(file4, "Summary!B6")) == 4

    def test_ex6_Analysis_B3_cell_range_cross_sheet(self, file6):
        expected = ["Analysis!B3", "SUM(PnL!B3:H3)",
                    ["PnL!B3", "Revenue!B8",
                     ["Revenue!B8", "B5+B7",
                      ["Revenue!B5", "B3*B4",
                       ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                       ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]]],
                      ["Revenue!B7", 2000.0]]],
                    ["PnL!C3", "Revenue!C8",
                     ["Revenue!C8", "C5+C7",
                      ["Revenue!C5", "C3*C4",
                       ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                        ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                        ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]],
                    ["PnL!D3", "Revenue!D8",
                     ["Revenue!D8", "D5+D7",
                      ["Revenue!D5", "D3*D4",
                       ["Revenue!D3", "ROUND(C3*(1+Assumptions!$B$3),0)",
                        ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                         ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                         ["Assumptions!B3", 0.08]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!D4", "C4*(1+Assumptions!$B$5)",
                        ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                         ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                         ["Assumptions!B5", 0.03]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!D7", "C7*1.05",
                       ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]]],
                    ["PnL!E3", "Revenue!E8",
                     ["Revenue!E8", "E5+E7",
                      ["Revenue!E5", "E3*E4",
                       ["Revenue!E3", "ROUND(D3*(1+Assumptions!$B$3),0)",
                        ["Revenue!D3", "ROUND(C3*(1+Assumptions!$B$3),0)",
                         ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                          ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                          ["Assumptions!B3", 0.08]],
                         ["Assumptions!B3", 0.08]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!E4", "D4*(1+Assumptions!$B$5)",
                        ["Revenue!D4", "C4*(1+Assumptions!$B$5)",
                         ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                          ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                          ["Assumptions!B5", 0.03]],
                         ["Assumptions!B5", 0.03]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!E7", "D7*1.05",
                       ["Revenue!D7", "C7*1.05",
                        ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]]]],
                    ["PnL!F3", "Revenue!F8",
                     ["Revenue!F8", "F5+F7",
                      ["Revenue!F5", "F3*F4",
                       ["Revenue!F3", "ROUND(E3*(1+Assumptions!$B$3),0)",
                        ["Revenue!E3", "ROUND(D3*(1+Assumptions!$B$3),0)",
                         ["Revenue!D3", "ROUND(C3*(1+Assumptions!$B$3),0)",
                          ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                           ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                           ["Assumptions!B3", 0.08]],
                          ["Assumptions!B3", 0.08]],
                         ["Assumptions!B3", 0.08]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!F4", "E4*(1+Assumptions!$B$5)",
                        ["Revenue!E4", "D4*(1+Assumptions!$B$5)",
                         ["Revenue!D4", "C4*(1+Assumptions!$B$5)",
                          ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                           ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                           ["Assumptions!B5", 0.03]],
                          ["Assumptions!B5", 0.03]],
                         ["Assumptions!B5", 0.03]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!F7", "E7*1.05",
                       ["Revenue!E7", "D7*1.05",
                        ["Revenue!D7", "C7*1.05",
                         ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]]]]],
                    ["PnL!G3", "Revenue!G8",
                     ["Revenue!G8", "G5+G7",
                      ["Revenue!G5", "G3*G4",
                       ["Revenue!G3", "ROUND(F3*(1+Assumptions!$B$3),0)",
                        ["Revenue!F3", "ROUND(E3*(1+Assumptions!$B$3),0)",
                         ["Revenue!E3", "ROUND(D3*(1+Assumptions!$B$3),0)",
                          ["Revenue!D3", "ROUND(C3*(1+Assumptions!$B$3),0)",
                           ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                            ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                            ["Assumptions!B3", 0.08]],
                           ["Assumptions!B3", 0.08]],
                          ["Assumptions!B3", 0.08]],
                         ["Assumptions!B3", 0.08]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!G4", "F4*(1+Assumptions!$B$5)",
                        ["Revenue!F4", "E4*(1+Assumptions!$B$5)",
                         ["Revenue!E4", "D4*(1+Assumptions!$B$5)",
                          ["Revenue!D4", "C4*(1+Assumptions!$B$5)",
                           ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                            ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                            ["Assumptions!B5", 0.03]],
                           ["Assumptions!B5", 0.03]],
                          ["Assumptions!B5", 0.03]],
                         ["Assumptions!B5", 0.03]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!G7", "F7*1.05",
                       ["Revenue!F7", "E7*1.05",
                        ["Revenue!E7", "D7*1.05",
                         ["Revenue!D7", "C7*1.05",
                          ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]]]]]],
                    ["PnL!H3", "Revenue!H8",
                     ["Revenue!H8", "H5+H7",
                      ["Revenue!H5", "H3*H4",
                       ["Revenue!H3", "ROUND(G3*(1+Assumptions!$B$3),0)",
                        ["Revenue!G3", "ROUND(F3*(1+Assumptions!$B$3),0)",
                         ["Revenue!F3", "ROUND(E3*(1+Assumptions!$B$3),0)",
                          ["Revenue!E3", "ROUND(D3*(1+Assumptions!$B$3),0)",
                           ["Revenue!D3", "ROUND(C3*(1+Assumptions!$B$3),0)",
                            ["Revenue!C3", "ROUND(B3*(1+Assumptions!$B$3),0)",
                             ["Revenue!B3", "Assumptions!B7", ["Assumptions!B7", 1000.0]],
                             ["Assumptions!B3", 0.08]],
                            ["Assumptions!B3", 0.08]],
                           ["Assumptions!B3", 0.08]],
                          ["Assumptions!B3", 0.08]],
                         ["Assumptions!B3", 0.08]],
                        ["Assumptions!B3", 0.08]],
                       ["Revenue!H4", "G4*(1+Assumptions!$B$5)",
                        ["Revenue!G4", "F4*(1+Assumptions!$B$5)",
                         ["Revenue!F4", "E4*(1+Assumptions!$B$5)",
                          ["Revenue!E4", "D4*(1+Assumptions!$B$5)",
                           ["Revenue!D4", "C4*(1+Assumptions!$B$5)",
                            ["Revenue!C4", "B4*(1+Assumptions!$B$5)",
                             ["Revenue!B4", "Assumptions!B8", ["Assumptions!B8", 50.0]],
                             ["Assumptions!B5", 0.03]],
                            ["Assumptions!B5", 0.03]],
                           ["Assumptions!B5", 0.03]],
                          ["Assumptions!B5", 0.03]],
                         ["Assumptions!B5", 0.03]],
                        ["Assumptions!B5", 0.03]]],
                      ["Revenue!H7", "G7*1.05",
                       ["Revenue!G7", "F7*1.05",
                        ["Revenue!F7", "E7*1.05",
                         ["Revenue!E7", "D7*1.05",
                          ["Revenue!D7", "C7*1.05",
                           ["Revenue!C7", "B7*1.05", ["Revenue!B7", 2000.0]]]]]]]]]]
        assert spreadsheet_trace(file6, "Analysis!B3") == expected

    def test_ex9_Config_B16_sheeted_input(self, file9):
        expected = ["Config!B16", "AVERAGE(B5,B6)", ["Config!B5", 0.25], ["Config!B6", 0.3]]
        assert spreadsheet_trace(file9, "Config!B16") == expected

    def test_ex9_B16_plain_matches_Config(self, file9):
        expected = ["Config!B16", "AVERAGE(B5,B6)", ["Config!B5", 0.25], ["Config!B6", 0.3]]
        assert spreadsheet_trace(file9, "B16") == expected

    def test_ex9_Config_B17_chain(self, file9):
        expected = ["Config!B17", "1-B16",
                    ["Config!B16", "AVERAGE(B5,B6)", ["Config!B5", 0.25], ["Config!B6", 0.3]]]
        assert spreadsheet_trace(file9, "Config!B17") == expected

    def test_ex10_B2_cross_sheet_leaf(self, file10):
        assert spreadsheet_trace(file10, "B2") == ["Summary!B2", "Data!A1", ["Data!A1", 10.0]]

    def test_ex10_B4_cross_sheet_to_formula(self, file10):
        expected = ["Summary!B4", "Data!B1",
                    ["Data!B1", "SUM(A1:A3)", ["Data!A1", 10.0], ["Data!A2", 20.0],
                     ["Data!A3", 30.0]]]
        assert spreadsheet_trace(file10, "B4") == expected

    def test_ex10_B5_local_to_cross_sheet(self, file10):
        expected = ["Summary!B5", "B2+B3", ["Summary!B2", "Data!A1", ["Data!A1", 10.0]],
                    ["Summary!B3", "Data!A2", ["Data!A2", 20.0]]]
        assert spreadsheet_trace(file10, "B5") == expected

    def test_ex10_B6_mixed_deps(self, file10):
        expected = ["Summary!B6", "B2+Data!A3", ["Summary!B2", "Data!A1", ["Data!A1", 10.0]],
                    ["Data!A3", 30.0]]
        assert spreadsheet_trace(file10, "B6") == expected



class TestColumnRanges:
    def test_col_range_ex5_Orders_D2_length_30(self, file5):
        assert len(spreadsheet_trace(file5, "Orders!D2")) == 30

    def test_col_range_ex5_all_VLOOKUP_rows_dimension(self, file5):
        traces = [spreadsheet_trace(file5, f"Orders!D{i}") for i in range(2, 12)]
        assert [len(trace) for trace in traces] == [30] * 10

    def test_col_range_ex5_G2_deep_chain_explicit(self, file5):
        expected = ["Orders!G2", "E2*(1-F2)",
                    ["Orders!E2", "C2*D2", ["Orders!C2", 2.0],
                     ["Orders!D2", "VLOOKUP(B2,Products!A:C,3,FALSE)", ["Orders!B2", 101.0],
                      ["Products!A1", "ProductID"], ["Products!A2", 101.0], ["Products!A3", 102.0],
                      ["Products!A4", 103.0], ["Products!A5", 104.0], ["Products!A6", 105.0],
                      ["Products!A7", 106.0], ["Products!A8", 107.0], ["Products!A9", 108.0],
                      ["Products!B1", "Name"], ["Products!B2", "Laptop"], ["Products!B3", "Mouse"],
                      ["Products!B4", "Desk"], ["Products!B5", "Chair"], ["Products!B6", "Monitor"],
                      ["Products!B7", "Keyboard"], ["Products!B8", "Lamp"],
                      ["Products!B9", "Headset"], ["Products!C1", "UnitPrice"],
                      ["Products!C2", 999.99], ["Products!C3", 29.99], ["Products!C4", 249.99],
                      ["Products!C5", 349.99], ["Products!C6", 449.99], ["Products!C7", 79.99],
                      ["Products!C8", 59.99], ["Products!C9", 129.99]]],
                    ["Orders!F2", "IF(C2>=5,0.1,0)", ["Orders!C2", 2.0]]]
        assert spreadsheet_trace(file5, "Orders!G2") == expected

    def test_col_range_ex5_Dashboard_B3_depth_6(self, file5):
        assert wl_depth(spreadsheet_trace(file5, "Dashboard!B3")) == 6

    def test_col_range_ex5_Dashboard_B3_depth_list(self, file5):
        expected = [1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
        trace = spreadsheet_trace(file5, "Dashboard!B3")
        assert [wl_depth(e) for e in trace[2]] == expected

    def test_col_range_ex5_Dashboard_B3_depth_list_2(self, file5):
        expected = [[1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3],
                    [1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3], [1, 1, 2, 3]]
        trace = spreadsheet_trace(file5, "Dashboard!B3")
        assert [[wl_depth(e) for e in subtrace] for subtrace in trace[2][2:]] == expected

    def test_col_range_ex7_Budget_B4_len_total(self, file7):
        assert len(spreadsheet_trace(file7, "Budget!B4").expr) == 39

    def test_col_range_ex7_Budget_B4_len_upto_22(self, file7):
        expected = [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
        trace = spreadsheet_trace(file7, "Budget!B4").expr
        assert [wl_length(e) for e in trace[:22]] == expected

    def test_col_range_ex7_Budget_B4_depth_after_22(self, file7):
        expected = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3]
        trace = spreadsheet_trace(file7, "Budget!B4").expr
        assert [wl_depth(e) for e in trace[22:]] == expected



class TestNestedFormulas:
    def test_ex3_B19_nested_ROUND_AVERAGE(self, file3):
        expected = ["B19", "ROUND(AVERAGE(E2:E7)*1.1, 2)",
                    ["E2", "C2*D2", ["C2", 25.5], ["D2", 100.0]],
                    ["E3", "C3*D3", ["C3", 42.0], ["D3", 75.0]],
                    ["E4", "C4*D4", ["C4", 18.99], ["D4", 200.0]],
                    ["E5", "C5*D5", ["C5", 35.0], ["D5", 150.0]],
                    ["E6", "C6*D6", ["C6", 89.99], ["D6", 50.0]],
                    ["E7", "C7*D7", ["C7", 120.0], ["D7", 30.0]]]
        assert spreadsheet_trace(file3, "B19") == expected

    def test_ex6_B16_PMT_three_leaf_deps(self, file6):
        expected = ["Assumptions!B16", "PMT(B13,B14,-B12)", ["Assumptions!B13", 0.05],
                    ["Assumptions!B14", 5.0], ["Assumptions!B12", 100000.0]]
        assert spreadsheet_trace(file6, "B16") == expected

    def test_ex6_B18_nested_ROUND_with_chain(self, file6):
        expected = ["Assumptions!B18", "ROUND(B10/(B8-B17),0)", ["Assumptions!B10", 5000.0],
                    ["Assumptions!B8", 50.0],
                    ["Assumptions!B17", "B9*(1+B5)", ["Assumptions!B9", 30.0],
                     ["Assumptions!B5", 0.03]]]
        assert spreadsheet_trace(file6, "B18") == expected

    def test_ex8_B10_INDEX_MATCH_MAX_nested(self, file8):
        expected = ["Suppliers!B10", "INDEX(B2:B6,MATCH(MAX(E2:E6),E2:E6,0))",
                    ["Suppliers!B2", "Acme Corp"], ["Suppliers!B3", "GlobalParts"],
                    ["Suppliers!B4", "EastMfg"], ["Suppliers!B5", "NordicSupply"],
                    ["Suppliers!B6", "MediterraneanCo"], ["Suppliers!E2", 0.95],
                    ["Suppliers!E3", 0.92], ["Suppliers!E4", 0.88], ["Suppliers!E5", 0.97],
                    ["Suppliers!E6", 0.9], ["Suppliers!E2", 0.95], ["Suppliers!E3", 0.92],
                    ["Suppliers!E4", 0.88], ["Suppliers!E5", 0.97], ["Suppliers!E6", 0.9]]
        assert spreadsheet_trace(file8, "B10") == expected

    def test_col_range_ex8_Catalog_I2_nested(self, file8):
        expected = ["Catalog!I2", 'IFERROR(INDEX(Suppliers!D:D,MATCH(D2,Suppliers!A:A,0)),"N/A")',
                    ["Suppliers!D1", "Lead Time (days)"], ["Suppliers!D2", 7.0],
                    ["Suppliers!D3", 14.0], ["Suppliers!D4", 21.0], ["Suppliers!D5", 10.0],
                    ["Suppliers!D6", 12.0], ["Suppliers!D7", ""], ["Suppliers!D8", ""],
                    ["Suppliers!D9", ""], ["Suppliers!D10", ""], ["Suppliers!D11", ""],
                    ["Catalog!D2", "SUP01"], ["Suppliers!A1", "SupplierID"],
                    ["Suppliers!A2", "SUP01"], ["Suppliers!A3", "SUP02"], ["Suppliers!A4", "SUP03"],
                    ["Suppliers!A5", "SUP04"], ["Suppliers!A6", "SUP05"], ["Suppliers!A7", ""],
                    ["Suppliers!A8", "Avg Lead Time"], ["Suppliers!A9", "Avg Reliability"],
                    ["Suppliers!A10", "Best Supplier"], ["Suppliers!A11", "Gold Suppliers"]]
        assert spreadsheet_trace(file8, "Catalog!I2") == expected



class TestSheetNames:
    def test_ex11_sheet_with_brackets_comma_and_euro_sign_dollar_ranges(self, file11):
        expected = [["'Monthly Costs (1st year,€)'!F22",
                     "+((SUM('Monthly Revenue (1st year, €)'!F$43:F$46))*36%)+SUM('Monthly Revenue (1st year, €)'!F$48:F$55)*38%"],
                    ["'Monthly Revenue (1st year, €)'!F43", "'Monthly Revenue (1st year, €)'!F44",
                     "'Monthly Revenue (1st year, €)'!F45", "'Monthly Revenue (1st year, €)'!F46",
                     "'Monthly Revenue (1st year, €)'!F48", "'Monthly Revenue (1st year, €)'!F49",
                     "'Monthly Revenue (1st year, €)'!F50", "'Monthly Revenue (1st year, €)'!F51",
                     "'Monthly Revenue (1st year, €)'!F52", "'Monthly Revenue (1st year, €)'!F53",
                     "'Monthly Revenue (1st year, €)'!F54", "'Monthly Revenue (1st year, €)'!F55"]]
        t = spreadsheet_trace(file11, "Monthly Costs (1st year,€)!F22")
        assert [t[:2], [e[0] for e in t[2:]]] == expected

    def test_ex11_sheet_with_brackets_and_quotes(self, file11):
        expected = ["'6 - Ratios'!B101",
                    "IF(B86<=0,\"n/a (year's end)\",'Extra \"Q1\" (year''s end)'!B2)+SUM('Extra \"Q1\" (year''s end)'!B3:B4)",
                    ["'6 - Ratios'!B86", 1.2], ["'Extra \"Q1\" (year''s end)'!B2", 5.0],
                    ["'Extra \"Q1\" (year''s end)'!B3", 6.0],
                    ["'Extra \"Q1\" (year''s end)'!B4", 7.0]]
        assert spreadsheet_trace(file11, "6 - Ratios!B101") == expected

    def test_ex11_sheet_with_brackets_and_quotes_quoted_argument(self, file11):
        expected = ["'Extra \"Q1\" (year''s end)'!B2", 5.0]
        assert spreadsheet_trace(file11, "'Extra \"Q1\" (year''s end)'!B2") == expected

    def test_ex11_sheet_with_brackets_and_quotes_plain_argument(self, file11):
        expected = ["'Extra \"Q1\" (year''s end)'!B2", 5.0]
        assert spreadsheet_trace(file11, "Extra \"Q1\" (year's end)!B2") == expected

    def test_ex11_sheet_starting_with_digit_horizontal_range(self, file11):
        expected = [["'6 - Ratios'!B70", "SUM('2 - Operating Revenue and Costs'!C3:AF3)"], 32,
                    ["'2 - Operating Revenue and Costs'!C3", 153.0],
                    ["'2 - Operating Revenue and Costs'!AF3", 153.0]]
        t = spreadsheet_trace(file11, "6 - Ratios!B70")
        assert [t[:2], len(t), t[2], t[-1]] == expected

    def test_ex11_sheet_with_leading_space(self, file11):
        expected = ["'6 - Ratios'!B71", "+' B - Capex and Depreciation'!B5",
                    ["' B - Capex and Depreciation'!B5", "+'Technical Data'!B14",
                     ["'Technical Data'!B14", 320000.0]]]
        assert spreadsheet_trace(file11, "6 - Ratios!B71") == expected

    def test_ex11_unquoted_sheet_among_quoted_sheets(self, file11):
        expected = ["'6 - Ratios'!B90", "+checks!B2*2", ["checks!B2", 7.0]]
        assert spreadsheet_trace(file11, "6 - Ratios!B90") == expected

    def test_ex12_sheet_names_quoted_without_spaces(self, file12):
        expected = ["Calc!B5", "+'2024'!B2+'Q1'!B2", ["'2024'!B2", 100.0], ["'Q1'!B2", 10.0]]
        assert spreadsheet_trace(file12, "Calc!B5") == expected

    def test_ex12_apostrophe_in_sheet_name(self, file12):
        expected = ["Calc!B6", "+'O''Brien'!B2", ["'O''Brien'!B2", 3.0]]
        assert spreadsheet_trace(file12, "Calc!B6") == expected

    def test_ex12_references_to_a_sheet_not_in_the_workbook(self, file12):
        expected = ["Collegamenti!B3",
                    "+Altro!B2+SUM(Jan:Altro!B2)+SUM(Altro!A:A)+SUM(Altro!A1:B1)",
                    ["Altro!B2", Missing("UnknownSheet")],
                    ["Jan:Altro!B2", Missing("UnknownSheet")],
                    ["Altro!A:A", Missing("UnknownSheet")], ["Altro!A1", Missing("UnknownSheet")],
                    ["Altro!B1", Missing("UnknownSheet")]]
        assert spreadsheet_trace(file12, "Collegamenti!B3") == expected

    def test_ex12_starting_cell_on_a_sheet_not_in_the_workbook(self, file12):
        assert spreadsheet_trace(file12, "Altro!B2") == ["Altro!B2", Missing("UnknownSheet")]

    def test_ex12_many_sheets_in_one_formula(self, file12):
        expected = ["Calc!C2",
                    "Jan!B2+Feb!B2*'2024'!B2-'O''Brien'!B2+SUM(Jan:Mar!B2)+SUM('Q1'!A2:B2)",
                    ["Jan!B2", 1.0], ["Feb!B2", 2.0], ["'2024'!B2", 100.0], ["'O''Brien'!B2", 3.0],
                    ["Jan!B2", 1.0], ["Feb!B2", 2.0], ["Mar!B2", 3.0], ["'Q1'!A2", "Valore"],
                    ["'Q1'!B2", 10.0]]
        assert spreadsheet_trace(file12, "Calc!C2") == expected

    def test_ex11_sheet_name_with_two_apostrophes_in_formula(self, file11):
        expected = ["'6 - Ratios'!B100", "+'O ''''Brien'!B2*2", ["'O ''''Brien'!B2", 3.0]]
        assert spreadsheet_trace(file11, "6 - Ratios!B100") == expected

    def test_ex11_sheet_name_with_two_apostrophes_quoted_argument(self, file11):
        assert spreadsheet_trace(file11, "'O ''''Brien'!B2") == ["'O ''''Brien'!B2", 3.0]

    def test_ex11_sheet_name_with_two_apostrophes_plain_argument(self, file11):
        assert spreadsheet_trace(file11, "O ''Brien!B2") == ["'O ''''Brien'!B2", 3.0]



class TestExtraRanges:
    def test_ex11_2D_range(self, file11):
        expected = ["'input Leasing'!B25", "SUM(I20:J22)", ["'input Leasing'!I20", 4200.0],
                    ["'input Leasing'!J20", 4600.0], ["'input Leasing'!I21", 4200.0],
                    ["'input Leasing'!J21", 4600.0], ["'input Leasing'!I22", 4200.0],
                    ["'input Leasing'!J22", 4600.0]]
        assert spreadsheet_trace(file11, "input Leasing!B25") == expected

    def test_ex11_whole_column_range(self, file11):
        expected = ["'input Leasing'!B30", "VLOOKUP(B29,'Price Table'!A:C,3,FALSE)",
                    ["'input Leasing'!B29", 102.0], ["'Price Table'!A1", "Code"],
                    ["'Price Table'!A2", 101.0], ["'Price Table'!A3", 102.0],
                    ["'Price Table'!A4", 103.0], ["'Price Table'!B1", "Description"],
                    ["'Price Table'!B2", "Umbrella"], ["'Price Table'!B3", "Sunbed"],
                    ["'Price Table'!B4", "Cabana"], ["'Price Table'!C1", "Price"],
                    ["'Price Table'!C2", 25.0], ["'Price Table'!C3", 12.0],
                    ["'Price Table'!C4", 60.0]]
        assert spreadsheet_trace(file11, "input Leasing!B30") == expected

    def test_ex11_whole_column_range_on_sheet_with_digits(self, file11):
        expected = ["'input Leasing'!B31", "VLOOKUP(B29,'Price List 2025'!A:B,2,FALSE)",
                    ["'input Leasing'!B29", 102.0], ["'Price List 2025'!A1", "Code"],
                    ["'Price List 2025'!A2", 101.0], ["'Price List 2025'!A3", 102.0],
                    ["'Price List 2025'!B1", "Price"], ["'Price List 2025'!B2", 26.0],
                    ["'Price List 2025'!B3", 13.0]]
        assert spreadsheet_trace(file11, "input Leasing!B31") == expected

    def test_ex12_whole_column_range_same_sheet(self, file12):
        expected = ["Calc!B3", "SUM(D:D)", ["Calc!D1", 2.0], ["Calc!D2", 3.0], ["Calc!D3", 4.0],
                    ["Calc!D4", ""], ["Calc!D5", ""], ["Calc!D6", ""], ["Calc!D7", ""],
                    ["Calc!D8", ""], ["Calc!D9", ""]]
        assert spreadsheet_trace(file12, "Calc!B3") == expected

    def test_ex12_3D_reference(self, file12):
        expected = ["Calc!B7", "SUM(Jan:Mar!B2)", ["Jan!B2", 1.0], ["Feb!B2", 2.0], ["Mar!B2", 3.0]]
        assert spreadsheet_trace(file12, "Calc!B7") == expected

    def test_ex12_ranges_inside_array_expression(self, file12):
        expected = ["Calc!B8", "SUMPRODUCT(D1:D3*E1:E3)", ["Calc!D1", 2.0], ["Calc!D2", 3.0],
                    ["Calc!D3", 4.0], ["Calc!E1", 10.0], ["Calc!E2", 20.0], ["Calc!E3", 30.0]]
        assert spreadsheet_trace(file12, "Calc!B8") == expected

    def test_ex12_ranges_with_corners_in_reverse_order(self, file12):
        expected = ["Calc!B4", "SUM(D3:D1)+SUM(E1:D3)", ["Calc!D1", 2.0], ["Calc!D2", 3.0],
                    ["Calc!D3", 4.0], ["Calc!D1", 2.0], ["Calc!E1", 10.0], ["Calc!D2", 3.0],
                    ["Calc!E2", 20.0], ["Calc!D3", 4.0], ["Calc!E3", 30.0]]
        assert spreadsheet_trace(file12, "Calc!B4") == expected



class TestSpecialFormulaContents:
    def test_ex11_text_with_brackets_commas_apostrophe(self, file11):
        expected = ["'6 - Ratios'!B95", "IF(B86>0,\"Total (year, 1st)\",\"year's end\")",
                    ["'6 - Ratios'!B86", 1.2]]
        assert spreadsheet_trace(file11, "6 - Ratios!B95") == expected

    def test_ex11_text_looking_like_cells(self, file11):
        expected = ["'6 - Ratios'!B96", 'IF(B86>0,"Q1","Q2")', ["'6 - Ratios'!B86", 1.2]]
        assert spreadsheet_trace(file11, "6 - Ratios!B96") == expected

    def test_ex11_defined_names(self, file11):
        expected = ["'input Leasing'!B13", "+B12*Rate1",
                    ["'input Leasing'!B12", "end-start+1", ["end", 5.0], ["start", 1.0]],
                    ["Rate1", 0.045]]
        assert spreadsheet_trace(file11, "input Leasing!B13") == expected

    def test_ex11_sheet_names_with_the_same_text_on_two_sheets(self, file11):
        expected = [["'E - Bank Loan Schedule'!Annual_rate",
                     "'E - Bank Loan Schedule'!Payments_per_year", "'E - Bank Loan Schedule'!Years",
                     "'E - Bank Loan Schedule'!Payments_per_year",
                     "'E - Bank Loan Schedule'!Loan_amount"],
                    ["'F - VAT Loan Schedule'!Annual_rate",
                     "'F - VAT Loan Schedule'!Payments_per_year", "'F - VAT Loan Schedule'!Years",
                     "'F - VAT Loan Schedule'!Payments_per_year",
                     "'F - VAT Loan Schedule'!Loan_amount"]]
        cells = ("E - Bank Loan Schedule!C18", "F - VAT Loan Schedule!C18")
        assert [[e[0] for e in spreadsheet_trace(file11, cell)[2:]] for cell in cells] == expected

    def test_ex11_empty_and_out_of_range_cells(self, file11):
        expected = ["'6 - Ratios'!B97", "+B98+Z999", ["'6 - Ratios'!B98", ""],
                    ["'6 - Ratios'!Z999", ""]]
        assert spreadsheet_trace(file11, "6 - Ratios!B97") == expected

    def test_ex12_function_names_with_digits(self, file12):
        expected = ["Calc!B9", "LOG10(D1)+ATAN2(D2,D3)", ["Calc!D1", 2.0], ["Calc!D2", 3.0],
                    ["Calc!D3", 4.0]]
        assert spreadsheet_trace(file12, "Calc!B9") == expected



class TestSpecialRecursions:
    def test_ex11_year_chain_formula_children(self, file11):
        expected = ["'Administrative Data'!D1", "'Administrative Data'!B5",
                    "'Administrative Data'!D14", "'Administrative Data'!C12",
                    "'Administrative Data'!D13", "'Administrative Data'!D14"]
        trace = spreadsheet_trace(file11, "Administrative Data!D12")
        assert [e[0] for e in trace[2:]] == expected

    def test_ex11_single_dependency_chain(self, file11):
        expected = ["'Monthly Costs (1st year,€)'!F6", "+E6",
                    ["'Monthly Costs (1st year,€)'!E6", "+D6",
                     ["'Monthly Costs (1st year,€)'!D6", "+C6",
                      ["'Monthly Costs (1st year,€)'!C6", "+B6",
                       ["'Monthly Costs (1st year,€)'!B6", "3200/12*1.1"]]]]]
        assert spreadsheet_trace(file11, "Monthly Costs (1st year,€)!F6") == expected

    def test_ex11_repeated_references_TraceDuplicates_False(self, file11):
        expected = ["'Administrative Data'!G6", "IF(F6>0,F6-1,0)",
                    ["'Administrative Data'!F6", "IF(E6>0,E6-1,0)",
                     ["'Administrative Data'!E6", "IF(D6>0,D6-1,0)",
                      ["'Administrative Data'!D6", "IF(C6>0,C6-1,0)",
                       ["'Administrative Data'!C6", "B5", ["'Administrative Data'!B5", 30.0]]]]]]
        assert spreadsheet_trace(file11, "Administrative Data!G6", trace_duplicates=False) == expected

    def test_ex11_MaxSteps_traces_at_most_n_cells(self, file11):
        expected = ["'Monthly Costs (1st year,€)'!M6", "+L6",
                    ["'Monthly Costs (1st year,€)'!L6", "+K6",
                     ["'Monthly Costs (1st year,€)'!K6", "+J6",
                      ["'Monthly Costs (1st year,€)'!J6", "+I6",
                       ["'Monthly Costs (1st year,€)'!I6", "+H6",
                        ["'Monthly Costs (1st year,€)'!H6", ABORTED]]]]]]
        assert spreadsheet_trace(file11, "Monthly Costs (1st year,€)!M6", max_steps=5) == expected



class TestSymbolicSubtraces:
    def test_ex11_shared_cell_plain_trace(self, file11):
        trace = spreadsheet_trace(
            file11, " B - Capex and Depreciation!D83", trace_duplicates=False, symbolic_subtraces=False
        )
        assert count_cells(trace) == 11

    def test_ex11_shared_cell_symbolic_subtraces(self, file11):
        expected = ConditionalExpression(
                       ["' B - Capex and Depreciation'!D83",
                        "+C83+D80/MAX(1,'Administrative Data'!D6)",
                        ["' B - Capex and Depreciation'!C83", "+C80/'Administrative Data'!C6",
                         ["' B - Capex and Depreciation'!C80", "+'Technical Data'!C34",
                          ["'Technical Data'!C34", 0.0]],
                         s(1)],
                        ["' B - Capex and Depreciation'!D80", "+'Technical Data'!D34",
                         ["'Technical Data'!D34", 0.0]],
                        ["'Administrative Data'!D6", "IF(C6>0,C6-1,0)", s(1)]],
                       {s(1): ["'Administrative Data'!C6", "B5",
                               ["'Administrative Data'!B5", 30.0]]},
                   )
        assert spreadsheet_trace(file11, " B - Capex and Depreciation!D83", trace_duplicates=False, symbolic_subtraces=True) == expected

    def test_ex11_symbolic_subtraces_expand_to_plain_trace(self, file11):
        ce = spreadsheet_trace(
            file11, " B - Capex and Depreciation!E83", trace_duplicates=False, symbolic_subtraces=True
        )
        assert [len(ce.condition), count_cells(plain(ce))] == [2, 18]

    def test_ex11_SymbolicSubtraces_Automatic_plain_up_to_1000_steps(self, file11):
        t = spreadsheet_trace(file11, "E - Bank Loan Schedule!F29", trace_duplicates=False)
        assert isinstance(t, list)
        assert count_cells(t) == 277

    def test_ex11_SymbolicSubtraces_Automatic_symbolic_over_1000_steps(self, file11):
        ce = spreadsheet_trace(file11, "F - VAT Loan Schedule!F29", trace_duplicates=False)
        assert isinstance(ce, ConditionalExpression)
        assert [definition[0] for definition in ce.condition.values()] == [
            "'F - VAT Loan Schedule'!C29", "'F - VAT Loan Schedule'!C28",
            "'F - VAT Loan Schedule'!Loan_amount", "'F - VAT Loan Schedule'!Payment",
            "'F - VAT Loan Schedule'!Annual_rate",
        ]

    def test_ex11_SymbolicSubtraces_Automatic_expand_to_plain_trace(self, file11):
        ce = spreadsheet_trace(file11, "F - VAT Loan Schedule!F29", trace_duplicates=False)
        assert count_cells(plain(ce)) == 1092

    def test_ex11_SymbolicSubtraces_True_without_repeats_is_plain(self, file11):
        expected = ["'6 - Ratios'!B71", "+' B - Capex and Depreciation'!B5",
                    ["' B - Capex and Depreciation'!B5", "+'Technical Data'!B14",
                     ["'Technical Data'!B14", 320000.0]]]
        assert spreadsheet_trace(file11, "6 - Ratios!B71", trace_duplicates=False, symbolic_subtraces=True) == expected

    def test_ex11_same_cell_with_two_labels_one_symbol(self, file11):
        expected = [["'6 - Ratios'!B99", "+'input Leasing'!B25+'input Leasing'!B26", s(1),
                     ["'input Leasing'!B26", "+B25/term", s(1),
                      ["term", "end-start+1", ["end", 5.0], ["start", 1.0]]]],
                    [(s(1), "'input Leasing'!B25")]]
        ce = spreadsheet_trace(
            file11, "6 - Ratios!B99", trace_duplicates=False, symbolic_subtraces=True
        )
        definitions = [(symbol, definition[0]) for symbol, definition in ce.condition.items()]
        assert [ce.expr, definitions] == expected

    def test_ex11_shared_defined_name_keeps_its_name(self, file11):
        expected = ConditionalExpression(
                       ["'input Leasing'!B16", "+B14+B26",
                        ["'input Leasing'!B14", "term+term*Rate1", s(1), ["Rate1", 0.045]],
                        ["'input Leasing'!B26", "+B25/term",
                         ["'input Leasing'!B25", "SUM(I20:J22)", ["'input Leasing'!I20", 4200.0],
                          ["'input Leasing'!J20", 4600.0], ["'input Leasing'!I21", 4200.0],
                          ["'input Leasing'!J21", 4600.0], ["'input Leasing'!I22", 4200.0],
                          ["'input Leasing'!J22", 4600.0]],
                         s(1)]],
                       {s(1): ["term", "end-start+1", ["end", 5.0], ["start", 1.0]]},
                   )
        assert spreadsheet_trace(file11, "input Leasing!B16", trace_duplicates=False, symbolic_subtraces=True) == expected

    def test_ex11_long_trace_cash_flow_of_the_first_year(self, file11):
        ce = spreadsheet_trace(file11, "6 - Ratios!C73", trace_duplicates=False)
        assert isinstance(ce, ConditionalExpression)
        assert [len(ce.condition), plain_size(ce)] == [335, 20799]

    def test_ex11_long_trace_NPV(self, file11):
        ce = spreadsheet_trace(file11, "6 - Ratios!B83", trace_duplicates=False)
        assert ce.expr[:2] == ["'6 - Ratios'!B83", "IFERROR((C73)+NPV(B85,D73:AF73),)"]
        assert len(ce.condition) == 3718
        labels = [definition[0] for definition in ce.condition.values()]
        assert len(set(labels)) == len(labels)
        assert plain_size(ce) == 23581109619253964631910899355790477266627510704895650

    def test_ex12_circular_reference_recursive_definition(self, file12):
        expected = ConditionalExpression(
                       s(1),
                       {s(1): ["Circ!B2", "+C2+1", ["Circ!C2", "+B2*0.5", s(1)]]},
                   )
        assert spreadsheet_trace(file12, "Circ!B2") == expected

    def test_ex12_circular_reference_plain_trace_keeps_cycle_symbol(self, file12):
        expected = ConditionalExpression(
                       s(1),
                       {s(1): ["Circ!B2", "+C2+1", ["Circ!C2", "+B2*0.5", s(1)]]},
                   )
        assert spreadsheet_trace(file12, "Circ!B2", symbolic_subtraces=False) == expected



class TestExplicitSheets:
    def test_ex1_ExplicitSheets_Automatic_one_sheet_starting_cell_without_sheet(self, file1):
        expected = ["C3", "B3-A3", ["B3", "A3^2", ["A3", 5.0]], ["A3", 5.0]]
        assert spreadsheet_trace(file1, "Sheet1!C3") == expected

    def test_ex11_ExplicitSheets_False_2D_range(self, file11):
        expected = ["B25", "SUM(I20:J22)", ["I20", 4200.0], ["J20", 4600.0], ["I21", 4200.0],
                    ["J21", 4600.0], ["I22", 4200.0], ["J22", 4600.0]]
        assert spreadsheet_trace(file11, "input Leasing!B25", explicit_sheets=False) == expected

    def test_ex11_ExplicitSheets_False_same_sheet_and_other_sheet_references(self, file11):
        expected = [["B8", "+(B6+B7)*10/100", ["B6", "3200/12*1.1"],
                     ["B7", "+B6*15%", ["B6", "3200/12*1.1"]]],
                    ["'Monthly Costs (1st year,€)'!F13",
                     "+'Monthly Revenue (1st year, €)'!F61*38+60",
                     ["'Monthly Revenue (1st year, €)'!F61", 31.0]]]
        cells = ("Monthly Costs (1st year,€)!B8", "Monthly Costs (1st year,€)!F13")
        assert [spreadsheet_trace(file11, cell, explicit_sheets=False) for cell in cells] == expected

    def test_ex11_ExplicitSheets_False_repeated_reference(self, file11):
        expected = ["D1", "B5", "D14", "C12", "D13", "D14"]
        trace = spreadsheet_trace(file11, "Administrative Data!D12", explicit_sheets=False)
        assert [e[0] for e in trace[2:]] == expected

    def test_ex11_ExplicitSheets_False_empty_and_out_of_range_cells(self, file11):
        expected = ["B97", "+B98+Z999", ["B98", ""], ["Z999", ""]]
        assert spreadsheet_trace(file11, "6 - Ratios!B97", explicit_sheets=False) == expected

    def test_ex11_ExplicitSheets_False_defined_names_keep_their_name(self, file11):
        expected = ["B13", "+B12*Rate1", ["B12", "end-start+1", ["end", 5.0], ["start", 1.0]],
                    ["Rate1", 0.045]]
        assert spreadsheet_trace(file11, "input Leasing!B13", explicit_sheets=False) == expected

    def test_ex11_ExplicitSheets_False_symbolic_subtraces(self, file11):
        expected = ConditionalExpression(
                       ["' B - Capex and Depreciation'!D83",
                        "+C83+D80/MAX(1,'Administrative Data'!D6)",
                        ["C83", "+C80/'Administrative Data'!C6",
                         ["C80", "+'Technical Data'!C34", ["'Technical Data'!C34", 0.0]], s(1)],
                        ["D80", "+'Technical Data'!D34", ["'Technical Data'!D34", 0.0]],
                        ["'Administrative Data'!D6", "IF(C6>0,C6-1,0)", s(1)]],
                       {s(1): ["'Administrative Data'!C6", "B5", ["B5", 30.0]]},
                   )
        assert spreadsheet_trace(file11, " B - Capex and Depreciation!D83", trace_duplicates=False, symbolic_subtraces=True, explicit_sheets=False) == expected

    def test_ex12_ExplicitSheets_whole_column_range(self, file12):
        expected = ["Calc!B3", "SUM(D:D)", ["Calc!D1", 2.0], ["Calc!D2", 3.0], ["Calc!D3", 4.0],
                    ["Calc!D4", ""], ["Calc!D5", ""], ["Calc!D6", ""], ["Calc!D7", ""],
                    ["Calc!D8", ""], ["Calc!D9", ""]]
        assert spreadsheet_trace(file12, "Calc!B3") == expected

    def test_ex12_ExplicitSheets_cell_without_sheet_is_on_first_sheet(self, file12):
        expected = ["Calc!B5", "+'2024'!B2+'Q1'!B2", ["'2024'!B2", 100.0], ["'Q1'!B2", 10.0]]
        assert spreadsheet_trace(file12, "B5") == expected

    def test_ex12_ExplicitSheets_circular_reference(self, file12):
        expected = ConditionalExpression(
                       s(1),
                       {s(1): ["Circ!B2", "+C2+1", ["Circ!C2", "+B2*0.5", s(1)]]},
                   )
        assert spreadsheet_trace(file12, "Circ!B2") == expected



class TestDefinedNameScopes:
    def test_ex13_name_of_the_formula_sheet_else_workbook_name(self, file13):
        expected = ["'Riepilogo'!B2", "'Gen 2025'!C5+'Feb 2025'!C5",
                    ["'Gen 2025'!C5", "Totale*Aliquota",
                     ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                      ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]],
                     ["Aliquota", 0.22]],
                    ["'Feb 2025'!C5", "Totale*Aliquota",
                     ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                      ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]],
                     ["'Feb 2025'!Aliquota", 0.1]]]
        assert spreadsheet_trace(file13, "Riepilogo!B2") == expected

    def test_ex13_Sheet_Name_references(self, file13):
        expected = ["'Riepilogo'!B3", "'Gen 2025'!Totale+'Feb 2025'!Totale",
                    ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                     ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]],
                    ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                     ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]]]
        assert spreadsheet_trace(file13, "Riepilogo!B3") == expected

    def test_ex13_workbook_name(self, file13):
        expected = ["'Riepilogo'!B4", "Aliquota", ["Aliquota", 0.22]]
        assert spreadsheet_trace(file13, "Riepilogo!B4") == expected

    def test_ex13_sheet_name_and_workbook_name_on_one_sheet(self, file13):
        expected = ["'Riepilogo'!B5", "'Gen 2025'!C6+'Feb 2025'!C6",
                    ["'Gen 2025'!C6", "Base", ["'Gen 2025'!Base", 1000.0]],
                    ["'Feb 2025'!C6", "Base", ["Base", 2000.0]]]
        assert spreadsheet_trace(file13, "Riepilogo!B5") == expected

    def test_ex13_names_used_twice_plain_trace(self, file13):
        expected = ["'Riepilogo'!B6", "'Gen 2025'!C7+'Feb 2025'!C7",
                    ["'Gen 2025'!C7", "Totale*Sconto+Totale",
                     ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                      ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]],
                     ["Sconto", "B2/2", ["'Parametri'!B2", 0.22]],
                     ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                      ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]]],
                    ["'Feb 2025'!C7", "Totale*Sconto+Totale",
                     ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                      ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]],
                     ["Sconto", "B2/2", ["'Parametri'!B2", 0.22]],
                     ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                      ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]]]]
        assert spreadsheet_trace(file13, "Riepilogo!B6", symbolic_subtraces=False) == expected

    def test_ex13_same_name_on_two_sheets_two_symbols(self, file13):
        expected = ConditionalExpression(
                       ["'Riepilogo'!B6", "'Gen 2025'!C7+'Feb 2025'!C7",
                        ["'Gen 2025'!C7", "Totale*Sconto+Totale", s(1), s(2), s(1)],
                        ["'Feb 2025'!C7", "Totale*Sconto+Totale", s(3), s(2), s(3)]],
                       {s(1): ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                               ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]],
                        s(2): ["Sconto", "B2/2", ["'Parametri'!B2", 0.22]],
                        s(3): ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                               ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]]},
                   )
        assert spreadsheet_trace(file13, "Riepilogo!B6", symbolic_subtraces=True) == expected

    def test_ex13_symbolic_names_expand_to_plain_trace(self, file13):
        ce = spreadsheet_trace(file13, "Riepilogo!B6", symbolic_subtraces=True)
        assert plain(ce) == spreadsheet_trace(file13, "Riepilogo!B6", symbolic_subtraces=False)

    def test_ex13_name_and_address_of_one_cell_one_symbol(self, file13):
        expected = ConditionalExpression(
                       ["'Riepilogo'!B7", "'Gen 2025'!Totale+'Gen 2025'!B5", s(1), s(1)],
                       {s(1): ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                               ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]]},
                   )
        assert spreadsheet_trace(file13, "Riepilogo!B7", symbolic_subtraces=True) == expected

    def test_ex13_names_with_ExplicitSheets(self, file13):
        expected = ConditionalExpression(
                       ["'Riepilogo'!B6", "'Gen 2025'!C7+'Feb 2025'!C7",
                        ["'Gen 2025'!C7", "Totale*Sconto+Totale", s(1), s(2), s(1)],
                        ["'Feb 2025'!C7", "Totale*Sconto+Totale", s(3), s(2), s(3)]],
                       {s(1): ["'Gen 2025'!Totale", "SUM(Vendite)", ["'Gen 2025'!B2", 100.0],
                               ["'Gen 2025'!B3", 200.0], ["'Gen 2025'!B4", 300.0]],
                        s(2): ["Sconto", "B2/2", ["'Parametri'!B2", 0.22]],
                        s(3): ["'Feb 2025'!Totale", "SUM(Vendite)", ["'Feb 2025'!B2", 110.0],
                               ["'Feb 2025'!B3", 210.0], ["'Feb 2025'!B4", 310.0]]},
                   )
        assert spreadsheet_trace(file13, "Riepilogo!B6", symbolic_subtraces=True) == expected

    def test_ex11_list_form_with_NamedRanges(self, file11):
        expected = ["'input Leasing'!B13", "+B12*Rate1",
                    ["'input Leasing'!B12", "end-start+1", ["end", 5.0], ["start", 1.0]],
                    ["Rate1", 0.045]]
        book = (*import_all(file11), NAMED_RANGES_11)
        assert spreadsheet_trace(book, "input Leasing!B13") == expected

    def test_ex13_names_written_with_a_sheet_not_in_the_workbook(self, file13):
        expected = ["'Riepilogo'!B8", "Altro!Totale+Altro!Aliquota",
                    ["Altro!Totale", Missing("UnknownSheet")],
                    ["Altro!Aliquota", Missing("UnknownSheet")]]
        assert spreadsheet_trace(file13, "Riepilogo!B8") == expected

    def test_ex13_names_of_cells_on_a_sheet_not_in_the_workbook(self, file13):
        expected = ["'Riepilogo'!B9", "Esterno*2+SUM(EsternoRange)",
                    ["Esterno", Missing("UnknownSheet")],
                    ["EsternoRange", Missing("UnknownSheet")]]
        assert spreadsheet_trace(file13, "Riepilogo!B9") == expected

    def test_ex13_names_that_do_not_exist(self, file13):
        expected = ["'Riepilogo'!B10", "Parametri!Totale+Totale",
                    ["Parametri!Totale", Missing("UnknownName")],
                    ["Totale", Missing("UnknownName")]]
        assert spreadsheet_trace(file13, "Riepilogo!B10") == expected


class TestInputForms:
    """Not in the Wolfram suite: the forms of the arguments."""

    def test_list_form_without_names(self, file1):
        assert spreadsheet_trace(import_all(file1), "D1") == spreadsheet_trace(file1, "D1")

    def test_list_form_of_spreadsheet_import(self, file13):
        book = spreadsheet_import(file13)
        assert spreadsheet_trace(book, "Riepilogo!B2") == spreadsheet_trace(file13, "Riepilogo!B2")

    def test_string_path(self, file1):
        assert spreadsheet_trace(str(file1), "D1") == spreadsheet_trace(file1, "D1")

    def test_cell_beyond_the_used_range_is_empty(self, file1):
        assert spreadsheet_trace(file1, "ZZ999") == ["ZZ999", ""]

    def test_lower_case_cell_is_traced_in_upper_case(self, file1):
        assert spreadsheet_trace(file1, "c3") == spreadsheet_trace(file1, "C3")

    def test_max_steps_zero(self, file1):
        assert spreadsheet_trace(file1, "D1", max_steps=0) == ["D1", ABORTED]

    def test_max_steps_none_is_no_limit(self, file1):
        assert spreadsheet_trace(file1, "E1", max_steps=None) == spreadsheet_trace(file1, "E1")

    def test_chain_longer_than_the_recursion_limit(self):
        # A1 = 1, An = A(n-1)+1: the trace of A5000 is nested 5000 times
        n = 5000
        book = (["Chain"], [[[1.0]] + [[0.0]] * (n - 1)], [[[""]] + [[f"A{r}+1"] for r in range(1, n)]])
        trace, depth = spreadsheet_trace(book, f"A{n}"), 1
        while len(trace) == 3:
            trace, depth = trace[2], depth + 1
        assert (trace, depth) == (["A1", 1.0], n)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            spreadsheet_trace("no_such_file.xlsx", "A1")

    def test_invalid_source_raises(self):
        with pytest.raises((TypeError, ValueError)):
            spreadsheet_trace(12345, "A1")

    def test_invalid_list_form_raises(self):
        with pytest.raises((TypeError, ValueError)):
            spreadsheet_trace(([1, 2], [], []), "A1")

    @pytest.mark.parametrize("option", ["symbolic_subtraces", "explicit_sheets"])
    def test_invalid_option_raises(self, file1, option):
        with pytest.raises(ValueError):
            spreadsheet_trace(file1, "D1", **{option: "yes"})
