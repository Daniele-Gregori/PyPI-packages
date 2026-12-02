(* ::Package:: *)

(* Benchmark the Wolfram Language functions on the example workbooks.

   Run from anywhere:

       wolframscript -file benchmark/bench_wolfram.wl

   The functions are those of wolfram/SpreadsheetToolkit.wl (SpreadsheetTrace 2.0.0).
   Methodology: each case runs once as a warm-up (which also fills the ImportOnce
   cache), then repeatedly for ~5 seconds via RepeatedTiming; the trimmed-mean
   wall-clock time of one call is reported. *)

root = FileNameJoin[{DirectoryName[$InputFileName], ".."}];
Get[FileNameJoin[{root, "wolfram", "SpreadsheetToolkit.wl"}]];
Needs["DanieleGregori`SpreadsheetToolkit`"];

dataDir = FileNameJoin[{root, "tests", "data"}];

(* {workbook, cell, options}: the same cases as in bench_python.py *)
traces = {
    {"example_01.xlsx", "D1", {}},
    {"example_01.xlsx", "E1", {}},
    {"example_02.xlsx", "C5", {}},
    {"example_02.xlsx", "D1", {}},
    {"example_03.xlsx", "B18", {}},
    {"example_03.xlsx", "F9", {}},
    {"example_04.xlsx", "Summary!B3", {}},
    {"example_05.xlsx", "Orders!D2", {}},
    {"example_05.xlsx", "Dashboard!B3", {}},
    {"example_07.xlsx", "Budget!B4", {}},
    {"example_08.xlsx", "Catalog!I2", {}},
    {"example_11.xlsx", "input Leasing!B13", {}},
    {"example_11.xlsx", "6 - Ratios!C73", {"TraceDuplicates" -> False}},
    {"example_11.xlsx", "6 - Ratios!B83", {"TraceDuplicates" -> False}},
    {"example_12.xlsx", "Circ!B2", {}},
    {"example_13.xlsx", "Riepilogo!B6", {}}
};

formula = "+((SUM('Monthly Revenue (1st year, \[Euro])'!F$43:F$46))*36%)+SUM('Monthly Revenue (1st year, \[Euro])'!F$48:F$55)*38%";

SetAttributes[timing, HoldFirst];
timing[expr_, seconds_ : 5] := (expr; Round[1000*First@RepeatedTiming[expr, seconds], 0.00001]);

results = Table[
    With[{file = FileNameJoin[{dataDir, case[[1]]}], cell = case[[2]], opts = case[[3]]},
        <|"case" -> "trace " <> case[[1]] <> " " <> cell,
          "mean_ms" -> timing[SpreadsheetTrace[file, cell, Sequence @@ opts]]|>],
    {case, traces}];

file11 = FileNameJoin[{dataDir, "example_11.xlsx"}];
cells = DeleteDuplicates@Cases[SpreadsheetTrace[file11, "6 - Ratios!C73", "TraceDuplicates" -> False],
    {s_String, _?NumericQ} :> s, Infinity];
ranges = SpreadsheetContract[cells];

results = Join[results, {
    <|"case" -> "contract " <> ToString[Length[cells]] <> " cells", "mean_ms" -> timing[SpreadsheetContract[cells], 2]|>,
    <|"case" -> "expand " <> ToString[Length[ranges]] <> " ranges", "mean_ms" -> timing[SpreadsheetExpand /@ ranges, 2]|>,
    <|"case" -> "parse formula", "mean_ms" -> timing[SpreadsheetParse[formula], 2]|>,
    <|"case" -> "convert cell", "mean_ms" -> timing[SpreadsheetConvert["AF73"], 2]|>,
    <|"case" -> "convert position", "mean_ms" -> timing[SpreadsheetConvert[{73, 32}], 2]|>,
    <|"case" -> "import example_11.xlsx (cached)", "mean_ms" -> timing[SpreadsheetImport[file11], 2]|>}];

Print@ExportString[
    <|"wolfram" -> $Version, "results" -> results|>,
    "JSON", "Compact" -> False];
