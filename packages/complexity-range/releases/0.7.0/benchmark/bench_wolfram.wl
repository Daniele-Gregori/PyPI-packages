(* ::Package:: *)

(*
Benchmark the Wolfram Language resource function ComplexityRange on the
cases of BENCHMARK.md.

Run from the package root:

    wolframscript -file benchmark/bench_wolfram.wl [definition.wl]

Without an argument it uses ResourceFunction["ComplexityRange"]; with one,
the file given, which defines ComplexityRange`ComplexityRange.
Prints the results as JSON, with the kernel version.
*)

args = Rest[$ScriptCommandLine];
cr = If[args === {},
  ResourceFunction["ComplexityRange"],
  Get[First[args]]; Symbol["ComplexityRange`ComplexityRange"]];

cbrt = {Minus, Sqrt, CubeRoot, Plus, Times, Divide};

cases = {
  {"x=1000", Hold[cr[1000]]},
  {"x=10000", Hold[cr[10000]]},
  {"x=1000, all", Hold[cr[1000, "CombiningFunctions" -> All]]},
  {"x=1000, level 2", Hold[cr[1000, "NestingLevel" -> 2]]},
  {"x=900..1000, level 2", Hold[cr[900, 1000, "NestingLevel" -> 2]]},
  {"x=1000, level 3", Hold[cr[1000, "NestingLevel" -> 3]]},
  {"x=1000, level 4", Hold[cr[1000, "NestingLevel" -> 4]]},
  {"x=400, level inf", Hold[cr[400, "NestingLevel" -> Infinity]]},
  {"x=100, weight 1, level 2",
    Hold[cr[100, "NestingLevel" -> 2, "SymbolWeight" -> 1]]},
  {"x=24, leaf sum, level 3",
    Hold[cr[24, "NestingLevel" -> 3, ComplexityFunction -> "LeafSum"]]},
  {"x=400, cube root, level 3",
    Hold[cr[400, "NestingLevel" -> 3, "CombiningFunctions" -> cbrt]]},
  {"x=200, all, level 2",
    Hold[cr[200, "NestingLevel" -> 2, "CombiningFunctions" -> All]]}
};

results = Table[
  Module[{name, held, len, t},
    {name, held} = c;
    len = Length[ReleaseHold[held]];  (* warm-up *)
    t = First[RepeatedTiming[ReleaseHold[held];, 10]];
    <|"case" -> name, "mean_s" -> Round[t, 0.0001], "length" -> len|>
  ], {c, cases}];

Print[ExportString[<|
  "package" -> "ComplexityRange",
  "wolfram" -> ToString[$VersionNumber],
  "results" -> results
|>, "JSON", "Compact" -> False]];
