(* ::Package:: *)

(*
Benchmark the Wolfram Language resource function RandomRational on the
cases of BENCHMARK.md.

Run from the package root:

    wolframscript -file benchmark/bench_wolfram.wl [definition.wl]

Without an argument it uses ResourceFunction["RandomRational"]; with one,
the file given, which defines RandomRational`RandomRational.

Each case is a loop of calls, run once to warm up and then timed with
RepeatedTiming for 3 seconds, in microseconds per call. Prints the
results as JSON, with the kernel version.
*)

args = Rest[$ScriptCommandLine];
rr = If[args === {},
  ResourceFunction["RandomRational"],
  Get[First[args]]; Symbol["RandomRational`RandomRational"]];

(* name, call, calls per loop; the function and the options are put
   into the held calls, so that only the call itself is timed *)
cases = With[{rr = rr,
    sum = ComplexityFunction -> "LeafSum",
    int = "IncludeIntegers" -> True,
    speed = PerformanceGoal -> "Speed"},
  {
    {"c=100", Hold[rr[100]], 20000},
    {"c=100, leaf sum", Hold[rr[100, sum]], 20000},
    {"c=100, integers", Hold[rr[100, int]], 20000},
    {"c=10000", Hold[rr[10000]], 20000},
    {"c=100, x=2", Hold[rr[100, 2]], 5000},
    {"c=100, x=10", Hold[rr[100, 10]], 5000},
    {"c=100, x=100", Hold[rr[100, 100]], 1000},
    {"c=100, x=100, speed", Hold[rr[100, 100, speed]], 5000},
    {"c=100, x=10, leaf sum", Hold[rr[100, 10, sum]], 5000},
    {"c=100, x=10, integers", Hold[rr[100, 10, int]], 5000},
    {"c=100, x=-5, y=5", Hold[rr[100, {-5, 5}]], 5000},
    {"c=10000, x=10000", Hold[rr[10000, 10000]], 1000},
    {"c=10000, x=10000, speed", Hold[rr[10000, 10000, speed]], 5000}
  }];

results = Table[
  Module[{name, held, calls, t},
    {name, held, calls} = c;
    SeedRandom[1];
    Replace[held, Hold[e_] :> Do[e, calls]];  (* warm-up *)
    t = Replace[held, Hold[e_] :> First[RepeatedTiming[Do[e, calls], 3]]];
    <|"case" -> name, "mean_us" -> Round[10.^6 t/calls, 0.01],
      "calls" -> calls|>
  ], {c, cases}];

Print[ExportString[<|
  "package" -> "RandomRational",
  "wolfram" -> ToString[$VersionNumber],
  "machine" -> $SystemID,
  "results" -> results
|>, "JSON", "Compact" -> False]];
