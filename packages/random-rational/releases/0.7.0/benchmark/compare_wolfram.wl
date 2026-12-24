(* ::Package:: *)

(*
Compare the frequencies of the results of the Wolfram Language resource
function RandomRational with those of the Python random_rational.

Run from the package root, after benchmark/compare_python.py:

    wolframscript -file benchmark/compare_wolfram.wl counts.json [definition.wl]

Without the second argument it uses ResourceFunction["RandomRational"];
with it, the file given, which defines RandomRational`RandomRational.

For each case of the Python file it makes the same number of calls. The
values must be the same, and their counts are compared with a two-sample
chi-square: z = (chi2 - df)/Sqrt[2 df] is about a standard normal
variable when the two distributions are the same, so that values within
2 or 3 in absolute value are expected, and among twenty cases one or two
beyond 2.
*)

args = Rest[$ScriptCommandLine];
data = Import[First[args], "RawJSON"];
rr = If[Length[args] < 2,
  ResourceFunction["RandomRational"],
  Get[args[[2]]]; Symbol["RandomRational`RandomRational"]];

print[s__] := WriteString["stdout", s, "\n"];
calls = data["calls"];
print[data["package"], ", Python ", data["python"], "; Wolfram ",
  ToString[$VersionNumber], "; ", ToString[calls], " calls each"];

SeedRandom[41];
zs = Table[
  Module[{wl = ToExpression[case["wl"]], ca, cb, keys, chi, df, z, same},
    ca = Counts[Table[rr @@ wl, calls]];
    cb = Association[(#[[1]]/#[[2]] -> #[[3]]) & /@ case["counts"]];
    keys = Union[Keys[ca], Keys[cb]];
    same = Sort[Keys[ca]] === Sort[Keys[cb]];
    chi = N@Total[(Lookup[ca, keys, 0] - Lookup[cb, keys, 0])^2/
        (Lookup[ca, keys, 0] + Lookup[cb, keys, 0])];
    df = Length[keys] - 1;
    z = If[df > 0, (chi - df)/Sqrt[2. df], 0.];
    print[case["wl"], "   values ", ToString[Length[keys]],
      "   same values ", ToString[same], "   chi2 ", ToString@Round[chi, 0.1],
      "   df ", ToString[df], "   z ", ToString@Round[z, 0.01]];
    {same, z}],
  {case, data["cases"]}];

print["same values in ", ToString@Count[zs, {True, _}], " of ",
  ToString@Length[zs], " cases; z from ", ToString@Round[Min[zs[[All, 2]]], 0.01],
  " to ", ToString@Round[Max[zs[[All, 2]]], 0.01],
  "; beyond 2 in absolute value: ",
  ToString@Count[zs[[All, 2]], z_ /; Abs[z] > 2]];
