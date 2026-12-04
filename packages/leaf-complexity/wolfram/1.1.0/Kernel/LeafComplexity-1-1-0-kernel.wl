(* ::Package:: *)

(* ::Title:: *)
(*LeafComplexity (1.1.0)*)


(* ::Subtitle:: *)
(*Wolfram Resource Function contributed by Daniele Gregori*)


(* ::Section:: *)
(*Package Header*)


BeginPackage["LeafComplexity`"];


LeafComplexity::usage=
"LeafComplexity[expr] gives the sum of all the numeric indivisible subexpressions in expr;
LeafComplexity[expr, f] apply a function f to each indivisible subexpression in expr and take the total;
LeafComplexity[expr, f, g] apply a function f to each indivisible subexpression in expr and apply to it recursively another unary or binary function g.";


Begin["`Private`"];


(* ::Section:: *)
(*Definition*)


(* ::Subsection::Closed:: *)
(*Identity scaling*)


(* ::Subsubsection:: *)
(*All nodes*)


(* ::Input:: *)
(*(*use of global symbols and redundant function definitions aims at improving efficiency of interpreted code*)*)


(* ::Input::Initialization:: *)
ClearAll[lc]

lc[e:_Integer|_Real]:=AddTo[s,Abs@e]
lc[e_Symbol]:=If[symrls===defsymrls,
					If[NumericQ[e],AddTo[s,Abs@e],Increment[s]],
					AddTo[s,Abs[e/.symrls]]]
lc[e_DirectedInfinity]:=AddTo[s,Infinity]
lc[e_]:=Increment[s]

lc[e_Complex]:=If[MemberQ[dec,Complex],
					Scan[lc[#]&,ReIm[e],Heads->True],
					AddTo[s,Abs@e]]
lc[e_Rational]:=If[MemberQ[dec,Rational],
					Scan[lc[#]&,NumeratorDenominator[e],Heads->True],
					AddTo[s,Abs@e]]			
lc[e_Association]:=If[MemberQ[dec,Association],
					Scan[lc[#]&,Normal[e],Heads->True],
					Scan[lc[#]&,e,Heads->True]]		
	
lc[e_]/;!AtomQ[e]:=Scan[lc,e,Heads->True]

leafComplexity[expr_]:=Block[{s=1(*see important definition detail*)},lc[expr];s]



(* ::Subsubsection:: *)
(*Proper leaf nodes*)


(* ::Input::Initialization:: *)
ClearAll[plc]

plc[e:_Integer|_Real]:=AddTo[s,Abs@e]
plc[e_Symbol]:=If[symrls===defsymrls,
					If[NumericQ[e],AddTo[s,Abs@e],Increment[s]],
					AddTo[s,Abs[e/.symrls]]]
plc[e_DirectedInfinity]:=AddTo[s,Infinity]
plc[e_]:=Increment[s]

plc[e_Complex]:=If[MemberQ[dec,Complex],
					Scan[plc[#]&,ReIm[e],Heads->False],
					AddTo[s,Abs@e]]
plc[e_Rational]:=If[MemberQ[dec,Rational],
					Scan[plc[#]&,NumeratorDenominator[e],Heads->False],
					AddTo[s,Abs@e]]			
plc[e_Association]:=If[MemberQ[dec,Association],
					Scan[plc[#]&,Normal[e],Heads->False],
					Scan[plc[#]&,e,Heads->False]]		
	
plc[e_]/;!AtomQ[e]:=Scan[plc,e,Heads->False]

properLeafComplexity[expr_]:=Block[{s=1},plc[expr];s]



(* ::Subsection::Closed:: *)
(*Custom scaling*)


(* ::Subsubsection:: *)
(*All nodes*)


(* ::Input::Initialization:: *)
ClearAll[slc]

slc[e:_Integer|_Real,f_]:=AddTo[s,f[e]]
slc[e_Symbol,f_]:=If[symrls===defsymrls,
						If[NumericQ[e],AddTo[s,f[e]],AddTo[s,f[1]]],
						AddTo[s,f[e/.symrls]]]
slc[e_DirectedInfinity,f_]:=AddTo[s,f[e]]
slc[e_,f_]:=AddTo[s,f[1]]

slc[e_Complex,f_]:=If[MemberQ[dec,Complex],
						Scan[slc[#,f]&,ReIm[e],Heads->True],
						AddTo[s,f[e]]]
slc[e_Rational,f_]:=If[MemberQ[dec,Rational],
						Scan[slc[#,f]&,NumeratorDenominator[e],Heads->True],
						AddTo[s,f[e]]]			
slc[e_Association,f_]:=If[MemberQ[dec,Association],
						Scan[slc[#,f]&,Normal[e],Heads->True],
						Scan[slc[#,f]&,e,Heads->True]]		
	
slc[e_,f_]/;!AtomQ[e]:=Scan[slc[#,f]&,e,Heads->True]

scalingLeafComplexity[expr_,f_]:=Block[{s=1},slc[expr,f];s]



(* ::Subsubsection:: *)
(*Proper leaf nodes*)


(* ::Input::Initialization:: *)
ClearAll[splc]

splc[e:_Integer|_Real,f_]:=AddTo[s,f[e]]
splc[e_Symbol,f_]:=If[symrls===defsymrls,
						If[NumericQ[e],AddTo[s,f[e]],AddTo[s,f[1]]],
						AddTo[s,f[e/.symrls]]]
splc[e_DirectedInfinity,f_]:=AddTo[s,f[e]]
splc[e_,f_]:=AddTo[s,f[1]]

splc[e_Complex,f_]:=If[MemberQ[dec,Complex],
						Scan[splc[#,f]&,ReIm[e],Heads->False],
						AddTo[s,f[e]]]
splc[e_Rational,f_]:=If[MemberQ[dec,Rational],
						Scan[splc[#,f]&,NumeratorDenominator[e],Heads->False],
						AddTo[s,f[e]]]			
splc[e_Association,f_]:=If[MemberQ[dec,Association],
						Scan[splc[#,f]&,Normal[e],Heads->False],
						Scan[splc[#,f]&,e,Heads->False]]		
	
splc[e_,f_]/;!AtomQ[e]:=Scan[splc[#,f]&,e,Heads->False]

scalingProperLeafComplexity[expr_,f_]:=Block[{s=1},splc[expr,f];s]



(* ::Subsection::Closed:: *)
(*Custom wrapping*)


(* ::Subsubsection:: *)
(*All nodes*)


(* ::Input::Initialization:: *)
ClearAll[wlc]

wlc[e:_Integer|_Real,f_,g_]:=s=g[s,f[e]]
wlc[e_Symbol,f_,g_]:=If[symrls===defsymrls,
							If[NumericQ[e],s=g[s,f[e]],s=g[s,f[1]]],
							s=g[s,f[e/.symrls]]]
wlc[e_DirectedInfinity,f_,g_]:=s=g[s,f[e]]
wlc[e_,f_,g_]:=s=g[s,f[1]]

wlc[e_Complex,f_,g_]:=If[MemberQ[dec,Complex],
							Scan[wlc[#,f,g]&,ReIm[e],Heads->True],
							g[s,f[e]]]
wlc[e_Rational,f_,g_]:=If[MemberQ[dec,Rational],
							Scan[wlc[#,f,g]&,NumeratorDenominator[e],Heads->True],
							g[s,f[e]]]			
wlc[e_Association,f_,g_]:=If[MemberQ[dec,Association],
							Scan[wlc[#,f,g]&,Normal[e],Heads->True],
							Scan[wlc[#,f,g]&,e,Heads->True]]		
	
wlc[e_,f_,g_]/;!AtomQ[e]:=Scan[wlc[#,f,g]&,e,Heads->True]

wrappingLeafComplexity[expr_,f_,g_]:=Block[{s=1},wlc[expr,f,g];s]



(* ::Subsubsection:: *)
(*Proper leaf nodes*)


(* ::Input::Initialization:: *)
ClearAll[pwlc]

pwlc[e:_Integer|_Real,f_,g_]:=s=g[s,f[e]]
pwlc[e_Symbol,f_,g_]:=If[symrls===defsymrls,
							If[NumericQ[e],s=g[s,f[e]],s=g[s,f[1]]],
							s=g[s,f[e/.symrls]]]
pwlc[e_DirectedInfinity,f_,g_]:=s=g[s,f[e]]
pwlc[e_,f_,g_]:=s=g[s,f[1]]

pwlc[e_Complex,f_,g_]:=If[MemberQ[dec,Complex],
							Scan[pwlc[#,f,g]&,ReIm[e],Heads->False],
							g[s,f[e]]]
pwlc[e_Rational,f_,g_]:=If[MemberQ[dec,Rational],
							Scan[pwlc[#,f,g]&,NumeratorDenominator[e],Heads->False],
							g[s,f[e]]]			
pwlc[e_Association,f_,g_]:=If[MemberQ[dec,Association],
							Scan[pwlc[#,f,g]&,Normal[e],Heads->False],
							Scan[pwlc[#,f,g]&,e,Heads->False]]		
	
pwlc[e_,f_,g_]/;!AtomQ[e]:=Scan[pwlc[#,f,g]&,e,Heads->False]

wrappingProperLeafComplexity[expr_,f_,g_]:=Block[{s=1},pwlc[expr,f,g];s]



(* ::Subsection::Closed:: *)
(*Main*)


(* ::Input::Initialization:: *)
ClearAll[LeafComplexity]

defsymrls={e_?NumericQ:>e,_Symbol->1};

Options[LeafComplexity]={Heads->True,"SymbolWeights"->defsymrls,"DecomposedHeads"->{Rational,Complex}};

LeafComplexity[expr_,opt:OptionsPattern[LeafComplexity]]:=
	Block[{symrls=OptionValue["SymbolWeights"],dec=Flatten@List@OptionValue["DecomposedHeads"]},
	If[OptionValue[Heads],
				leafComplexity[expr],
				properLeafComplexity[expr]]]

LeafComplexity[expr_,f:_Function|_Symbol,opt:OptionsPattern[LeafComplexity]]:=
	Block[{symrls=OptionValue["SymbolWeights"],dec=Flatten@List@OptionValue["DecomposedHeads"]},
	If[OptionValue[Heads],
				scalingLeafComplexity[expr,f],
				scalingProperLeafComplexity[expr,f]]]

LeafComplexity[expr_,f:_Function|_Symbol,g:_Function|_Symbol,opt:OptionsPattern[LeafComplexity]]:=
	Block[{symrls=OptionValue["SymbolWeights"],dec=Flatten@List@OptionValue["DecomposedHeads"]},
	If[OptionValue[Heads],
				wrappingLeafComplexity[expr,f,g],
				wrappingProperLeafComplexity[expr,f,g]]]


(* ::Section:: *)
(*Package Footer*)


End[];
EndPackage[];
