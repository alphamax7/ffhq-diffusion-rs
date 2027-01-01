# R2-01C — Design: state-dependent constrained expression reduction

**Task:** `reasoning/R2_01C_TASK.md` (ai_research) · **Branch:** `r2-01c` · **Date:** 2027-01-01

## Why R2-01B was not enough

R2-01B made every legal reduction a valid target, so the optimal decision was a constant
action-kind preference (reduce over swap): two learned biases, or a three-line hand rule,
solved 100 % of every split. R2-01C keeps the same tree and evaluator and changes the
*objective* so that the useful action depends on the tree and on the budget.

## The environment (schema version 3)

* **State**: the R2-01B expression tree (opaque node ids, exact rationals) plus a budget
  `left` (an integer resource).
* **Actions** (the R2-01B set): `ReduceNode(id)`, `SwapCommutativeChildren(id)`, `Stop`.
* **Prices** (public, state-dependent):

  | action | price |
  | --- | --- |
  | `ReduceNode(id)` | `op_cost(kind) · (1 + operators in the whole tree)`, with `op_cost`: Neg 1, Add 2, Sub 3, Mul 5, Div 7 |
  | `SwapCommutativeChildren(id)` | 1 |
  | `Stop` | 0 |

* **Legality**: structurally legal (as in R2-01B) **and** affordable (`price ≤ left`).
* **Transition**: the R2-01B transition; the price is subtracted from `left`.
* **Goal**: a constant root followed by `Stop` with `left ≥ 0`.

The price grows with the number of unreduced operators, so a reduction made early (while
much of the tree is still unreduced) costs more than the same reduction made late. The
total price of a complete reduction therefore depends on the **order**, and the order that
minimises it is: reduce the cheapest operator kind first, leaving the expensive kinds
(Div 7, Mul 5) for when few operators remain. `optimal_cost` is the exact minimum over all
orders (memoised search over the reduction states); a task's budget is
`optimal_cost + slack` with `slack = 2` (and `slack = 0` in the budget-holdout split).

## Why constant-action and bias-only shortcuts should fail

1. **Kind alone is not enough.** Every reduction has the same action type but a different
   price: a state with a reducible `Add` (2) and a reducible `Div` (7) has one good and one
   bad reduction. A constant "prefer reduce" or a learned kind bias cannot tell them apart.
2. **The first legal action is arbitrary.** The candidate order is a hash of the opaque
   node id and the action kind, so the first candidate is a random reduction or swap.
3. **Swaps are cheap and useless.** A swap costs 1 and changes nothing, so a greedy rule
   that ignores the goal wastes the budget.
4. **A reduction order that ignores the prices overspends.** Reducing an expensive
   operator while the tree is still large costs up to 7·9 = 63 against 7·2 = 14 at the end.
5. **The bias-only model sees no node.** Its score depends only on the action kind, so it
   reduces in candidate order — the same behaviour as the constant-preference baseline.
6. **The encoder sees the node.** Its bottom-up embedding carries the operator kind of the
   candidate node and its top-down context carries the rest of the tree; the price is *not*
   a model input, so the ranking of operator kinds has to be learned from the tree.

## Set-valued target

At a state `s`, `T(s)` is every legal action whose price plus the optimal cost of its
successor fits in the budget left:

`T(s) = { a legal : price(a) + optimal_cost(next(s, a)) ≤ left(s) }`

(only reductions can be in `T(s)`; `{Stop}` at a constant root). The training loss is
`L(s) = −log Σ_{a∈T(s)} p(a | s)`. No single reduction order is imposed: with slack 2
several orders usually remain valid.

## Independent checker

`check_c` has its own `i128` fraction type, its own tree traversal, its own price table,
its own budget accounting and its own goal test. It verifies: structure, legality and
affordability of each action, the successor (only the selected subtree changes), the
value, the budget debit (the claimed `left_after` must equal the checker's own
subtraction), no action after `Stop`, `Stop` only at a constant root, the terminal value,
and — for a trace that ends without `Stop` — that the budget-exhaustion claim is true (no
reduction is affordable any more).

## Anti-shortcut gate (run before training)

| # | check | evidence |
| --- | --- | --- |
| 1 | first legal action does not solve | `first_legal` 11–44 % on the splits |
| 2 | a constant action-type preference does not solve | `prefer_reduce` 32–79 % |
| 3 | random legal ≪ reference | random 14–60 % vs reference 100 % |
| 4 | ids and candidate order carry no target information | candidate order is a hash of (opaque id, kind); re-randomised ids and shuffled order give the same outcome (test) |
| 5 | constant-bias / bias-only learned policy not perfect | bias-only 32–79 % on the splits |
| 6 | correct decisions vary across states | the target set depends on the operator kinds of the reducible nodes and on the budget left; measured: the first candidate is a target at the same rate as the overall target rate |
| 7 | a locally attractive action is inferior | swaps cost 1 and never help; the greedy min-price heuristic is still not exact (92–99 %) |
| 8 | tree/state information is necessary | the price is not a model input; only the tree embedding can rank operator kinds |

The gate was measured on the frozen manifest before any model was trained (the probe run
that produced the numbers above), and it is re-checked as a test
(`anti_shortcut_gate_and_encoder_vs_bias_only`).
