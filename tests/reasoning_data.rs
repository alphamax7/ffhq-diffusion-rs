//! F13 — tests for the verified mathematics/reasoning data layer.
//!
//! CPU only. No GPU, no driver, no clock, no network.
//!
//! The tests cover four things the task asks for:
//!
//! 1. the typed schema (difficulty range, canonical forms, target fields, the private
//!    verification status);
//! 2. the exact oracles (integer arithmetic, rational linear equations) including the
//!    cases they must reject;
//! 3. two independently verified generators — determinism, oracle agreement, dedup, and
//!    the hand-computed values;
//! 4. evaluation isolation, leakage checks, curriculum balance and the `Dataset` view.

use std::fs;
use std::path::PathBuf;

use ffhq_diffusion_rs::data::dataloader::{DataLoader, LoaderConfig};
use ffhq_diffusion_rs::data::dataset::{Dataset, Input, Split, Target, TargetValue};
use ffhq_diffusion_rs::data::sampler::Shuffled;
use ffhq_diffusion_rs::reasoning::corpus;
use ffhq_diffusion_rs::reasoning::curriculum::{
    balanced_schedule, check_difficulty_balance, difficulty_share_percent, largest_remainder,
    quota_total, stage_of_level, stages, Quota,
};
use ffhq_diffusion_rs::reasoning::generators::arithmetic::ArithmeticGenerator;
use ffhq_diffusion_rs::reasoning::generators::linear_eq::LinearEquationGenerator;
use ffhq_diffusion_rs::reasoning::generators::Generator;
use ffhq_diffusion_rs::reasoning::leakage::{check_isolation, deduplicate};
use ffhq_diffusion_rs::reasoning::oracle::{
    answer_of, check_linear_solution, eval_arith_str, eval_tree, solve_linear,
    verify_record_parts, verify_trace_parts, OracleAnswer, ARITH_ANSWER_FIELD, X_DEN_FIELD,
    X_NUM_FIELD,
};
use ffhq_diffusion_rs::reasoning::rational::Rational;
use ffhq_diffusion_rs::reasoning::schema::{
    int_target, rational_target, target_int, ArithExpr, DerivationTrace, Difficulty, Domain,
    GeneratorId, Op, Problem, ReasoningDraft, ReasoningRecord, Skill, Template, TraceStep,
    VerificationStatus, MAX_DIFFICULTY, MIN_DIFFICULTY,
};
use ffhq_diffusion_rs::reasoning::split::{
    SplitProfile, ValueRange, TEST_SEED, TRAIN_SEED, VALIDATION_SEED,
};

// ---------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------

fn lit(v: i64) -> ArithExpr {
    ArithExpr::lit(v).expect("non-negative literal")
}

fn add(l: ArithExpr, r: ArithExpr) -> ArithExpr {
    ArithExpr::Add(Box::new(l), Box::new(r))
}

fn sub(l: ArithExpr, r: ArithExpr) -> ArithExpr {
    ArithExpr::Sub(Box::new(l), Box::new(r))
}

fn mul(l: ArithExpr, r: ArithExpr) -> ArithExpr {
    ArithExpr::Mul(Box::new(l), Box::new(r))
}

fn div(l: ArithExpr, r: ArithExpr) -> ArithExpr {
    ArithExpr::ExactDiv(Box::new(l), Box::new(r))
}

fn draft(problem: Problem, target: Target, trace: Option<DerivationTrace>) -> ReasoningDraft {
    let template = match problem {
        Problem::Arithmetic { .. } => Template::ArithSum,
        Problem::LinearEquation { .. } => Template::LinEqIntegerRoot,
    };
    let domain = problem.domain();
    ReasoningDraft {
        id: "test-record".to_string(),
        domain,
        skills: vec![Skill::Addition],
        difficulty: Difficulty::new(2).expect("difficulty 2 is valid"),
        template,
        split: Split::Train,
        surface: format!("Compute {}.", problem.canonical()),
        target,
        trace,
        problem,
        generator: GeneratorId::new("test-generator", 1).expect("valid generator id"),
        seed: 12345,
    }
}

// ---------------------------------------------------------------------------------------
// 1. the typed schema
// ---------------------------------------------------------------------------------------

#[test]
fn difficulty_is_range_checked() {
    for level in MIN_DIFFICULTY..=MAX_DIFFICULTY {
        assert_eq!(
            Difficulty::new(level).expect("in range").level(),
            level
        );
    }
    assert!(Difficulty::new(0).is_err());
    assert!(Difficulty::new(6).is_err());
    assert!(Difficulty::new(u8::MAX).is_err());
}

#[test]
fn the_nine_domains_are_named_and_parse_back() {
    assert_eq!(Domain::all().len(), 9);
    for d in Domain::all() {
        assert_eq!(Domain::parse(d.name()).expect("parses"), d);
    }
    assert!(Domain::parse("nope").is_err());
    assert_eq!(Domain::parse("arithmetic").expect("parses"), Domain::Arithmetic);
}

#[test]
fn template_names_round_trip() {
    for t in Template::all() {
        assert_eq!(Template::parse(t.name()).expect("parses"), t);
    }
    assert!(Template::parse("arith.nope").is_err());
}

#[test]
fn canonical_arithmetic_form_is_fully_parenthesised() {
    let e = mul(add(lit(3), lit(4)), lit(5));
    assert_eq!(e.canonical(), "((3+4)*5)");
    assert_eq!(e.depth(), 2);
    assert_eq!(e.literals(), vec![3, 4, 5]);
    assert_eq!(e.ops(), vec![Op::Add, Op::Mul]);
    assert_eq!(sub(lit(7), lit(2)).canonical(), "(7-2)");
    assert_eq!(div(mul(lit(6), lit(4)), lit(3)).canonical(), "((6*4)/3)");
}

#[test]
fn a_negative_literal_is_rejected() {
    assert!(ArithExpr::lit(-1).is_err());
    assert_eq!(lit(0).canonical(), "0");
}

#[test]
fn canonical_problem_forms_are_distinct_per_problem() {
    let a = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let b = Problem::Arithmetic { expr: add(lit(3), lit(2)) };
    assert_eq!(a.canonical(), "arith:(2+3)");
    assert_eq!(b.canonical(), "arith:(3+2)");
    assert_ne!(a.canonical(), b.canonical());
    let lin = Problem::LinearEquation { a: 3, b: 7, c: 22 };
    assert_eq!(lin.canonical(), "lin:3*x+7=22");
    let neg = Problem::LinearEquation { a: -2, b: -4, c: 10 };
    assert_eq!(neg.canonical(), "lin:-2*x-4=10");
    assert_eq!(a.domain(), Domain::Arithmetic);
    assert_eq!(lin.domain(), Domain::Algebra);
}

#[test]
fn a_linear_equation_with_a_zero_coefficient_is_not_a_problem() {
    let p = Problem::LinearEquation { a: 0, b: 1, c: 2 };
    assert!(p.validate().is_err());
    assert!(Problem::LinearEquation { a: 1, b: 0, c: 0 }.validate().is_ok());
}

#[test]
fn difficulty_of_a_problem_is_a_deterministic_function_of_its_form() {
    let easy = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let deeper = Problem::Arithmetic { expr: mul(add(lit(2), lit(3)), lit(4)) };
    let deep_big = Problem::Arithmetic { expr: mul(add(lit(12), lit(3)), lit(14)) };
    assert_eq!(easy.difficulty().level(), 2);
    assert_eq!(deeper.difficulty().level(), 3);
    assert_eq!(deep_big.difficulty().level(), 4);
    let lin = Problem::LinearEquation { a: 3, b: 1, c: 7 };
    assert_eq!(lin.difficulty().level(), 2);
    let lin_big = Problem::LinearEquation { a: 12, b: 70, c: 220 };
    assert_eq!(lin_big.difficulty().level(), 4);
    for p in [&easy, &deeper, &deep_big, &lin, &lin_big] {
        let d = p.difficulty().level();
        assert!((MIN_DIFFICULTY..=MAX_DIFFICULTY).contains(&d));
    }
}

#[test]
fn the_skill_tags_of_an_expression_follow_its_operators() {
    let e = mul(add(lit(3), lit(4)), lit(5));
    let skills = e.skills();
    assert!(skills.contains(&Skill::Addition));
    assert!(skills.contains(&Skill::Multiplication));
    assert!(skills.contains(&Skill::Nesting));
    assert!(!skills.contains(&Skill::ExactDivision));
    assert_eq!(add(lit(1), lit(2)).skills(), vec![Skill::Addition]);
}

#[test]
fn a_verified_record_is_accepted_and_a_wrong_answer_is_rejected() {
    let problem = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let ok = ReasoningRecord::verified(draft(
        problem.clone(),
        int_target(ARITH_ANSWER_FIELD, 5).expect("target"),
        None,
    ))
    .expect("2+3=5 must verify");
    assert_eq!(ok.verification(), VerificationStatus::VerifiedByOracle);
    assert_eq!(ok.target_int(ARITH_ANSWER_FIELD).expect("int"), 5);
    assert_eq!(ok.canonical(), "arith:(2+3)");

    let bad = ReasoningRecord::verified(draft(
        problem,
        int_target(ARITH_ANSWER_FIELD, 6).expect("target"),
        None,
    ));
    assert!(bad.is_err(), "a wrong answer must not produce a record");
}

#[test]
fn a_wrong_linear_answer_is_rejected() {
    let problem = Problem::LinearEquation { a: 2, b: 1, c: 7 }; // x = 3
    let good = ReasoningRecord::verified(draft(
        problem.clone(),
        rational_target(X_NUM_FIELD, X_DEN_FIELD, Rational::from_int(3)).expect("target"),
        None,
    ));
    assert!(good.is_ok());
    let bad = ReasoningRecord::verified(draft(
        problem,
        rational_target(X_NUM_FIELD, X_DEN_FIELD, Rational::from_int(4)).expect("target"),
        None,
    ));
    assert!(bad.is_err());
}

#[test]
fn a_record_whose_domain_disagrees_with_its_problem_is_rejected() {
    let problem = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let mut d = draft(
        problem,
        int_target(ARITH_ANSWER_FIELD, 5).expect("target"),
        None,
    );
    d.domain = Domain::Algebra;
    assert!(ReasoningRecord::verified(d).is_err());

    let problem = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let mut d = draft(
        problem,
        int_target(ARITH_ANSWER_FIELD, 5).expect("target"),
        None,
    );
    d.skills.clear();
    assert!(ReasoningRecord::verified(d).is_err());
}

#[test]
fn a_valid_trace_verifies_and_a_corrupted_step_does_not() {
    let expr = mul(add(lit(3), lit(4)), lit(5));
    let problem = Problem::Arithmetic { expr: expr.clone() };
    let target = int_target(ARITH_ANSWER_FIELD, 35).expect("target");
    let steps = vec![
        TraceStep::Eval { expr: lit(3), value: 3 },
        TraceStep::Eval { expr: lit(4), value: 4 },
        TraceStep::Eval { expr: add(lit(3), lit(4)), value: 7 },
        TraceStep::Eval { expr: lit(5), value: 5 },
        TraceStep::Eval { expr: expr.clone(), value: 35 },
    ];
    let trace = DerivationTrace::new(steps).expect("non-empty");
    assert!(verify_trace_parts(&problem, &target, &trace).is_ok());
    let record = ReasoningRecord::verified(draft(problem.clone(), target.clone(), Some(trace)));
    assert!(record.is_ok());

    let mut wrong = vec![
        TraceStep::Eval { expr: lit(3), value: 3 },
        TraceStep::Eval { expr: add(lit(3), lit(4)), value: 8 },
        TraceStep::Eval { expr: expr.clone(), value: 35 },
    ];
    let bad = DerivationTrace::new(wrong.clone()).expect("non-empty");
    assert!(verify_trace_parts(&problem, &target, &bad).is_err());
    wrong.pop();
    let short = DerivationTrace::new(wrong).expect("non-empty");
    assert!(
        verify_trace_parts(&problem, &target, &short).is_err(),
        "a trace that does not end on the whole expression must be rejected"
    );
    assert!(DerivationTrace::new(Vec::new()).is_err());
}

#[test]
fn a_linear_trace_is_checked_step_by_step() {
    let problem = Problem::LinearEquation { a: 2, b: 1, c: 7 };
    let target = rational_target(X_NUM_FIELD, X_DEN_FIELD, Rational::from_int(3)).expect("target");
    let good = DerivationTrace::new(vec![
        TraceStep::SubtractBothSides { a: 2, b: 1, c: 7, rhs: 6 },
        TraceStep::DivideBothSides { a: 2, d: 6, x: Rational::from_int(3) },
    ])
    .expect("non-empty");
    assert!(verify_trace_parts(&problem, &target, &good).is_ok());

    let bad_rhs = DerivationTrace::new(vec![
        TraceStep::SubtractBothSides { a: 2, b: 1, c: 7, rhs: 5 },
        TraceStep::DivideBothSides { a: 2, d: 5, x: Rational::new(5, 2).expect("rational") },
    ])
    .expect("non-empty");
    assert!(verify_trace_parts(&problem, &target, &bad_rhs).is_err());

    let bad_division = DerivationTrace::new(vec![
        TraceStep::SubtractBothSides { a: 2, b: 1, c: 7, rhs: 6 },
        TraceStep::DivideBothSides { a: 2, d: 6, x: Rational::from_int(4) },
    ])
    .expect("non-empty");
    assert!(verify_trace_parts(&problem, &target, &bad_division).is_err());
}

// ---------------------------------------------------------------------------------------
// 2. the exact oracles
// ---------------------------------------------------------------------------------------

#[test]
fn the_oracle_evaluates_the_canonical_text() {
    assert_eq!(eval_arith_str("((3+4)*5)").expect("value"), 35);
    assert_eq!(eval_arith_str("(7-2)").expect("value"), 5);
    assert_eq!(eval_arith_str("(0-5)").expect("value"), -5);
    assert_eq!(eval_arith_str("((6*4)/3)").expect("value"), 8);
    assert_eq!(eval_arith_str("42").expect("value"), 42);
    assert_eq!(eval_arith_str("((0-12)+4)").expect("value"), -8);
}

#[test]
fn the_oracle_agrees_with_the_tree_evaluation() {
    let expressions = vec![
        add(lit(2), lit(3)),
        mul(add(lit(3), lit(4)), lit(5)),
        sub(mul(lit(9), lit(9)), lit(40)),
        div(mul(lit(6), lit(4)), lit(3)),
        add(div(mul(lit(6), lit(4)), lit(3)), lit(100)),
        sub(lit(0), mul(lit(7), lit(6))),
    ];
    for e in expressions {
        let by_tree = eval_tree(&e).expect("tree value");
        let by_text = eval_arith_str(&e.canonical()).expect("text value");
        assert_eq!(by_tree, by_text, "disagreement on {}", e.canonical());
    }
}

#[test]
fn the_oracle_rejects_a_non_exact_division() {
    assert!(eval_arith_str("(7/2)").is_err());
    assert!(eval_arith_str("(8/2)").is_ok());
    assert!(eval_arith_str("(8/0)").is_err());
    assert!(eval_tree(&div(lit(7), lit(2))).is_err());
}

#[test]
fn the_oracle_rejects_integer_overflow() {
    assert!(eval_arith_str("(9223372036854775807+1)").is_err());
    assert!(eval_arith_str("(9223372036854775807*2)").is_err());
    assert!(eval_arith_str("(9223372036854775807+0)").is_ok());
}

#[test]
fn the_oracle_rejects_a_malformed_expression() {
    assert!(eval_arith_str("").is_err());
    assert!(eval_arith_str("(1+2").is_err());
    assert!(eval_arith_str("1+2").is_err(), "the canonical form is fully parenthesised");
    assert!(eval_arith_str("((1+2)3)").is_err());
    assert!(eval_arith_str("(+1)").is_err());
}

#[test]
fn rationals_are_reduced_and_exact() {
    let a = Rational::new(6, 4).expect("rational");
    assert_eq!((a.num(), a.den()), (3, 2));
    assert_eq!(a.to_text(), "3/2");
    assert!(!a.is_integer());
    let b = Rational::new(3, -2).expect("rational");
    assert_eq!((b.num(), b.den()), (-3, 2));
    let c = Rational::new(4, 2).expect("rational");
    assert_eq!(c.to_text(), "2");
    assert!(c.is_integer());
    assert_eq!(c.as_int().expect("integer"), 2);
    assert!(a.as_int().is_err());
    assert!(Rational::new(1, 0).is_err());
    assert_eq!(
        Rational::new(1, 3).expect("r").add(Rational::new(1, 6).expect("r")).expect("r").to_text(),
        "1/2"
    );
    assert_eq!(
        Rational::new(2, 3).expect("r").mul(Rational::new(3, 4).expect("r")).expect("r").to_text(),
        "1/2"
    );
    assert_eq!(
        Rational::new(1, 2).expect("r").sub(Rational::new(1, 2).expect("r")).expect("r").to_text(),
        "0"
    );
    assert!(Rational::new(1, 2).expect("r").div(Rational::from_int(0)).is_err());
}

#[test]
fn the_linear_oracle_solves_and_substitutes() {
    let x = solve_linear(2, 1, 7).expect("solution");
    assert_eq!(x.to_text(), "3");
    assert!(check_linear_solution(2, 1, 7, x).is_ok());

    let y = solve_linear(3, 1, 1).expect("solution");
    assert_eq!(y.to_text(), "0");
    assert!(check_linear_solution(3, 1, 1, y).is_ok());

    let z = solve_linear(2, 0, 3).expect("solution");
    assert_eq!(z.to_text(), "3/2");
    assert!(check_linear_solution(2, 0, 3, z).is_ok());

    let w = solve_linear(4, -3, 2).expect("solution");
    assert_eq!(w.to_text(), "5/4");
    assert!(check_linear_solution(4, -3, 2, w).is_ok());

    let neg = solve_linear(3, 10, 1).expect("solution");
    assert_eq!(neg.to_text(), "-3");
    assert!(check_linear_solution(3, 10, 1, neg).is_ok());

    assert!(solve_linear(0, 1, 2).is_err());
    assert!(check_linear_solution(2, 1, 7, Rational::from_int(4)).is_err());
}

#[test]
fn the_oracle_reports_the_answer_it_computed() {
    let p = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    assert_eq!(answer_of(&p).expect("answer"), OracleAnswer::Int(5));
    let q = Problem::LinearEquation { a: 2, b: 0, c: 3 };
    assert_eq!(
        answer_of(&q).expect("answer"),
        OracleAnswer::Rational(Rational::new(3, 2).expect("r"))
    );
}

#[test]
fn verify_record_parts_rejects_a_missing_or_mistyped_field() {
    let problem = Problem::Arithmetic { expr: add(lit(2), lit(3)) };
    let wrong_field = Target::Structured(vec![("answer".to_string(), TargetValue::Int(5))]);
    assert!(verify_record_parts(&problem, &wrong_field).is_err());
    let not_structured = Target::Regression(vec![5.0]);
    assert!(verify_record_parts(&problem, &not_structured).is_err());
    let text_field = Target::Structured(vec![(
        ARITH_ANSWER_FIELD.to_string(),
        TargetValue::Text("5".to_string()),
    )]);
    assert!(verify_record_parts(&problem, &text_field).is_err());
    assert!(target_int(&wrong_field, "answer").is_ok());
    assert!(target_int(&wrong_field, "nope").is_err());
}

// ---------------------------------------------------------------------------------------
// 3. the two generators
// ---------------------------------------------------------------------------------------

#[test]
fn the_arithmetic_generator_is_deterministic() {
    let profile = SplitProfile::train();
    let g = ArithmeticGenerator::new();
    let a = g
        .generate(&profile, Template::ArithSum, 25)
        .expect("generates");
    let b = g
        .generate(&profile, Template::ArithSum, 25)
        .expect("generates");
    assert_eq!(a.records.len(), 25);
    for (x, y) in a.records.iter().zip(b.records.iter()) {
        assert_eq!(x.id, y.id);
        assert_eq!(x.canonical(), y.canonical());
        assert_eq!(x.target, y.target);
        assert_eq!(x.seed, y.seed);
        assert_eq!(x.trace, y.trace);
    }
    assert_eq!(a.attempts, b.attempts);
    assert_eq!(a.rejected_duplicates, b.rejected_duplicates);
}

#[test]
fn a_different_seed_produces_a_different_corpus() {
    let profile = SplitProfile::train();
    let other = profile.clone().with_seed(profile.seed ^ 0x5555_5555);
    let g = ArithmeticGenerator::new();
    let a = g.generate(&profile, Template::ArithSum, 20).expect("generates");
    let b = g.generate(&other, Template::ArithSum, 20).expect("generates");
    let ca: Vec<String> = a.records.iter().map(|r| r.canonical()).collect();
    let cb: Vec<String> = b.records.iter().map(|r| r.canonical()).collect();
    assert_ne!(ca, cb, "a different seed must change the instances");
}

#[test]
fn every_arithmetic_record_is_recomputed_by_the_oracle() {
    let g = ArithmeticGenerator::new();
    let mut checked = 0usize;
    for (split, profile, template) in [
        (Split::Train, SplitProfile::train(), Template::ArithSum),
        (Split::Train, SplitProfile::train(), Template::ArithProduct),
        (Split::Validation, SplitProfile::validation(), Template::ArithNested),
        (Split::Test, SplitProfile::test(), Template::ArithExactDiv),
    ] {
        let batch = g.generate(&profile, template, 40).expect("generates");
        assert_eq!(batch.split, split);
        assert_eq!(batch.template, template);
        for r in &batch.records {
            assert_eq!(r.split, split);
            assert_eq!(r.template, template);
            assert_eq!(r.verification(), VerificationStatus::VerifiedByOracle);
            let expr = match &r.problem {
                Problem::Arithmetic { expr } => expr,
                other => panic!("unexpected problem {other:?}"),
            };
            let oracle_value = eval_arith_str(&expr.canonical()).expect("oracle value");
            assert_eq!(
                r.target_int(ARITH_ANSWER_FIELD).expect("int target"),
                oracle_value,
                "record {} disagrees with the oracle",
                r.id
            );
            assert_eq!(oracle_value, eval_tree(expr).expect("tree value"));
            checked += 1;
        }
    }
    assert!(checked >= 160, "expected at least 160 records, got {checked}");
}

#[test]
fn arithmetic_answers_match_hand_computation() {
    // The generator builds the tree; the oracle reads the canonical text. Neither is
    // hand-checked here — these six are, so a shared blind spot in both is caught.
    let cases: Vec<(ArithExpr, i64)> = vec![
        (add(lit(2), lit(3)), 5),
        (sub(lit(2), lit(3)), -1),
        (mul(lit(7), lit(6)), 42),
        (mul(add(lit(3), lit(4)), lit(5)), 35),
        (div(mul(lit(6), lit(4)), lit(3)), 8),
        (add(div(mul(lit(6), lit(4)), lit(3)), lit(100)), 108),
    ];
    for (expr, expected) in cases {
        assert_eq!(eval_arith_str(&expr.canonical()).expect("value"), expected);
        assert_eq!(eval_tree(&expr).expect("value"), expected);
    }
}

#[test]
fn the_arithmetic_generator_respects_the_profile_range_and_depth() {
    for (profile, template) in [
        (SplitProfile::train(), Template::ArithSum),
        (SplitProfile::train(), Template::ArithProduct),
        (SplitProfile::validation(), Template::ArithNested),
        (SplitProfile::test(), Template::ArithExactDiv),
    ] {
        let batch = ArithmeticGenerator::new()
            .generate(&profile, template, 40)
            .expect("generates");
        for r in &batch.records {
            let expr = match &r.problem {
                Problem::Arithmetic { expr } => expr,
                other => panic!("unexpected problem {other:?}"),
            };
            assert!(
                expr.depth() <= profile.max_depth,
                "{} has depth {} > {}",
                r.id,
                expr.depth(),
                profile.max_depth
            );
            for v in expr.literals() {
                assert!(
                    profile.range.contains(v),
                    "{} uses literal {v} outside {:?}",
                    r.id,
                    profile.range
                );
            }
            for op in expr.ops() {
                assert!(
                    profile.allows_op(op),
                    "{} uses operator {} which the split forbids",
                    r.id,
                    op.name()
                );
            }
            assert!(r.trace.is_some(), "{} has no trace", r.id);
        }
    }
}

#[test]
fn the_linear_generator_is_deterministic_and_verified() {
    let g = LinearEquationGenerator::new();
    for (profile, template) in [
        (SplitProfile::train(), Template::LinEqIntegerRoot),
        (SplitProfile::validation(), Template::LinEqRationalRoot),
        (SplitProfile::test(), Template::LinEqNegativeRoot),
    ] {
        let a = g.generate(&profile, template, 30).expect("generates");
        let b = g.generate(&profile, template, 30).expect("generates");
        assert_eq!(a.records.len(), 30);
        for (x, y) in a.records.iter().zip(b.records.iter()) {
            assert_eq!(x.canonical(), y.canonical());
            assert_eq!(x.target, y.target);
        }
        for r in &a.records {
            assert_eq!(r.template, template);
            assert_eq!(r.split, profile.split);
            assert_eq!(r.verification(), VerificationStatus::VerifiedByOracle);
            let (aa, bb, cc) = match &r.problem {
                Problem::LinearEquation { a, b, c } => (*a, *b, *c),
                other => panic!("unexpected problem {other:?}"),
            };
            assert_ne!(aa, 0);
            // Independent re-derivation: solve, substitute, compare with the stored target.
            let x = solve_linear(aa, bb, cc).expect("solution");
            check_linear_solution(aa, bb, cc, x).expect("substitution");
            let num = r.target_int(X_NUM_FIELD).expect("num");
            let den = r.target_int(X_DEN_FIELD).expect("den");
            assert_eq!(Rational::new(num, den).expect("rational"), x);
            match template {
                Template::LinEqIntegerRoot => {
                    assert!(x.is_integer() && x.num() > 0, "{} root {}", r.id, x.to_text());
                }
                Template::LinEqRationalRoot => {
                    assert!(!x.is_integer(), "{} root {}", r.id, x.to_text());
                    assert!(x.den() == 2 || x.den() == 3, "{} den {}", r.id, x.den());
                    assert!(x.num() > 0);
                }
                Template::LinEqNegativeRoot => {
                    assert!(x.is_integer() && x.num() < 0, "{} root {}", r.id, x.to_text());
                }
                other => panic!("unexpected template {}", other.name()),
            }
            assert!(r.trace.is_some());
            assert!(r.trace.as_ref().expect("trace").steps().len() == 2);
        }
    }
}

#[test]
fn a_generator_deduplicates_canonical_forms_within_a_call() {
    let profile = SplitProfile::train();
    let batch = ArithmeticGenerator::new()
        .generate(&profile, Template::ArithSum, 120)
        .expect("generates");
    let mut seen: Vec<String> = Vec::new();
    for r in &batch.records {
        let c = r.canonical();
        assert!(!seen.contains(&c), "duplicate canonical form {c}");
        seen.push(c);
    }
    assert_eq!(seen.len(), 120);
    // Every attempt either produced a record or was counted as a rejection.
    assert_eq!(
        batch.attempts,
        batch.records.len() + batch.rejected_duplicates + batch.rejected_unsatisfiable,
        "the rejection counters must account for every attempt"
    );
    assert!(batch.attempts >= 120);
    // `arith.sum` has far more instances than the request, so nothing should be
    // rejected as unsatisfiable.
    assert_eq!(batch.rejected_unsatisfiable, 0);
}

#[test]
fn a_generator_refuses_a_template_the_split_forbids() {
    let g = ArithmeticGenerator::new();
    let train = SplitProfile::train();
    // `arith.exact_div` is held out for the test split.
    assert!(g.generate(&train, Template::ArithExactDiv, 5).is_err());
    // A template of another generator is not this generator's.
    assert!(g.generate(&train, Template::LinEqIntegerRoot, 5).is_err());
    // A zero count is not a request.
    assert!(g.generate(&train, Template::ArithSum, 0).is_err());
    // The validation profile does not allow a train template.
    assert!(g
        .generate(&SplitProfile::validation(), Template::ArithSum, 5)
        .is_err());
    // The linear generator refuses an arithmetic template.
    assert!(LinearEquationGenerator::new()
        .generate(&train, Template::ArithSum, 5)
        .is_err());
}

#[test]
fn generate_profile_produces_every_allowed_template_of_the_generator() {
    let profile = SplitProfile::train();
    let batches = ArithmeticGenerator::new()
        .generate_profile(&profile, 10)
        .expect("generates");
    let templates: Vec<Template> = batches.iter().map(|b| b.template).collect();
    assert_eq!(templates, vec![Template::ArithSum, Template::ArithProduct]);
    let linear = LinearEquationGenerator::new()
        .generate_profile(&profile, 10)
        .expect("generates");
    assert_eq!(linear.len(), 1);
    assert_eq!(linear[0].template, Template::LinEqIntegerRoot);
}

// ---------------------------------------------------------------------------------------
// 4. evaluation isolation, leakage, curriculum, dataset
// ---------------------------------------------------------------------------------------

#[test]
fn the_split_profiles_partition_templates_and_seeds() {
    let train = SplitProfile::train();
    let validation = SplitProfile::validation();
    let test = SplitProfile::test();
    assert_eq!(train.split, Split::Train);
    assert_eq!(validation.split, Split::Validation);
    assert_eq!(test.split, Split::Test);
    assert_eq!(train.seed, TRAIN_SEED);
    assert_eq!(validation.seed, VALIDATION_SEED);
    assert_eq!(test.seed, TEST_SEED);
    assert_ne!(train.seed, validation.seed);
    assert_ne!(validation.seed, test.seed);
    assert_ne!(train.seed, test.seed);

    let all = [train.clone(), validation.clone(), test.clone()];
    for (i, a) in all.iter().enumerate() {
        a.validate().expect("valid profile");
        for (j, b) in all.iter().enumerate() {
            if i == j {
                continue;
            }
            for t in &a.templates {
                assert!(
                    !b.templates.contains(t),
                    "template {} appears in two splits",
                    t.name()
                );
            }
        }
    }
    // Every template of the schema is assigned to exactly one split.
    for t in Template::all() {
        let owners = all.iter().filter(|p| p.allows(t)).count();
        assert_eq!(owners, 1, "template {} has {owners} owners", t.name());
    }
    // Test extrapolates the value range and the depth, and holds an operator out.
    assert!(test.range.max > train.range.max);
    assert!(test.max_depth > train.max_depth);
    assert!(test.allows_op(Op::ExactDiv));
    assert!(!train.allows_op(Op::ExactDiv));
    assert!(!validation.allows_op(Op::ExactDiv));
}

#[test]
fn a_profile_seed_derives_a_distinct_seed_per_template() {
    let profile = SplitProfile::train();
    let a = profile.template_seed(Template::ArithSum);
    let b = profile.template_seed(Template::ArithProduct);
    assert_ne!(a, b);
    assert_eq!(a, SplitProfile::train().template_seed(Template::ArithSum));
    assert_ne!(
        a,
        SplitProfile::validation().template_seed(Template::ArithSum)
    );
}

#[test]
fn the_generated_corpus_has_no_leakage() {
    let c = corpus::generate(12).expect("generates");
    assert_eq!(c.train.len(), 36, "3 train templates x 12");
    assert_eq!(c.validation.len(), 24, "2 validation templates x 12");
    assert_eq!(c.test.len(), 24, "2 test templates x 12");
    assert!(c.isolation.is_clean(), "{}", c.isolation.to_text());
    assert!(c.isolation.shared_templates.is_empty());
    assert!(c.isolation.cross_split_canonical.is_empty());
    assert!(c.isolation.cross_split_near_duplicates.is_empty());
    assert!(c.isolation.duplicate_ids.is_empty());
    assert!(c.isolation.within_split_canonical_duplicates.is_empty());
}

#[test]
fn the_test_split_extrapolates_the_value_range_and_the_depth() {
    let c = corpus::generate(40).expect("generates");
    let train_max = c
        .train
        .iter()
        .filter_map(|r| match &r.problem {
            Problem::Arithmetic { expr } => Some(expr.max_literal()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let test_max = c
        .test
        .iter()
        .filter_map(|r| match &r.problem {
            Problem::Arithmetic { expr } => Some(expr.max_literal()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    assert!(train_max <= 20, "train literal {train_max} above the train range");
    assert!(
        test_max > 20,
        "the test split must extrapolate beyond the train value range (max {test_max})"
    );
    let test_depth = c
        .test
        .iter()
        .filter_map(|r| match &r.problem {
            Problem::Arithmetic { expr } => Some(expr.depth()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let train_depth = c
        .train
        .iter()
        .filter_map(|r| match &r.problem {
            Problem::Arithmetic { expr } => Some(expr.depth()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    assert_eq!(train_depth, 2);
    assert_eq!(test_depth, 3);
}

#[test]
fn the_leakage_check_detects_a_shared_template_and_a_duplicate() {
    let c = corpus::generate(6).expect("generates");
    // Move one test record into the validation list and relabel it: the template
    // `arith.exact_div` is then shared between validation and test.
    let mut moved = c.test[0].clone();
    moved.split = Split::Validation;
    let mut validation = c.validation.clone();
    validation.push(moved);
    let report = check_isolation(&c.train, &validation, &c.test).expect("check runs");
    assert!(!report.is_clean());
    assert!(!report.shared_templates.is_empty());

    // The same canonical problem on both sides is caught even with the same template.
    let mut duplicate = c.train[0].clone();
    duplicate.split = Split::Validation;
    let mut validation2 = c.validation.clone();
    validation2.push(duplicate);
    let report2 = check_isolation(&c.train, &validation2, &c.test).expect("check runs");
    assert!(!report2.cross_split_canonical.is_empty());
    assert!(!report2.duplicate_ids.is_empty());
}

#[test]
fn the_leakage_check_refuses_a_mislabelled_record() {
    let c = corpus::generate(4).expect("generates");
    // A train record passed as validation: the check refuses to reason about it.
    assert!(check_isolation(&c.train, &c.train, &c.test).is_err());
}

#[test]
fn deduplicate_removes_repeated_canonical_forms() {
    let c = corpus::generate(4).expect("generates");
    let mut records = c.train.clone();
    let extra = records[0].clone();
    records.push(extra);
    let (kept, removed) = deduplicate(records);
    assert_eq!(removed, 1);
    assert_eq!(kept.len(), c.train.len());
}

#[test]
fn the_curriculum_stages_are_ordered_and_cover_every_difficulty() {
    let s = stages();
    assert_eq!(s.len(), 4);
    for (i, stage) in s.iter().enumerate() {
        assert_eq!(stage.index as usize, i);
        assert!(!stage.name.is_empty());
        assert!(!stage.skills.is_empty());
        assert!(stage.difficulty.0 <= stage.difficulty.1);
    }
    assert_eq!(s[0].name, "primitives");
    assert!(s[0].difficulty.0 < s[3].difficulty.0);
    for level in MIN_DIFFICULTY..=MAX_DIFFICULTY {
        let stage = stage_of_level(level).expect("covered");
        assert!(level >= stage.difficulty.0 && level <= stage.difficulty.1);
    }
    assert!(stage_of_level(0).is_err());
    assert!(stage_of_level(6).is_err());
    // The stages are a partition of 1..=5: no level belongs to two stages.
    for level in MIN_DIFFICULTY..=MAX_DIFFICULTY {
        let owners = s
            .iter()
            .filter(|st| level >= st.difficulty.0 && level <= st.difficulty.1)
            .count();
        assert_eq!(owners, 1, "difficulty {level} has {owners} stages");
    }
}

#[test]
fn the_largest_remainder_method_always_sums_to_the_total() {
    for total in [1usize, 2, 3, 7, 10, 100, 1000] {
        let shares = largest_remainder(total, &[1, 1, 1]).expect("shares");
        assert_eq!(shares.iter().sum::<usize>(), total);
        let max = shares.iter().max().copied().unwrap_or(0);
        let min = shares.iter().min().copied().unwrap_or(0);
        assert!(max - min <= 1, "shares {shares:?} are not balanced");
        let shares = largest_remainder(total, &[3, 1]).expect("shares");
        assert_eq!(shares.iter().sum::<usize>(), total);
        assert!(shares[0] >= shares[1]);
    }
    assert!(largest_remainder(10, &[]).is_err());
    assert!(largest_remainder(10, &[0, 0]).is_err());
}

#[test]
fn a_balanced_schedule_covers_domains_and_difficulties_evenly() {
    let domains = [(Domain::Arithmetic, 1u32), (Domain::Algebra, 1u32)];
    let difficulties = [1u8, 2, 3, 4, 5];
    let quotas = balanced_schedule(500, &domains, &difficulties).expect("schedule");
    assert_eq!(quota_total(&quotas), 500);
    assert_eq!(quotas.len(), 10);
    for d in [Domain::Arithmetic, Domain::Algebra] {
        let total: usize = quotas.iter().filter(|q| q.domain == d).map(|q| q.count).sum();
        assert_eq!(total, 250);
    }
    for q in &quotas {
        assert!(q.count > 0);
        assert!((1..=5).contains(&q.difficulty));
    }
    let shares = difficulty_share_percent(&quotas);
    assert_eq!(shares.len(), 5);
    for (_, pct) in &shares {
        assert!(*pct <= 21, "a difficulty level holds {pct}% of the schedule");
    }
    check_difficulty_balance(&quotas, 25).expect("no level above 25%");

    assert!(balanced_schedule(0, &domains, &difficulties).is_err());
    assert!(balanced_schedule(10, &[], &difficulties).is_err());
    assert!(balanced_schedule(10, &domains, &[]).is_err());
    assert!(balanced_schedule(10, &[(Domain::Arithmetic, 1), (Domain::Arithmetic, 1)], &[1]).is_err());
    assert!(balanced_schedule(10, &domains, &[9]).is_err());
}

#[test]
fn the_difficulty_balance_guard_rejects_a_dominated_schedule() {
    let dominated = vec![
        Quota { domain: Domain::Arithmetic, difficulty: 1, count: 90 },
        Quota { domain: Domain::Algebra, difficulty: 3, count: 10 },
    ];
    assert_eq!(quota_total(&dominated), 100);
    assert!(check_difficulty_balance(&dominated, 50).is_err());
    let shares = difficulty_share_percent(&dominated);
    assert!(shares.contains(&(1u8, 90u32)));
    let balanced = vec![
        Quota { domain: Domain::Arithmetic, difficulty: 1, count: 25 },
        Quota { domain: Domain::Algebra, difficulty: 2, count: 25 },
        Quota { domain: Domain::Arithmetic, difficulty: 3, count: 25 },
        Quota { domain: Domain::Algebra, difficulty: 4, count: 25 },
    ];
    check_difficulty_balance(&balanced, 30).expect("even schedule is balanced");
}

#[test]
fn the_reasoning_dataset_serves_samples_through_the_dataset_trait() {
    let c = corpus::generate(8).expect("generates");
    let ds = c.dataset(Split::Train).expect("dataset");
    assert_eq!(ds.split(), Split::Train);
    assert_eq!(ds.len(), c.train.len());
    assert!(!ds.is_empty());
    assert_eq!(ds.identity().items, ds.len());
    assert_eq!(ds.identity().format_version, 1);
    assert!(!ds.identity().fingerprint.is_empty());
    assert_eq!(ds.generator_version(), "arith-expr/1,lin-eq/1");
    assert!(!ds.split_manifest().is_empty());

    let sample = ds.get(0).expect("sample");
    assert_eq!(sample.index, 0);
    assert_eq!(sample.split, Split::Train);
    let tokens = sample.input.tokens().expect("token input");
    let text: String = tokens
        .iter()
        .map(|t| u8::try_from(*t).expect("byte token") as char)
        .collect();
    assert_eq!(text, ds.record(0).expect("record").canonical());
    assert_eq!(sample.target, ds.record(0).expect("record").target);
    assert!(sample.input.features().is_err(), "a token row has no float view");

    assert!(ds.get(ds.len()).is_err());
    assert!(ds.record(ds.len()).is_err());

    let counts = ds.template_counts();
    assert_eq!(counts.iter().map(|(_, n)| *n).sum::<usize>(), ds.len());
}

#[test]
fn a_reasoning_dataset_is_deterministic_and_rejects_a_bad_corpus() {
    let a = corpus::generate(5).expect("generates");
    let b = corpus::generate(5).expect("generates");
    let da = a.dataset(Split::Test).expect("dataset");
    let db = b.dataset(Split::Test).expect("dataset");
    assert_eq!(da.identity().fingerprint, db.identity().fingerprint);
    assert_eq!(da.len(), db.len());

    // A record from another split is refused.
    assert!(ffhq_diffusion_rs::reasoning::ReasoningDataset::new(
        "mixed",
        Split::Train,
        a.test.clone()
    )
    .is_err());
    // An empty corpus is refused.
    assert!(ffhq_diffusion_rs::reasoning::ReasoningDataset::new(
        "empty",
        Split::Train,
        Vec::new()
    )
    .is_err());
    // A duplicate canonical problem is refused.
    let mut doubled = a.train.clone();
    let extra = doubled[0].clone();
    doubled.push(extra);
    assert!(ffhq_diffusion_rs::reasoning::ReasoningDataset::new(
        "doubled",
        Split::Train,
        doubled
    )
    .is_err());
}

#[test]
fn the_dataloader_batches_a_reasoning_dataset() {
    let c = corpus::generate(10).expect("generates");
    let ds = c.dataset(Split::Train).expect("dataset");
    let config = LoaderConfig::new(8)
        .expect("config")
        .with_drop_last(true)
        .with_epoch(0);
    let mut loader =
        DataLoader::new(&ds, Box::new(Shuffled::new(2027)), config).expect("loader");
    let mut rows = 0usize;
    while let Some(batch) = loader.next_batch().expect("batch") {
        assert_eq!(batch.rows, 8);
        assert_eq!(batch.split, Split::Train);
        for (i, idx) in batch.indices.iter().enumerate() {
            let record = ds.record(*idx).expect("record");
            assert_eq!(
                batch.inputs[i],
                Input::Tokens(record.canonical().bytes().map(|b| b as u32).collect())
            );
            assert_eq!(batch.targets[i], record.target);
        }
        rows += batch.rows;
    }
    assert_eq!(rows, (ds.len() / 8) * 8);
    assert!(rows > 0);
}

#[test]
fn a_record_maps_to_a_sample_with_its_own_split() {
    let c = corpus::generate(3).expect("generates");
    let record = &c.validation[0];
    let sample = record.to_sample(7).expect("sample");
    assert_eq!(sample.index, 7);
    assert_eq!(sample.split, Split::Validation);
    assert_eq!(sample.target, record.target);
    let tokens = sample.input.tokens().expect("tokens");
    let text: String = tokens
        .iter()
        .map(|t| u8::try_from(*t).expect("byte") as char)
        .collect();
    assert_eq!(text, record.canonical());
}

// ---------------------------------------------------------------------------------------
// 5. source rules
// ---------------------------------------------------------------------------------------

fn code_only(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        match line.find("//") {
            Some(i) => out.push_str(&line[..i]),
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

#[test]
fn reasoning_layer_source_rules() {
    fn walk(dir: &str, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files: Vec<PathBuf> = Vec::new();
    walk("src/reasoning", &mut files);
    files.sort();
    assert!(
        files.len() >= 8,
        "expected the reasoning modules, found {files:?}"
    );

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let raw = fs::read_to_string(p).expect("read");
        let text = code_only(&raw);
        // Layering: `reasoning` may use core, data and itself only.
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "data", "reasoning"].contains(&name.as_str()),
                "{path} refers to crate::{name}; reasoning may only use core, data and itself"
            );
            rest = after;
        }
        for forbidden in [
            "unsafe",
            "std::env",
            "static mut",
            "thread_local",
            "panic!(",
            ".unwrap(",
            ".expect(",
            "std::time",
            "SystemTime",
            "Instant::",
        ] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in [
            "CUdeviceptr",
            "CUcontext",
            "CUmodule",
            "CUfunction",
            "CUresult",
            "crate::gpu",
            "crate::tensor",
        ] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }
}

#[test]
fn the_reasoning_module_is_exported_from_the_crate_root() {
    // A smoke check that the public surface the tests use is reachable from the crate.
    let g = ArithmeticGenerator::new();
    assert_eq!(g.name(), "arith-expr");
    assert_eq!(g.version(), 1);
    assert_eq!(g.templates().len(), 4);
    assert_eq!(g.id().expect("id").to_text(), "arith-expr/1");
    let l = LinearEquationGenerator::new();
    assert_eq!(l.name(), "lin-eq");
    assert_eq!(l.templates().len(), 3);
    assert!(ValueRange::new(0, 1).is_ok());
    assert!(ValueRange::new(-1, 1).is_err());
    assert!(ValueRange::new(5, 1).is_err());
    assert!(ValueRange::new(1, 5).expect("range").contains(3));
}
