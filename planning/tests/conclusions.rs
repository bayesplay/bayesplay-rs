use bayesplay::prelude::*;
use planning::{PlannedStudy, PlanningError, Support, conclusions};

fn normal(se: f64) -> Likelihood {
    NormalLikelihood::new(9.0, se).unwrap().into()
}
fn point(x: f64) -> Prior {
    PointPrior::new(x).unwrap().into()
}
fn study() -> PlannedStudy {
    PlannedStudy {
        likelihoods: vec![normal(0.2)],
        alt: point(0.5),
        nul: point(0.0),
        effect: 0.5,
        cutoff: 3.0,
    }
}

#[test]
fn normal_boundaries_in_both_directions_and_batch_order() {
    let mut study = study();
    study.likelihoods.push(normal(0.1));
    for reverse in [false, true] {
        if reverse {
            std::mem::swap(&mut study.alt, &mut study.nul);
        }
        let (low, high) = if reverse {
            (Support::H1, Support::H0)
        } else {
            (Support::H0, Support::H1)
        };
        for (i, found) in conclusions(&study).unwrap().into_iter().enumerate() {
            let found = found.unwrap();
            let se: f64 = [0.2, 0.1][i];
            assert_eq!(found.supports(), [low, Support::Inconclusive, high]);
            let width = se.powi(2) * study.cutoff.ln() / 0.5;
            let edges = found.boundaries();
            assert!((edges[0] - (0.25 - width)).abs() < 1e-8);
            assert!((edges[1] - (0.25 + width)).abs() < 1e-8);
            assert_eq!(found.at(edges[0]), low);
            assert_eq!(found.at(edges[1]), high);
        }
    }
}

#[test]
fn binomial_design_is_rejected_at_its_input_index() {
    let mut study = study();
    study
        .likelihoods
        .push(BinomialLikelihood::new(12.0, 30.0).unwrap().into());
    assert!(
        matches!(conclusions(&study), Err(PlanningError::InvalidDesign { index: 1, reason }) if reason.contains("unsupported planning likelihood Binomial"))
    );
}

#[test]
fn invalid_studies_return_typed_errors() {
    let mut study = study();
    study
        .likelihoods
        .push(StudentTLikelihood::new(0.0, 1.0, 5.0).unwrap().into());
    assert!(matches!(
        conclusions(&study),
        Err(PlanningError::InvalidDesign { index: 1, .. })
    ));
    study.likelihoods.clear();
    assert!(matches!(conclusions(&study), Err(PlanningError::NoDesigns)));
    study.likelihoods.push(normal(0.2));
    study.effect = f64::NAN;
    assert!(matches!(
        conclusions(&study),
        Err(PlanningError::InvalidEffect(_))
    ));
    study.effect = 0.0;
    study.cutoff = 0.9;
    assert!(matches!(
        conclusions(&study),
        Err(PlanningError::InvalidCutoff(_))
    ));
    study.cutoff = 3.0;
    study.alt = PointPrior { point: f64::NAN }.into();
    assert!(matches!(
        conclusions(&study),
        Err(PlanningError::InvalidPrior { .. })
    ));
}

#[test]
fn effect_size_crossings_match_the_engine() {
    let mut study = study();
    study.likelihoods = vec![
        NoncentralDLikelihood::new(0.0, 40.0).unwrap().into(),
        NoncentralD2Likelihood::new(0.0, 24.0, 40.0).unwrap().into(),
    ];
    study.alt = CauchyPrior::new(0.0, 0.707, (Some(0.0), None))
        .unwrap()
        .into();
    let results = conclusions(&study).unwrap();
    for (design, result) in study.likelihoods.iter().zip(results) {
        let found = result.expect("effect-size design should be resolved");
        assert_eq!(
            found.supports(),
            [Support::H0, Support::Inconclusive, Support::H1]
        );
        let alt = (*design * study.alt).predictive();
        let nul = (*design * study.nul).predictive();
        for (&x, bf) in found.boundaries().iter().zip([1.0 / 3.0, 3.0]) {
            let actual = alt.function(x).unwrap() / nul.function(x).unwrap();
            assert!((actual / bf - 1.0).abs() < 1e-6);
        }
    }
}

#[test]
fn identical_hypotheses_give_one_decision() {
    let mut study = study();
    study.alt = study.nul;
    for (cutoff, expected) in [(1.0, Support::H1), (3.0, Support::Inconclusive)] {
        study.cutoff = cutoff;
        let found = conclusions(&study).unwrap().pop().unwrap().unwrap();
        assert!(found.boundaries().is_empty());
        assert_eq!(found.supports(), [expected]);
    }
}

#[test]
fn window_expands_toward_the_generating_effect_and_meets_each_tail_budget() {
    let mut study = study();
    // Shift only the generator far to the right of both analysis models.
    study.effect = 6.0;
    study
        .likelihoods
        .push(NoncentralDLikelihood::new(0.0, 8.0).unwrap().into());
    study
        .likelihoods
        .push(NoncentralD2Likelihood::new(0.0, 8.0, 10.0).unwrap().into());
    let results = conclusions(&study).unwrap();
    for (&design, result) in study.likelihoods.iter().zip(results) {
        let (lo, hi) = result.unwrap().searched_window();
        let truth = (design * point(study.effect)).predictive();
        let left = truth.probability_between(None, Some(lo)).unwrap();
        let right = truth.probability_between(Some(hi), None).unwrap();
        assert!(
            left <= 0.00005 && right <= 0.00005,
            "{lo}..{hi}: tail masses {left}, {right}"
        );
        if let Likelihood::Normal(l) = design {
            // The original left edge already qualified. The other side had to expand.
            assert_eq!(lo, -l.se);
            assert!(hi > study.effect + 3.8 * l.se);
        }
    }
}
