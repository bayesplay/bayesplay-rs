use bayesplay::prelude::*;
use interface::*;
use serde_json::{Value, json};

fn prior(x: f64) -> Value {
    json!({"family":"point","params":[{"name":"point","value":x}]})
}

#[test]
fn fixed_planning_preserves_order_and_unresolved_entries() {
    let input = json!({"designs":{"family":"normal","standard_errors":[0.2,1e-30,0.2]},
        "alternative":prior(1.),"null":prior(1.),"effect":1.});
    let request: FixedPlanningInterface = serde_json::from_value(input).unwrap();
    let output =
        fixed_planning(serde_json::from_value(serde_json::to_value(request).unwrap()).unwrap())
            .unwrap();
    assert_eq!(output[0], output[2]);
    assert_eq!(
        serde_json::to_value(output).unwrap(),
        json!([{"H0":0.,"inconclusive":1.,"H1":0.},null,{"H0":0.,"inconclusive":1.,"H1":0.}])
    );
}

#[test]
fn seeded_sequential_planning_matches_rust() {
    let input = json!({"looks":{"family":"normal","sample_sizes":[10,20],"population_sd":2},
        "alternative":prior(0.5),"null":prior(0.),"effect":0.25,"seed":"18446744073709551615","studies":32,"keep_paths":4});
    let request = serde_json::from_value(input).unwrap();
    let output = sequential_planning(request).unwrap().unwrap();
    let point = |x| PointPrior::new(x).unwrap().into();
    let mut study =
        planning::SequentialStudy::normal(vec![10, 20], 2., point(0.5), point(0.), 0.25, 3.);
    study.seed = u64::MAX;
    study.studies = 32;
    study.keep_paths = 4;
    let expected = planning::sequential_rates(&study).unwrap().unwrap();
    assert_eq!(output.stopped, expected.stopped);
    assert_eq!(output.ended_at, expected.ended_at);
    assert_eq!(output.ended_by, expected.ended_by);
    assert_eq!(output.rates, expected.rates);
    assert_eq!(output.average_size, expected.average_size);
    assert_eq!(
        output.paths,
        expected
            .paths
            .into_iter()
            .map(|path| path.into_iter().map(Some).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    let encoded = serde_json::to_value(&output).unwrap();
    assert_eq!(
        serde_json::from_value::<SequentialPlanningOutput>(encoded).unwrap(),
        output
    );
}

#[test]
fn invalid_schedule_and_overflowing_path_have_distinct_results() {
    let mut input = json!({"looks":{"family":"normal","sample_sizes":[10,10],"population_sd":1},
        "alternative":prior(100.),"null":prior(0.),"effect":100.,"studies":1});
    assert!(matches!(
        sequential_planning(serde_json::from_value(input.clone()).unwrap()),
        Err(InterfaceError::Planning(_))
    ));
    input["looks"]["sample_sizes"] = json!([10]);
    let output = sequential_planning(serde_json::from_value(input).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(output.rates.h1, 1.);
    assert_eq!(
        serde_json::to_value(output).unwrap()["paths"],
        json!([[null]])
    );
}

#[test]
fn sequential_effect_size_json_accepts_both_designs() {
    for (looks, likelihoods) in [
        (
            json!({"family":"noncentral_d","sample_sizes":[12,20]}),
            vec![
                NoncentralDLikelihood::new(0.0, 12.0).unwrap().into(),
                NoncentralDLikelihood::new(0.0, 20.0).unwrap().into(),
            ],
        ),
        (
            json!({"family":"noncentral_d2","sample_sizes":[[8,12],[10,18]]}),
            vec![
                NoncentralD2Likelihood::new(0.0, 8.0, 12.0).unwrap().into(),
                NoncentralD2Likelihood::new(0.0, 10.0, 18.0).unwrap().into(),
            ],
        ),
    ] {
        let input = json!({"looks":looks,
            "alternative":prior(0.5),"null":prior(0.),"effect":0.25,"studies":8});
        let request: SequentialPlanningInterface = serde_json::from_value(input).unwrap();
        let mut study = planning::SequentialStudy::new(
            likelihoods,
            PointPrior::new(0.5).unwrap().into(),
            PointPrior::new(0.0).unwrap().into(),
            0.25,
            3.0,
        );
        study.studies = 8;
        let expected = planning::sequential_rates(&study).unwrap().unwrap();
        let output = sequential_planning(request).unwrap().unwrap();
        assert_eq!(output.ended_at, expected.ended_at);
        assert_eq!(output.rates, expected.rates);
        assert_eq!(output.average_size, expected.average_size);
        assert_eq!(
            output.paths,
            expected
                .paths
                .into_iter()
                .map(|path| path.into_iter().map(Some).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        );
    }
}
