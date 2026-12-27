use ferrec::*;

fn graph() -> Csr {
    Csr::new(4, vec![0, 2, 4, 4], vec![0, 1, 0, 2], vec![1., 2., 3., 1.]).unwrap()
}

#[test]
fn factor_training() {
    let x = graph();
    let als = AlsOptions {
        factors: 3,
        iterations: 3,
        seed: 42,
        ..Default::default()
    };
    let cg = AlsOptions {
        cg_steps: Some(3),
        ..als
    };
    let bpr = BprOptions {
        factors: 3,
        iterations: 10,
        seed: 42,
        ..Default::default()
    };
    for (a, b) in [
        (fit_als(&x, als).unwrap(), fit_als(&x, als).unwrap()),
        (fit_als(&x, cg).unwrap(), fit_als(&x, cg).unwrap()),
        (fit_bpr(&x, bpr).unwrap(), fit_bpr(&x, bpr).unwrap()),
    ] {
        assert_eq!(a.users(), b.users());
        assert_eq!(a.items(), b.items());
        let ranked = a.recommend(0, &[1, 0, 1], 10).unwrap();
        assert_eq!(ranked.0.len(), 2);
        assert!(ranked.0.iter().all(|&i| i >= 2));
        assert_eq!(
            a.recommend_batch(&[0, 2], &[0, 2, 2], &[0, 1], 10).unwrap(),
            [ranked, a.recommend(2, &[], 10).unwrap()]
        );
        assert!(a.recommend(3, &[], 1).is_err());
        assert!(a.recommend(0, &[4], 1).is_err());
    }
    let b = fit_bpr(&x, bpr).unwrap();
    assert!(b.users().iter().all(|r| r.len() == 4 && r[3] == 1.));
    assert_ne!(
        b.users(),
        fit_bpr(&x, BprOptions { seed: 43, ..bpr }).unwrap().users()
    );
    assert_eq!(
        fit_als(&x, als).unwrap().recommend(2, &[], 2).unwrap().0,
        [0, 1]
    );
}

#[test]
fn exact_item_weights() {
    let x = graph();
    let ease = fit_ease(&x, 1.).unwrap();
    let rp = fit_rp3beta(&x, 1.).unwrap();
    assert!((ease.weights()[1] - 0.4).abs() < 1e-12);
    assert!((ease.weights()[4] - 0.5).abs() < 1e-12);
    assert_eq!(rp.weights()[1], 0.25);
    assert_eq!(rp.weights()[4], 0.25);
    for m in [ease, rp] {
        let ranked = m.recommend(&[0, 0], 10).unwrap();
        assert_eq!(ranked.0, [1, 2, 3]);
        assert_eq!(
            m.recommend_batch(&[0, 1, 1], &[0], 10).unwrap(),
            [ranked, m.recommend(&[], 10).unwrap()]
        );
        assert_eq!(m.recommend(&[], usize::MAX).unwrap().0, [0, 1, 2, 3]);
        assert!(m.recommend(&[4], 1).is_err());
        assert!(m.recommend_batch(&[0, 2], &[0], 2).is_err());
    }
}

#[test]
fn reject_bad_inputs() {
    for (ptr, ids, data) in [
        (vec![0, 2], vec![1], vec![1.]),
        (vec![0, 2, 1], vec![1], vec![1.]),
        (vec![0, 1], vec![2], vec![1.]),
        (vec![0, 1], vec![0], vec![f64::NAN]),
        (vec![0, 2], vec![1, 1], vec![1., 2.]),
        (vec![0, 2], vec![1, 0], vec![1., 2.]),
    ] {
        assert!(Csr::new(2, ptr, ids, data).is_err());
    }
    let x = graph();
    assert!(fit_als(
        &x,
        AlsOptions {
            factors: usize::MAX,
            ..Default::default()
        }
    )
    .is_err());
    assert!(fit_als(
        &x,
        AlsOptions {
            cg_steps: Some(0),
            ..Default::default()
        }
    )
    .is_err());
    assert!(fit_bpr(
        &x,
        BprOptions {
            learning_rate: f64::NAN,
            ..Default::default()
        }
    )
    .is_err());
    assert!(fit_ease(&x, 0.).is_err());
    assert!(fit_rp3beta(&x, -1.).is_err());
    let signed = Csr::new(1, vec![0, 1], vec![0], vec![-1.]).unwrap();
    assert!(fit_als(&signed, Default::default()).is_ok());
    assert!(fit_bpr(&signed, Default::default()).is_err());
    assert!(fit_ease(&signed, 1.).is_err());
    assert!(fit_rp3beta(&signed, 0.).is_err());
}

#[test]
fn ease_matches_leave_one_column_out_ridge() {
    use nalgebra::DMatrix;
    for n in [1, 63, 64, 65, 129, 277] {
        let mut ptr = vec![0];
        let mut ids = Vec::new();
        let mut design = DMatrix::zeros(45, n);
        for u in 0..45 {
            for j in 0..n {
                if (u * 17 + j * 19 + u * j) % 29 < 6 && j + 1 < n || j == 0 {
                    ids.push(j);
                    design[(u, j)] = 1.;
                }
            }
            ptr.push(ids.len());
        }
        let count = ids.len();
        let x = Csr::new(n, ptr, ids, vec![1.; count]).unwrap();
        let model = fit_ease(&x, 0.75).unwrap();
        if n == 1 {
            assert_eq!(model.weights(), [0.]);
            continue;
        }
        for j in [0, n / 2, n - 1] {
            let target = design.column(j);
            let others = design.clone().remove_column(j);
            let normal = others.transpose() * &others + DMatrix::identity(n - 1, n - 1) * 0.75;
            let rhs = others.transpose() * target;
            let expected = normal.lu().solve(&rhs).unwrap();
            for i in 0..n {
                let v = if i == j {
                    0.
                } else {
                    expected[i - usize::from(i > j)]
                };
                assert!(
                    (model.weights()[i * n + j] - v).abs() < 1e-11,
                    "{n} {i} {j}"
                );
            }
        }
    }
}

#[test]
fn als_one_step_and_bpr_gradient() {
    use nalgebra::DMatrix;
    let x = Csr::new(2, vec![0, 1], vec![0], vec![2.]).unwrap();
    let als = train_als(&x, DMatrix::from_vec(1, 2, vec![1., 2.]), 1., 1, None, None).unwrap();
    let user = 2. / 7.;
    assert!((als.users()[0][0] - user).abs() < 1e-14);
    assert!((als.items()[0][0] - 2. * user / (2. * user * user + 1.)).abs() < 1e-14);
    assert_eq!(als.items()[1][0], 0.);
    let mut trainer = BprTrainer::new(
        vec![0, 1, 2].into(),
        vec![0, 1].into(),
        DMatrix::from_vec(2, 2, vec![1., 1., 0., 1.]),
        DMatrix::from_vec(2, 2, vec![1., 0., 0., 1.]),
        0.2,
        0.,
        true,
    )
    .unwrap();
    trainer.step(&[0, 1]).unwrap();
    let b = trainer.finish().unwrap();
    assert_eq!(b.users()[0], [1.1, 1.]);
    assert_eq!(b.items(), [vec![1.1, 0.1], vec![-0.1, 0.9]]);
}

#[test]
fn reject_wrong_user_bias() {
    use nalgebra::DMatrix;
    let trainer = BprTrainer::new(
        vec![0, 1, 2].into(),
        vec![0, 1].into(),
        DMatrix::from_vec(2, 2, vec![1., 1., 1., 0.]),
        DMatrix::zeros(2, 2),
        0.1,
        0.,
        true,
    );
    assert!(trainer.is_err());
}

#[test]
fn reject_invalid_inverse() {
    use std::cell::Cell;
    for (off, diag) in [(f64::NAN, 1.), (f64::INFINITY, 1.), (f64::MAX, 0.5)] {
        let mut values = [diag, 0., off, 1.];
        let cells = Cell::from_mut(values.as_mut_slice()).as_slice_of_cells();
        assert!(item::normalize_inverse(cells, 2).is_err());
    }
}
