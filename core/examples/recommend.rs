use ferrec::{fit_als, fit_bpr, fit_ease, fit_rp3beta, AlsOptions, BprOptions, Csr, Result};

fn main() -> Result<()> {
    let ptr = [0, 2, 4];
    let ids = [0, 1, 0, 2];
    let x = Csr::new(4, ptr.to_vec(), ids.to_vec(), vec![1.; 4])?;
    for (name, model) in [
        ("ALS", fit_als(&x, AlsOptions::default())?),
        ("BPR", fit_bpr(&x, BprOptions::default())?),
    ] {
        let first = model.recommend(0, &ids[..2], 2)?;
        let batch = model.recommend_batch(&[0, 1], &ptr, &ids, 2)?;
        assert_eq!(first, batch[0]);
        assert_eq!(batch.len(), 2);
        assert!(matches!(&first.0[..], [2, 3] | [3, 2]));
        println!("{name} {first:?}");
    }
    for (name, model) in [
        ("EASE", fit_ease(&x, 1.)?),
        ("RP3beta", fit_rp3beta(&x, 0.5)?),
    ] {
        let first = model.recommend(&ids[..2], 2)?;
        let batch = model.recommend_batch(&ptr, &ids, 2)?;
        assert_eq!(first, batch[0]);
        assert_eq!(batch.len(), 2);
        assert!(matches!(&first.0[..], [2, 3] | [3, 2]));
        println!("{name} {first:?}");
    }
    Ok(())
}
