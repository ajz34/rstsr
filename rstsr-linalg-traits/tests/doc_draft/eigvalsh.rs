//! Doc examples for the `eigvalsh` family.

use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

mod doc_eigvalsh {
    use super::*;

    #[test]
    fn test_eigvalsh_standard() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let w = rt::linalg::eigvalsh(a.view());
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_standard_option_uplo() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);

        // Faer's Option<FlagUpLo> slot: None follows the device-order default.
        let w_none = rt::linalg::eigvalsh((a.view(), None));
        println!("{w_none}");
        // [ 1 3]
        assert_eq!(format!("{w_none}"), "[ 1 3]");
        assert_eq!(w_none.shape(), &[2]);
        assert!(rt::allclose(&w_none, &expected_w, Some(1e-10)));

        // Some(uplo) selects an explicit triangle.
        let w_upper = rt::linalg::eigvalsh((a.view(), Some(Upper)));
        println!("{w_upper}");
        // [ 1 3]
        assert_eq!(format!("{w_upper}"), "[ 1 3]");
        assert_eq!(w_upper.shape(), &[2]);
        assert!(rt::allclose(&w_upper, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_blas_mutable_and_owned_scratch() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a_orig = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);

        // A mutable view is used as scratch and must be treated as destroyed afterwards.
        let mut a_mut = a_orig.clone();
        let w_mut = rt::linalg::eigvalsh(a_mut.view_mut());
        println!("{w_mut}");
        // [ 1 3]
        assert_eq!(format!("{w_mut}"), "[ 1 3]");
        assert_eq!(w_mut.shape(), &[2]);
        assert!(rt::allclose(&w_mut, &expected_w, Some(1e-10)));

        // An owned input is consumed and may be overwritten as scratch.
        let a_owned = a_orig.clone();
        let w_owned = rt::linalg::eigvalsh(a_owned);
        println!("{w_owned}");
        // [ 1 3]
        assert_eq!(format!("{w_owned}"), "[ 1 3]");
        assert_eq!(w_owned.shape(), &[2]);
        assert!(rt::allclose(&w_owned, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_stacked_standard() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // RowMajor: the batch axis leads, so w is [2, 2].
        // Stack of two symmetric 2x2 matrices: eigenvalues [1, 3] and [2, 4].
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &device));

        let w = rt::linalg::eigvalsh(a.view());
        println!("{w}");
        // [[ 1 3]
        //  [ 2 4]]
        assert_eq!(format!("{w}"), "[[ 1 3]\n [ 2 4]]");

        assert_eq!(w.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
        assert_eq!(expected_w.shape(), &[2, 2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        for k in 0..2 {
            let a_k = a.i(k).into_dim::<Ix2>();
            let w_k = w.i(k);
            assert_eq!(w_k.shape(), &[2]);
            // Each eigenvalue satisfies the 2x2 characteristic residual.
            let a00 = a_k.i((0, 0)).to_scalar();
            let a01 = a_k.i((0, 1)).to_scalar();
            let a10 = a_k.i((1, 0)).to_scalar();
            let a11 = a_k.i((1, 1)).to_scalar();
            for j in 0..2 {
                let lambda = w_k.i(j).to_scalar();
                let residual = (a00 - lambda) * (a11 - lambda) - a01 * a10;
                assert!(residual.abs() < 1e-10, "characteristic residual: {residual}");
            }
        }
    }

    #[test]
    fn test_eigvalsh_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let w = rt::linalg::eigvalsh((a.view(), b.view()));
        println!("{w}");
        // [ 0.25 0.75]
        assert_eq!(format!("{w}"), "[ 0.25 0.75]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // Explicit triangle with eig_type = 1: A v = λ B v.
        let w_upper = rt::linalg::eigvalsh((a.view(), b.view(), Upper));
        println!("{w_upper}");
        // [ 0.25 0.75]
        assert_eq!(format!("{w_upper}"), "[ 0.25 0.75]");
        assert_eq!(w_upper.shape(), &[2]);
        let expected_upper = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
        assert_eq!(expected_upper.shape(), &[2]);
        assert!(rt::allclose(&w_upper, &expected_upper, Some(1e-10)));

        let w2 = rt::linalg::eigvalsh((a.view(), b.view(), Lower, 2));
        println!("{w2}");
        // [ 4 12]
        assert_eq!(format!("{w2}"), "[ 4 12]");
        assert_eq!(w2.shape(), &[2]);
        let expected_w2 = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w2.shape(), &[2]);
        assert!(rt::allclose(&w2, &expected_w2, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_f() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let w = rt::linalg::eigvalsh_f(a.view()).unwrap();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let bad = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let result = rt::linalg::eigvalsh_f(bad.view());
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)));
        }
    }
}
