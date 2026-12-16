//! Doc examples for the `eigh` family (standard and generalized forms).

use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

mod doc_eigh {
    use super::*;

    #[test]
    fn test_eigh_standard_default() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh(a.view()).into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let av = &a % &v;
        let vd = &v % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let vtv = v.t() % &v;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_standard_upper() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh((a.view(), Upper)).into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let av = &a % &v;
        let vd = &v % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let vtv = v.t() % &v;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_standard_option_uplo() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert_eq!(eye.shape(), &[2, 2]);

        // Faer's Option<FlagUpLo> slot: None follows the device-order default.
        let (w_none, v_none) = rt::linalg::eigh((a.view(), None)).into();
        println!("{w_none}");
        // [ 1 3]
        assert_eq!(format!("{w_none}"), "[ 1 3]");
        assert_eq!(w_none.shape(), &[2]);
        assert_eq!(v_none.shape(), &[2, 2]);
        assert!(rt::allclose(&w_none, &expected_w, Some(1e-10)));
        let av_none = &a % &v_none;
        let vd_none = &v_none % rt::diag(&w_none);
        assert_eq!(av_none.shape(), &[2, 2]);
        assert_eq!(vd_none.shape(), &[2, 2]);
        assert!(rt::allclose(&av_none, &vd_none, Some(1e-10)));
        let vtv_none = v_none.t() % &v_none;
        assert_eq!(vtv_none.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv_none, &eye, Some(1e-10)));

        // Some(uplo) selects an explicit triangle.
        let (w_upper, v_upper) = rt::linalg::eigh((a.view(), Some(Upper))).into();
        println!("{w_upper}");
        // [ 1 3]
        assert_eq!(format!("{w_upper}"), "[ 1 3]");
        assert_eq!(w_upper.shape(), &[2]);
        assert_eq!(v_upper.shape(), &[2, 2]);
        assert!(rt::allclose(&w_upper, &expected_w, Some(1e-10)));
        let av_upper = &a % &v_upper;
        let vd_upper = &v_upper % rt::diag(&w_upper);
        assert_eq!(av_upper.shape(), &[2, 2]);
        assert_eq!(vd_upper.shape(), &[2, 2]);
        assert!(rt::allclose(&av_upper, &vd_upper, Some(1e-10)));
        let vtv_upper = v_upper.t() % &v_upper;
        assert_eq!(vtv_upper.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv_upper, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_stacked_standard() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // RowMajor: the batch axis leads, so w is [2, 2] and v is [2, 2, 2].
        // Stack of two symmetric 2x2 matrices: eigenvalues [1, 3] and [2, 4].
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh(a.view()).into();
        println!("{w}");
        // [[ 1 3]
        //  [ 2 4]]
        assert_eq!(format!("{w}"), "[[ 1 3]\n [ 2 4]]");

        assert_eq!(w.shape(), &[2, 2]);
        assert_eq!(v.shape(), &[2, 2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
        assert_eq!(expected_w.shape(), &[2, 2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(eye.shape(), &[2, 2]);
        for k in 0..2 {
            let a_k = a.i(k).into_dim::<Ix2>();
            let w_k = w.i(k);
            let v_k = v.i(k).into_dim::<Ix2>();
            assert_eq!(w_k.shape(), &[2]);
            assert_eq!(v_k.shape(), &[2, 2]);

            let av = &a_k % &v_k;
            let vd = &v_k % rt::diag(&w_k);
            assert_eq!(av.shape(), &[2, 2]);
            assert_eq!(vd.shape(), &[2, 2]);
            assert!(rt::allclose(&av, &vd, Some(1e-10)));

            let vtv = v_k.t() % &v_k;
            assert_eq!(vtv.shape(), &[2, 2]);
            assert!(rt::allclose(&vtv, &eye, Some(1e-10)));
        }
    }

    #[test]
    fn test_eigh_generalized_default() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh((a.view(), b.view())).into();
        println!("{w}");
        // [ 0.25 0.75]
        assert_eq!(format!("{w}"), "[ 0.25 0.75]");

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // A V = B V diag(w), with B-orthonormal eigenvectors
        let av = &a % &v;
        let bv = &b % &v;
        let bvd = &bv % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(bvd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &bvd, Some(1e-10)));

        let vtbv = v.t() % &bv;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtbv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));

        // Explicit triangle with eig_type = 1: A v = λ B v.
        let (w_upper, v_upper) = rt::linalg::eigh((a.view(), b.view(), Upper)).into();
        println!("{w_upper}");
        // [ 0.25 0.75]
        assert_eq!(format!("{w_upper}"), "[ 0.25 0.75]");

        assert_eq!(w_upper.shape(), &[2]);
        assert_eq!(v_upper.shape(), &[2, 2]);
        let expected_upper = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
        assert_eq!(expected_upper.shape(), &[2]);
        assert!(rt::allclose(&w_upper, &expected_upper, Some(1e-10)));

        let av_upper = &a % &v_upper;
        let bv_upper = &b % &v_upper;
        let bvd_upper = &bv_upper % rt::diag(&w_upper);
        assert_eq!(av_upper.shape(), &[2, 2]);
        assert_eq!(bvd_upper.shape(), &[2, 2]);
        assert!(rt::allclose(&av_upper, &bvd_upper, Some(1e-10)));

        let vtbv_upper = v_upper.t() % &bv_upper;
        assert_eq!(vtbv_upper.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv_upper, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_generalized_lower_itype2() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh((a.view(), b.view(), Lower, 2)).into();
        println!("{w}");
        // [ 4 12]
        assert_eq!(format!("{w}"), "[ 4 12]");

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // itype = 2: A B V = V diag(w), with B-orthonormal eigenvectors
        let bv = &b % &v;
        let abv = &a % &bv;
        let vd = &v % rt::diag(&w);
        assert_eq!(abv.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&abv, &vd, Some(1e-10)));

        let vtbv = v.t() % &bv;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtbv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_generalized_itype3_nonscalar_b() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // Small integer symmetric matrices with non-scalar SPD B:
        // B = [[2, 3], [3, 5]] = L L^T with L = [[1, 1], [1, 2]], B^{-1} = [[5, -3], [-3, 2]].
        let a = rt::asarray((vec![6.0_f64, -4.0, -4.0, 3.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![2.0_f64, 3.0, 3.0, 5.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh((a.view(), b.view(), Lower, 3)).into();

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // itype = 3: B A V = V diag(w), with V^H B^{-1} V = I.
        let ba = &b % &a;
        let bav = &ba % &v;
        let vd = &v % rt::diag(&w);
        assert_eq!(bav.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&bav, &vd, Some(1e-10)));

        let b_inv = rt::asarray((vec![5.0_f64, -3.0, -3.0, 2.0], [2, 2].c(), &device));
        let binv_v = &b_inv % &v;
        let vt_binv_v = v.t() % &binv_v;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(binv_v.shape(), &[2, 2]);
        assert_eq!(vt_binv_v.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vt_binv_v, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_f() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let (w, v) = rt::linalg::eigh_f(a.view()).unwrap().into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let av = &a % &v;
        let vd = &v % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let bad = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let result = rt::linalg::eigh_f(bad.view());
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)));
        }
    }
}

mod doc_eigh_overwrite {
    use super::*;

    #[test]
    fn test_eigh_blas_mutable_overwrite() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a_orig = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let mut a = a_orig.clone();

        let (w, v) = rt::linalg::eigh((a.view_mut(), Upper)).into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");
        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        drop(v);

        // On BLAS devices, `a` is overwritten in place with the eigenvectors.
        let av = &a_orig % &a;
        let vd = &a % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let vtv = a.t() % &a;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv, &eye, Some(1e-10)));

        // On BLAS devices, an owned input's buffer becomes the eigenvectors.
        let a_owned = a_orig.clone();
        let (w_owned, v_owned) = rt::linalg::eigh((a_owned, Upper)).into();
        println!("{w_owned}");
        // [ 1 3]
        assert_eq!(format!("{w_owned}"), "[ 1 3]");
        assert_eq!(w_owned.shape(), &[2]);
        assert_eq!(v_owned.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w_owned, &expected_w, Some(1e-10)));
        let av_owned = &a_orig % &v_owned;
        let vd_owned = &v_owned % rt::diag(&w_owned);
        assert_eq!(av_owned.shape(), &[2, 2]);
        assert_eq!(vd_owned.shape(), &[2, 2]);
        assert!(rt::allclose(&av_owned, &vd_owned, Some(1e-10)));
        let vtv_owned = v_owned.t() % &v_owned;
        assert_eq!(vtv_owned.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv_owned, &eye, Some(1e-10)));
    }
}
