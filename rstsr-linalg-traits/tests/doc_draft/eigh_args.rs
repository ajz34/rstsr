//! Doc examples for the `EighArgs` builder with `eigh` and `eigvalsh` (BLAS).
//! Builder inputs are statically 2-D views; `eigh` returns eigenvectors as `TensorMutable`.

use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

mod doc_eigh_args {
    use super::*;

    #[test]
    fn test_eigh_builder_standard() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).build().unwrap();
        let (w, v) = rt::linalg::eigh(args).into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let v_view = v.view();
        assert_eq!(v_view.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let av = &a % &v_view;
        let vd = &v_view % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let vtv = v_view.t() % &v_view;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_builder_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).b(b.view()).uplo(Lower).eig_type(2).build().unwrap();
        let (w, v) = rt::linalg::eigh(args).into();
        println!("{w}");
        // [ 4 12]
        assert_eq!(format!("{w}"), "[ 4 12]");

        assert_eq!(w.shape(), &[2]);
        let v_view = v.view();
        assert_eq!(v_view.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // itype = 2: A B V = V diag(w), with B-orthonormal eigenvectors
        let bv = &b % &v_view;
        let abv = &a % &bv;
        let vd = &v_view % rt::diag(&w);
        assert_eq!(abv.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&abv, &vd, Some(1e-10)));

        let vtbv = v_view.t() % &bv;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtbv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_builder_mutable_b_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // Non-scalar SPD B = [[2, 3], [3, 5]] and symmetric A = [[6, -4], [-4, 3]]:
        // itype = 2 has eigenvalues [1, 2] with A B V = V diag(w), V^H B V = I.
        let a = rt::asarray((vec![6.0_f64, -4.0, -4.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut b = rt::asarray((vec![2.0_f64, 3.0, 3.0, 5.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b_orig = b.clone();
        let expected_b = rt::asarray((vec![2.0_f64, 3.0, 3.0, 5.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).b(b.view_mut()).uplo(Lower).eig_type(2).build().unwrap();
        let (w, v) = rt::linalg::eigh(args).into();

        assert_eq!(w.shape(), &[2]);
        let v_view = v.view();
        assert_eq!(v_view.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // The mutable Ix2 b is accepted and overwritten by the generalized route.
        // Only assert that it changed; its triangular factor layout is backend-defined.
        assert_eq!(b.shape(), &[2, 2]);
        assert!(!rt::allclose(&b_orig, &b, Some(1e-10)));
        assert!(rt::allclose(&b_orig, &expected_b, Some(1e-10)));

        // Residual and normalization use the untouched original b copy.
        let bv = &b_orig % &v_view;
        let abv = &a % &bv;
        let vd = &v_view % rt::diag(&w);
        assert_eq!(abv.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&abv, &vd, Some(1e-10)));

        let vtbv = v_view.t() % &bv;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtbv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_builder_standard() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).eigvals_only(true).build().unwrap();
        let w = rt::linalg::eigvalsh(args);
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_builder_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default()
            .a(a.view())
            .b(b.view())
            .uplo(Lower)
            .eig_type(2)
            .eigvals_only(true)
            .build()
            .unwrap();
        let w = rt::linalg::eigvalsh(args);
        println!("{w}");
        // [ 4 12]
        assert_eq!(format!("{w}"), "[ 4 12]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_builder_mutable_b_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![6.0_f64, -4.0, -4.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut b = rt::asarray((vec![2.0_f64, 3.0, 3.0, 5.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b_orig = b.clone();
        let expected_b = rt::asarray((vec![2.0_f64, 3.0, 3.0, 5.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default()
            .a(a.view())
            .b(b.view_mut())
            .uplo(Lower)
            .eig_type(2)
            .eigvals_only(true)
            .build()
            .unwrap();
        let w = rt::linalg::eigvalsh(args);

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // The mutable Ix2 b is accepted and overwritten by the generalized route.
        // Only assert that it changed; its triangular factor layout is backend-defined.
        assert_eq!(b.shape(), &[2, 2]);
        assert!(!rt::allclose(&b_orig, &b, Some(1e-10)));
        assert!(rt::allclose(&b_orig, &expected_b, Some(1e-10)));
    }

    #[test]
    fn test_eigh_unbuilt_builder_standard() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // The unbuilt EighArgs builder is accepted directly and built on call.
        let (w, v) = rt::linalg::eigh(rt::linalg::EighArgs::default().a(a.view()).uplo(Upper)).into();
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let v_view = v.view();
        assert_eq!(v_view.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        let av = &a % &v_view;
        let vd = &v_view % rt::diag(&w);
        assert_eq!(av.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&av, &vd, Some(1e-10)));

        let vtv = v_view.t() % &v_view;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigh_unbuilt_builder_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).b(b.view()).uplo(Lower).eig_type(2);
        let (w, v) = rt::linalg::eigh(args).into();
        println!("{w}");
        // [ 4 12]
        assert_eq!(format!("{w}"), "[ 4 12]");

        assert_eq!(w.shape(), &[2]);
        let v_view = v.view();
        assert_eq!(v_view.shape(), &[2, 2]);
        let expected_w = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

        // itype = 2: A B V = V diag(w), with B-orthonormal eigenvectors
        let bv = &b % &v_view;
        let abv = &a % &bv;
        let vd = &v_view % rt::diag(&w);
        assert_eq!(abv.shape(), &[2, 2]);
        assert_eq!(vd.shape(), &[2, 2]);
        assert!(rt::allclose(&abv, &vd, Some(1e-10)));

        let vtbv = v_view.t() % &bv;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_eq!(vtbv.shape(), &[2, 2]);
        assert_eq!(eye.shape(), &[2, 2]);
        assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_unbuilt_builder_standard() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // The unbuilt EighArgs builder is accepted directly and built on call.
        let w = rt::linalg::eigvalsh(rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).eigvals_only(true));
        println!("{w}");
        // [ 1 3]
        assert_eq!(format!("{w}"), "[ 1 3]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigvalsh_unbuilt_builder_generalized() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        // B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        let args = rt::linalg::EighArgs::default().a(a.view()).b(b.view()).uplo(Lower).eig_type(2).eigvals_only(true);
        let w = rt::linalg::eigvalsh(args);
        println!("{w}");
        // [ 4 12]
        assert_eq!(format!("{w}"), "[ 4 12]");

        assert_eq!(w.shape(), &[2]);
        let expected_w = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
        assert_eq!(expected_w.shape(), &[2]);
        assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
    }

    #[test]
    fn test_eigh_args_error_contract() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // The builder accepts a subset; eigh refuses it at execution time.
        let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).subset_by_index((0, 1)).build().unwrap();
        let result = rt::linalg::eigh_f(args);
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::UnImplemented(_)));
        }

        // eigvalsh shares the same subset refusal.
        let args = rt::linalg::EighArgs::default()
            .a(a.view())
            .uplo(Upper)
            .eigvals_only(true)
            .subset_by_value((-1.0, 1.0))
            .build()
            .unwrap();
        let result = rt::linalg::eigvalsh_f(args);
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::UnImplemented(_)));
        }

        // eigh requires eigvals_only = false.
        let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).eigvals_only(true).build().unwrap();
        let result = rt::linalg::eigh_f(args);
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
        }

        // eigvalsh requires eigvals_only = true.
        let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).build().unwrap();
        let result = rt::linalg::eigvalsh_f(args);
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
        }
    }
}
