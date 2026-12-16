//! Doc examples for the row/column-major default of the `uplo` argument.

use rstsr::prelude::*;

mod doc_eigh_uplo_order {
    use super::*;

    #[test]
    fn test_eigh_uplo_default_follows_device_order() {
        // ANCHOR: doc_eigh_uplo_order
        // The same row-major 2-D storage M = [[2, 1], [4, 2]]: Lower completes
        // it to [[2, 4], [4, 2]] and Upper to [[2, 1], [1, 2]].
        let mut device_row = DeviceFaer::default();
        device_row.set_default_order(RowMajor);
        let a_row = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &device_row));
        // RowMajor: omitted UPLO defaults to Lower.
        let (w_row, v_row) = rt::linalg::eigh(a_row.view()).into();

        let mut device_col = DeviceFaer::default();
        device_col.set_default_order(ColMajor);
        let a_col = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &device_col));
        // ColMajor: omitted UPLO defaults to Upper.
        let (w_col, v_col) = rt::linalg::eigh(a_col.view()).into();

        println!("{w_row}");
        // [ -2 6]
        println!("{w_col}");
        // [ 1 3]
        // ANCHOR_END: doc_eigh_uplo_order

        assert_eq!(format!("{w_row}"), "[ -2 6]");
        assert_eq!(format!("{w_col}"), "[ 1 3]");

        assert_eq!(w_row.shape(), &[2]);
        assert_eq!(v_row.shape(), &[2, 2]);
        assert_eq!(w_col.shape(), &[2]);
        assert_eq!(v_col.shape(), &[2, 2]);

        let expected_row = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_row));
        let expected_col = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_col));
        assert_eq!(expected_row.shape(), &[2]);
        assert_eq!(expected_col.shape(), &[2]);
        assert!(rt::allclose(&w_row, &expected_row, Some(1e-10)));
        assert!(rt::allclose(&w_col, &expected_col, Some(1e-10)));

        // Under RowMajor, omitted UPLO selects Lower: the lower triangle is read.
        let s_lower = rt::asarray((vec![2.0_f64, 4.0, 4.0, 2.0], [2, 2].c(), &device_row));
        let av_row = &s_lower % &v_row;
        let vd_row = &v_row % rt::diag(&w_row);
        assert_eq!(av_row.shape(), &[2, 2]);
        assert_eq!(vd_row.shape(), &[2, 2]);
        assert!(rt::allclose(&av_row, &vd_row, Some(1e-10)));
        let vtv_row = v_row.t() % &v_row;
        let eye_row = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device_row));
        assert_eq!(vtv_row.shape(), &[2, 2]);
        assert_eq!(eye_row.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv_row, &eye_row, Some(1e-10)));

        // Under ColMajor, omitted UPLO selects Upper: the upper triangle is read.
        let s_upper = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device_col));
        let av_col = &s_upper % &v_col;
        let vd_col = &v_col % rt::diag(&w_col);
        assert_eq!(av_col.shape(), &[2, 2]);
        assert_eq!(vd_col.shape(), &[2, 2]);
        assert!(rt::allclose(&av_col, &vd_col, Some(1e-10)));
        let vtv_col = v_col.t() % &v_col;
        let eye_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device_col));
        assert_eq!(vtv_col.shape(), &[2, 2]);
        assert_eq!(eye_col.shape(), &[2, 2]);
        assert!(rt::allclose(&vtv_col, &eye_col, Some(1e-10)));

        // Explicit UPLO overrides the device default in both directions.
        let (w_explicit_upper, _) = rt::linalg::eigh((a_row.view(), Upper)).into();
        let (w_explicit_lower, _) = rt::linalg::eigh((a_col.view(), Lower)).into();
        assert_eq!(w_explicit_upper.shape(), &[2]);
        assert_eq!(w_explicit_lower.shape(), &[2]);
        let expected_upper_row = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_row));
        let expected_lower_col = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_col));
        assert_eq!(expected_upper_row.shape(), &[2]);
        assert_eq!(expected_lower_col.shape(), &[2]);
        assert!(rt::allclose(&w_explicit_upper, &expected_upper_row, Some(1e-10)));
        assert!(rt::allclose(&w_explicit_lower, &expected_lower_col, Some(1e-10)));
    }

    #[test]
    fn test_eigh_uplo_default_matches_blas_order() {
        for order in [RowMajor, ColMajor] {
            let mut device = DeviceOpenBLAS::default();
            device.set_default_order(order);
            let a = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &device));
            let (w, _) = rt::linalg::eigh(a.view()).into();
            let expected = match order {
                RowMajor => vec![-2.0_f64, 6.0],
                ColMajor => vec![1.0_f64, 3.0],
            };
            let expected = rt::asarray((expected, [2].c(), &device));
            assert_eq!(w.shape(), &[2]);
            assert_eq!(expected.shape(), &[2]);
            assert!(rt::allclose(&w, &expected, Some(1e-10)));
        }
    }
}

mod doc_eigvalsh_uplo_order {
    use super::*;

    #[test]
    fn test_eigvalsh_uplo_default_follows_device_order() {
        // The same row-major 2-D storage M = [[2, 1], [4, 2]]: Lower completes
        // it to [[2, 4], [4, 2]] and Upper to [[2, 1], [1, 2]].
        let mut device_row = DeviceFaer::default();
        device_row.set_default_order(RowMajor);
        let a_row = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &device_row));
        // RowMajor: omitted UPLO defaults to Lower.
        let w_row = rt::linalg::eigvalsh(a_row.view());

        let mut device_col = DeviceFaer::default();
        device_col.set_default_order(ColMajor);
        let a_col = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &device_col));
        // ColMajor: omitted UPLO defaults to Upper.
        let w_col = rt::linalg::eigvalsh(a_col.view());

        println!("{w_row}");
        // [ -2 6]
        println!("{w_col}");
        // [ 1 3]
        assert_eq!(format!("{w_row}"), "[ -2 6]");
        assert_eq!(format!("{w_col}"), "[ 1 3]");

        assert_eq!(w_row.shape(), &[2]);
        assert_eq!(w_col.shape(), &[2]);
        let expected_row = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_row));
        let expected_col = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_col));
        assert_eq!(expected_row.shape(), &[2]);
        assert_eq!(expected_col.shape(), &[2]);
        assert!(rt::allclose(&w_row, &expected_row, Some(1e-10)));
        assert!(rt::allclose(&w_col, &expected_col, Some(1e-10)));

        // Explicit UPLO overrides the device default in both directions.
        let w_explicit_upper = rt::linalg::eigvalsh((a_row.view(), Upper));
        let w_explicit_lower = rt::linalg::eigvalsh((a_col.view(), Lower));
        assert_eq!(format!("{w_explicit_upper}"), "[ 1 3]");
        assert_eq!(format!("{w_explicit_lower}"), "[ -2 6]");
        assert_eq!(w_explicit_upper.shape(), &[2]);
        assert_eq!(w_explicit_lower.shape(), &[2]);
        let expected_upper_row = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_row));
        let expected_lower_col = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_col));
        assert_eq!(expected_upper_row.shape(), &[2]);
        assert_eq!(expected_lower_col.shape(), &[2]);
        assert!(rt::allclose(&w_explicit_upper, &expected_upper_row, Some(1e-10)));
        assert!(rt::allclose(&w_explicit_lower, &expected_lower_col, Some(1e-10)));
    }
}
