Eigenvalues and eigenvectors of every symmetric or Hermitian matrix slice of a stack.

`eigh` solves the symmetric/Hermitian eigenproblem for every 2-D matrix slice of
`a`. The matrix axes are the trailing two axes under a [`RowMajor`] device and the
leading two axes under a [`ColMajor`] device; all remaining axes are batch axes,
and each matrix slice is solved independently.

- **Standard problem** (`eigh(a)` or `eigh((a, uplo))`): `A v = λ v`. The
  eigenvalues `w` are real and returned in ascending order with their
  multiplicities; the eigenvectors are the columns of `V`, so `A V = V diag(w)`
  and `Vᴴ V = I`.
- **Generalized problem** (`eigh((a, b))`, `eigh((a, b, uplo))` or
  `eigh((a, b, uplo, eig_type))`): `B` is symmetric/Hermitian positive definite,
  `A` and `B` share the matrix shape and device, and `eig_type` selects the
  pencil:
  - `1` (default): `A v = λ B v`; the columns of `V` satisfy `Vᴴ B V = I`.
  - `2`: `A B v = λ v`; the columns of `V` satisfy `Vᴴ B V = I`.
  - `3`: `B A v = λ v`; the columns of `V` satisfy `Vᴴ B⁻¹ V = I`.
  Batch dimensions of `a` and `b` broadcast against each other.

Only the triangle selected by `uplo` is read from `a` and `b`; the other triangle
is ignored. When `uplo` is omitted, the device default order selects the triangle:
[`Lower`] under [`RowMajor`] and [`Upper`] under [`ColMajor`].

Ownership controls write-back. A read-only input (`&a` or `a.view()`) returns
freshly allocated eigenvalues and eigenvectors and leaves `a` untouched. On the
CPU BLAS, CUDA and HIP devices, a mutable or owned `a` (for example `a.view_mut()`,
or `a` passed by value) is overwritten in place with the eigenvectors, and the
returned eigenvectors borrow or own that same storage. The generalized tuple forms
are read-only and always return fresh tensors. On the Faer device the standard
forms accept an owned tensor but return fresh tensors, and a mutable view is not
accepted.

`EighArgs` / [`EighArgs_`] is a strictly 2-D builder for the CPU BLAS, CUDA and HIP
devices (not the Faer device); see [`EighArgs_`] for its fields and contracts.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.

</div>

Both the default triangle and the placement of the matrix axes follow the device
order, and outputs are allocated in that order. See
[order semantics](https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/order_semantics/index.html) for the two device default orders.

<!-- BEGIN GENERATED: device-support -->
# Device support

Availability and verification across all public device classes. Detailed forms and evidence: [Device support](https://restgroup.github.io/rstsr/docs/reference/device-support) and [capabilities.json](https://restgroup.github.io/rstsr/data/capabilities.json).

| Device | Available forms | Status | Verification |
| --- | --- | --- | --- |
| [Serial](https://restgroup.github.io/rstsr/docs/reference/device-support/serial) | none | not implemented | not verified |
| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard and generalized | implemented | runtime-CI |
| [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas) | standard, mutable, generalized, and builder | implemented | runtime-CI |
| [CUDA](https://restgroup.github.io/rstsr/docs/reference/device-support/cuda) | standard, mutable, generalized, and builder | conditional | runtime-manual |
| [HIP](https://restgroup.github.io/rstsr/docs/reference/device-support/hip) | standard, mutable, generalized, and builder | conditional | runtime-manual |

- Faer implements eigh standard and generalized only; the mutable standard form and builder are not implemented. Verification is runtime-CI.
- CPU BLAS: runtime-CI covers OpenBLAS (all forms) and Accelerate (non-builder forms); MKL, BLIS, AOCL, KML, and Accelerate builders are compile-only; no successful builder solve. Details: [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas).
- CUDA (cuSOLVER) and HIP (hipSOLVER) require the matching runtime; builders are 2-D with drivers evd/gvd only, and generalized forms use the typed sygvd path where the generic Xsygvd route is unavailable (HIP also accepts Effective compute policy only). Verification is runtime-manual on one named host and configuration; host-CI-only and compile-only CI are not runtime evidence.
- DeviceCudaPinned (alias DeviceHipPinned in the HIP prelude) is the pinned transfer endpoint, not a compute device: eigh is not applicable (route none, verification not verified), never not implemented.
<!-- END GENERATED: device-support -->

# Overloads Table

## Standard problem

- `eigh(a) -> EighResult<Tensor<T::Real, B, D::SmallerOne>, V>`; `a` is `&TensorAny<R, T, B, D>` or `TensorView<'_, T, B, D>`, omitted `uplo` follows the device order, and `V` is a fresh tensor. On the CPU BLAS, CUDA and HIP devices, `a` may also be `TensorMut<'_, T, B, D>` or `Tensor<T, B, D>`, in which case `V` is that mutable/owned input holding the eigenvectors on return.
- `eigh((a, uplo)) -> EighResult<Tensor<T::Real, B, D::SmallerOne>, V>`; same input kinds as above, with an explicit [`Lower`]/[`Upper`] triangle.
- `eigh((a, None))` / `eigh((a, Some(uplo))) -> EighResult<...>`; Faer only, where `a` is `&TensorAny`, `TensorView` or `Tensor` and `None` resolves by the device order.
- On Faer, `eigh(a)` and `eigh((a, uplo))` also accept an owned `Tensor`; the eigenvectors are freshly allocated.

## Generalized problem

- `eigh((a, b)) -> EighResult<Tensor<T::Real, B, D::SmallerOne>, Tensor<T, B, D>>`; `eig_type = 1`, omitted `uplo` follows the device order.
- `eigh((a, b, uplo)) -> EighResult<...>`; `eig_type = 1`, explicit triangle.
- `eigh((a, b, uplo, eig_type)) -> EighResult<...>`; explicit triangle and pencil type `1`, `2` or `3`.

All three forms take read-only inputs (`&TensorAny` or `TensorView`, in any
combination), return freshly allocated eigenvalues and eigenvectors, and are
available on Faer, the CPU BLAS devices, CUDA and HIP. Batch dimensions of `a` and
`b` broadcast against each other. On `DeviceFaer`, the generalized forms return
dynamically dimensioned (`IxD`) eigenvalues and eigenvectors, whereas the CPU
BLAS, CUDA and HIP outputs shown above preserve `D`.

## Builder (2-D only)

- `eigh(args) -> EighResult<Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>>`; `args` is `EighArgs<'a, 'b, B, T>` (unbuilt, built on call) or `EighArgs_<'a, 'b, B, T>` (built). Available on the CPU BLAS, CUDA and HIP devices. Requires `eigvals_only = false`; `a` is a borrowed `Ix2` view or mutable view and `b`, when present, is a borrowed or mutable `Ix2` view; a mutable `b` may be overwritten with its Cholesky factor; subset options are refused at execution.

# Parameters

- `a`: the real symmetric or complex Hermitian input matrix stack. Accepted as
  `&TensorAny<R, T, B, D>` or `TensorView<'_, T, B, D>` (`&a` or `a.view()`); for the
  standard problem on the CPU BLAS, CUDA and HIP devices also as a mutable
  `TensorMut<'_, T, B, D>` or an owned `Tensor<T, B, D>` (written back with the
  eigenvectors). On Faer the standard forms accept an owned `Tensor` as well, but
  return fresh tensors. For the generalized problem, `a` is read-only. Its two
  matrix axes must be square; the matrix axes are the trailing two under
  [`RowMajor`] and the leading two under [`ColMajor`], with the remaining axes
  forming the batch. Only the `uplo` triangle is read. With the builder, `a` must
  be a borrowed 2-D view (`Ix2`), not a stack and not an owned tensor.
- `b`: optional; for the generalized problem, a real symmetric or complex
  Hermitian positive-definite matrix with the same matrix shape and device as `a`.
  Only the `uplo` triangle is read. Its batch dimensions broadcast against `a`.
  Accepted as `&TensorAny` or `TensorView` in the tuple forms; for the builder, as
  a borrowed or mutable `Ix2` view on the CPU BLAS, CUDA and HIP devices; a
  mutable `b` may be overwritten with its Cholesky factor.
- `uplo`: the triangle to read, [`Lower`] or [`Upper`] ([`FlagUpLo`]). When
  omitted, it defaults from the device order: [`Lower`] under [`RowMajor`],
  [`Upper`] under [`ColMajor`]; an explicit value always overrides that default.
  The Faer standard forms also accept `Option<FlagUpLo>` in this slot, where
  `None` selects the device-order default. The other triangle of `a` and `b` is
  ignored.
- `eig_type`: the generalized pencil type, `1`, `2` or `3`, default `1`; see the
  equations above. It is used only with `b` and is refused when it is not `1`, `2`
  or `3`.
- `args`: the 2-D builder argument (an [`EighArgs_`] value, or the unbuilt
  [`EighArgs`] builder, which is built on call). Available on the CPU BLAS, CUDA
  and HIP devices only. `eigvals_only` must be `false`; subset options are
  accepted by the builder and refused at execution with `UnImplemented`; `driver`
  selects the solver (see [`EighArgs_`]).

# Returns

A [`EighResult`] with public fields `eigenvalues` and `eigenvectors`; `.into()`
converts it to the pair `(eigenvalues, eigenvectors)`.

- `eigenvalues`: real (`T::Real`), in ascending order, each repeated according to
  its multiplicity. Under [`RowMajor`] the shape is `(batch..., M)`; under
  [`ColMajor`] it is `(M, batch...)`, where `M` is the matrix size and the batch is
  the broadcast batch shape. The builder form returns a length-`M` `Ix1` tensor.
- `eigenvectors`: the corresponding eigenvectors in its columns; under
  [`RowMajor`] the shape is `(batch..., M, M)` and under [`ColMajor`] it is
  `(M, M, batch...)`. Column `j` belongs to `eigenvalues[..., j]` (the `j`-th entry
  along the eigenvalue axis). They are freshly allocated for read-only inputs, on
  Faer, and for every generalized form; for a mutable or owned standard `a` on the
  CPU BLAS, CUDA and HIP devices they are that input, overwritten in place. The
  builder form returns `TensorMutable<'a, T, B, Ix2>`: written back into a mutable
  `a`, or freshly owned for an immutable `a`.
- `EighResult` converts from `(W, V)` and to `(W, V)` with `.into()`. The builder
  form has output type
  `EighResult<Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>>`.

# Examples

## Standard problem

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

// Device-order default triangle (Lower under RowMajor).
let (w, v) = rt::linalg::eigh(a.view()).into();
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(w.shape(), &[2]);
# assert_eq!(v.shape(), &[2, 2]);
# let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
# let av = &a % &v;
# let vd = &v % rt::diag(&w);
# assert_eq!(av.shape(), &[2, 2]);
# assert_eq!(vd.shape(), &[2, 2]);
# assert!(rt::allclose(&av, &vd, Some(1e-10)));
# let vtv = v.t() % &v;
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert_eq!(vtv.shape(), &[2, 2]);
# assert_eq!(eye.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv, &eye, Some(1e-10)));

// An explicit triangle overrides the default.
let (w_upper, v_upper) = rt::linalg::eigh((a.view(), Upper)).into();
println!("{w_upper}");
// [ 1 3]
# assert_eq!(format!("{w_upper}"), "[ 1 3]");
# assert_eq!(w_upper.shape(), &[2]);
# assert_eq!(v_upper.shape(), &[2, 2]);
# let av_upper = &a % &v_upper;
# let vd_upper = &v_upper % rt::diag(&w_upper);
# assert_eq!(av_upper.shape(), &[2, 2]);
# assert_eq!(vd_upper.shape(), &[2, 2]);
# assert!(rt::allclose(&av_upper, &vd_upper, Some(1e-10)));
# let vtv_upper = v_upper.t() % &v_upper;
# assert_eq!(vtv_upper.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv_upper, &eye, Some(1e-10)));

// A stack of two matrices: the trailing batch axis leads to w of shape [2, 2].
let stack = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &device));
let (w_stack, v_stack) = rt::linalg::eigh(stack.view()).into();
println!("{w_stack}");
// [[ 1 3]
//  [ 2 4]]
# assert_eq!(format!("{w_stack}"), "[[ 1 3]\n [ 2 4]]");
# assert_eq!(w_stack.shape(), &[2, 2]);
# assert_eq!(v_stack.shape(), &[2, 2, 2]);
# let expected_stack = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
# assert_eq!(expected_stack.shape(), &[2, 2]);
# assert!(rt::allclose(&w_stack, &expected_stack, Some(1e-10)));
# for k in 0..2 {
#     let a_k = stack.i(k).into_dim::<Ix2>();
#     let w_k = w_stack.i(k);
#     let v_k = v_stack.i(k).into_dim::<Ix2>();
#     assert_eq!(w_k.shape(), &[2]);
#     assert_eq!(v_k.shape(), &[2, 2]);
#     let av_k = &a_k % &v_k;
#     let vd_k = &v_k % rt::diag(&w_k);
#     assert_eq!(av_k.shape(), &[2, 2]);
#     assert_eq!(vd_k.shape(), &[2, 2]);
#     assert!(rt::allclose(&av_k, &vd_k, Some(1e-10)));
#     let vtv_k = v_k.t() % &v_k;
#     assert_eq!(vtv_k.shape(), &[2, 2]);
#     assert!(rt::allclose(&vtv_k, &eye, Some(1e-10)));
# }
```

## Generalized problem

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
// B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

// Default generalized problem: A v = λ B v (eig_type = 1, device-order triangle).
let (w, v) = rt::linalg::eigh((a.view(), b.view())).into();
println!("{w}");
// [ 0.25 0.75]
# assert_eq!(format!("{w}"), "[ 0.25 0.75]");
# assert_eq!(w.shape(), &[2]);
# assert_eq!(v.shape(), &[2, 2]);
# let expected_w = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
# let av = &a % &v;
# let bv = &b % &v;
# let bvd = &bv % rt::diag(&w);
# assert_eq!(av.shape(), &[2, 2]);
# assert_eq!(bvd.shape(), &[2, 2]);
# assert!(rt::allclose(&av, &bvd, Some(1e-10)));
# let vtbv = v.t() % &bv;
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert_eq!(vtbv.shape(), &[2, 2]);
# assert_eq!(eye.shape(), &[2, 2]);
# assert!(rt::allclose(&vtbv, &eye, Some(1e-10)));

// Explicit triangle and pencil type 2: A B v = λ v.
let (w2, v2) = rt::linalg::eigh((a.view(), b.view(), Lower, 2)).into();
println!("{w2}");
// [ 4 12]
# assert_eq!(format!("{w2}"), "[ 4 12]");
# assert_eq!(w2.shape(), &[2]);
# assert_eq!(v2.shape(), &[2, 2]);
# let expected_w2 = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
# assert_eq!(expected_w2.shape(), &[2]);
# assert!(rt::allclose(&w2, &expected_w2, Some(1e-10)));
# let bv2 = &b % &v2;
# let abv2 = &a % &bv2;
# let vd2 = &v2 % rt::diag(&w2);
# assert_eq!(abv2.shape(), &[2, 2]);
# assert_eq!(vd2.shape(), &[2, 2]);
# assert!(rt::allclose(&abv2, &vd2, Some(1e-10)));
# let vtbv2 = v2.t() % &bv2;
# assert_eq!(vtbv2.shape(), &[2, 2]);
# assert!(rt::allclose(&vtbv2, &eye, Some(1e-10)));
```

## In-place write-back on the CPU BLAS devices

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a_orig = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let mut a = a_orig.clone();

// On the CPU BLAS devices, a mutable view: the eigenvectors are written back into `a`.
let (w, v) = rt::linalg::eigh((a.view_mut(), Upper)).into();
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(w.shape(), &[2]);
# assert_eq!(v.shape(), &[2, 2]);
drop(v); // releases the borrow of `a`; `a` now holds the eigenvectors
# let av = &a_orig % &a;
# let vd = &a % rt::diag(&w);
# assert_eq!(av.shape(), &[2, 2]);
# assert_eq!(vd.shape(), &[2, 2]);
# assert!(rt::allclose(&av, &vd, Some(1e-10)));
# let vtv = a.t() % &a;
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert_eq!(vtv.shape(), &[2, 2]);
# assert_eq!(eye.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv, &eye, Some(1e-10)));

// On the CPU BLAS devices, an owned input is consumed; its buffer becomes the eigenvectors.
let a_owned = a_orig.clone();
let (w_owned, v_owned) = rt::linalg::eigh((a_owned, Upper)).into();
println!("{w_owned}");
// [ 1 3]
# assert_eq!(format!("{w_owned}"), "[ 1 3]");
# assert_eq!(w_owned.shape(), &[2]);
# assert_eq!(v_owned.shape(), &[2, 2]);
# let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w_owned, &expected_w, Some(1e-10)));
# let av_owned = &a_orig % &v_owned;
# let vd_owned = &v_owned % rt::diag(&w_owned);
# assert_eq!(av_owned.shape(), &[2, 2]);
# assert_eq!(vd_owned.shape(), &[2, 2]);
# assert!(rt::allclose(&av_owned, &vd_owned, Some(1e-10)));
# let vtv_owned = v_owned.t() % &v_owned;
# assert_eq!(vtv_owned.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv_owned, &eye, Some(1e-10)));
```

## Builder form (strictly 2-D, CPU BLAS)

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

// Standard problem through the builder.
let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).build().unwrap();
let (w, v) = rt::linalg::eigh(args).into();
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(w.shape(), &[2]);
# let v_view = v.view();
# assert_eq!(v_view.shape(), &[2, 2]);
# let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));
# let av = &a % &v_view;
# let vd = &v_view % rt::diag(&w);
# assert_eq!(av.shape(), &[2, 2]);
# assert_eq!(vd.shape(), &[2, 2]);
# assert!(rt::allclose(&av, &vd, Some(1e-10)));
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# let vtv = v_view.t() % &v_view;
# assert_eq!(vtv.shape(), &[2, 2]);
# assert_eq!(eye.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv, &eye, Some(1e-10)));

// Generalized problem with an explicit triangle and pencil type.
let args = rt::linalg::EighArgs::default()
    .a(a.view())
    .b(b.view())
    .uplo(Lower)
    .eig_type(2)
    .build()
    .unwrap();
let (w2, v2) = rt::linalg::eigh(args).into();
println!("{w2}");
// [ 4 12]
# assert_eq!(format!("{w2}"), "[ 4 12]");
# assert_eq!(w2.shape(), &[2]);
# let v2_view = v2.view();
# assert_eq!(v2_view.shape(), &[2, 2]);
# let expected_w2 = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
# assert_eq!(expected_w2.shape(), &[2]);
# assert!(rt::allclose(&w2, &expected_w2, Some(1e-10)));
# let bv2 = &b % &v2_view;
# let abv2 = &a % &bv2;
# let vd2 = &v2_view % rt::diag(&w2);
# assert_eq!(abv2.shape(), &[2, 2]);
# assert_eq!(vd2.shape(), &[2, 2]);
# assert!(rt::allclose(&abv2, &vd2, Some(1e-10)));
# let vtbv2 = v2_view.t() % &bv2;
# assert_eq!(vtbv2.shape(), &[2, 2]);
# assert!(rt::allclose(&vtbv2, &eye, Some(1e-10)));
```

## Fallible form and builder error contract

```rust
# use rstsr::prelude::*;
# use rstsr_core::prelude_dev::RSTSRError;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
# let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
// The fallible form returns Result instead of panicking.
let (w, _) = rt::linalg::eigh_f(a.view()).unwrap().into();
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");

// A non-square input is refused with InvalidLayout.
let bad = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
let err = rt::linalg::eigh_f(bad.view()).err().expect("non-square input must be refused");
assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)));

let a2 = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
// The builder accepts a subset, but eigh refuses it at execution.
let args = rt::linalg::EighArgs::default().a(a2.view()).uplo(Upper).subset_by_index((0, 1)).build().unwrap();
let err = rt::linalg::eigh_f(args).err().expect("a subset must be refused");
assert!(matches!(err.inner, RSTSRError::UnImplemented(_)));

// eigh requires eigvals_only = false.
let args = rt::linalg::EighArgs::default().a(a2.view()).uplo(Upper).eigvals_only(true).build().unwrap();
let err = rt::linalg::eigh_f(args).err().expect("eigvals_only = true must be refused");
assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
```

# Overload List

- `eigh(a)` — standard problem, read-only `a` (`&a` or `a.view()`); omitted `uplo`
  follows the device order ([`Lower`] under [`RowMajor`], [`Upper`] under
  [`ColMajor`]). On the CPU BLAS, CUDA and HIP devices, `a` may also be a mutable
  view (`a.view_mut()`) or an owned tensor, which is written back with the
  eigenvectors.
- `eigh((a, uplo))` — standard problem with an explicit [`Lower`]/[`Upper`]
  triangle; accepts the same read-only and (on CPU BLAS, CUDA and HIP) mutable or
  owned input kinds.
- `eigh((a, None))` / `eigh((a, Some(uplo)))` — Faer standard problem with an
  optional triangle slot; `a` may be `&a`, `a.view()` or an owned tensor.
- `eigh((a, b))` — generalized problem, `eig_type = 1`, omitted `uplo` follows the
  device order; `a` and `b` are read-only (`&a` or `a.view()`); supported on Faer,
  the CPU BLAS devices, CUDA and HIP.
- `eigh((a, b, uplo))` — generalized problem with an explicit triangle,
  `eig_type = 1`.
- `eigh((a, b, uplo, eig_type))` — generalized problem with explicit triangle and
  pencil type `1`, `2` or `3`.
- `eigh(a)` / `eigh((a, uplo))` with an owned or mutable standard input on the CPU
  BLAS, CUDA and HIP devices — in-place write-back of the eigenvectors (the Faer
  device accepts an owned standard input but returns fresh tensors).
- `eigh(args)` — 2-D builder form on the CPU BLAS, CUDA and HIP devices, where
  `args` is `EighArgs` (unbuilt, built on call) or `EighArgs_` (built); see
  [`EighArgs_`]. Requires `eigvals_only = false` and 2-D operands; subset options
  are refused at execution.
- Stacked inputs: every tuple form accepts stacks; the builder is strictly 2-D.

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
# let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &row));
# let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &row));
# let stack = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &row));
// Standard, read-only: default triangle, explicit triangle, Faer's Option slot.
let (w, _) = rt::linalg::eigh(a.view()).into();
# assert_eq!(format!("{w}"), "[ 1 3]");
let (w, _) = rt::linalg::eigh((a.view(), Upper)).into();
# assert_eq!(format!("{w}"), "[ 1 3]");
let (w, _) = rt::linalg::eigh((a.view(), None)).into(); // [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");

// Stacked input.
let (w, _) = rt::linalg::eigh(stack.view()).into();
# assert_eq!(format!("{w}"), "[[ 1 3]\n [ 2 4]]");

// Omitted UPLO follows the device order: Lower under RowMajor, Upper under ColMajor.
# let a_row = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &row));
# let a_col = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &col));
# let (w_row, _) = rt::linalg::eigh(a_row.view()).into();
# let (w_col, _) = rt::linalg::eigh(a_col.view()).into();
# assert_eq!(format!("{w_row}"), "[ -2 6]");
# assert_eq!(format!("{w_col}"), "[ 1 3]");

// Generalized: default, explicit triangle, and explicit pencil type.
let (w, _) = rt::linalg::eigh((a.view(), b.view())).into();
# assert_eq!(format!("{w}"), "[ 0.25 0.75]");
let (w, _) = rt::linalg::eigh((a.view(), b.view(), Lower, 2)).into();
# assert_eq!(format!("{w}"), "[ 4 12]");

// CPU BLAS: mutable and owned standard inputs write the eigenvectors back.
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
# let a_orig = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
# let mut a_mut = a_orig.clone();
# let (w_mut, v_mut) = rt::linalg::eigh((a_mut.view_mut(), Upper)).into();
# assert_eq!(format!("{w_mut}"), "[ 1 3]");
# assert_eq!(v_mut.shape(), &[2, 2]);
# let a_owned = a_orig.clone();
# let (w_owned, v_owned) = rt::linalg::eigh((a_owned, Upper)).into();
# assert_eq!(format!("{w_owned}"), "[ 1 3]");
# assert_eq!(v_owned.shape(), &[2, 2]);

// Builder: built EighArgs_, direct unbuilt EighArgs, and a generalized builder.
# let a_b = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
# let b_b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let args = rt::linalg::EighArgs::default().a(a_b.view()).uplo(Upper).build().unwrap();
let (w, v) = rt::linalg::eigh(args).into();
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(v.view().shape(), &[2, 2]);
let (w, _) = rt::linalg::eigh(rt::linalg::EighArgs::default().a(a_b.view()).uplo(Upper)).into();
# assert_eq!(format!("{w}"), "[ 1 3]");
let args = rt::linalg::EighArgs::default().a(a_b.view()).b(b_b.view()).uplo(Lower).eig_type(2).build().unwrap();
let (w, v) = rt::linalg::eigh(args).into();
# assert_eq!(format!("{w}"), "[ 4 12]");
# assert_eq!(v.view().shape(), &[2, 2]);
```

# Elaborated examples

## Difference between [`RowMajor`] and [`ColMajor`]

```rust
# use rstsr::prelude::*;
// The same row-major 2-D storage M = [[2, 1], [4, 2]]:
// Lower completes it to [[2, 4], [4, 2]] and Upper to [[2, 1], [1, 2]].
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
# assert_eq!(format!("{w_row}"), "[ -2 6]");
# assert_eq!(format!("{w_col}"), "[ 1 3]");
# assert_eq!(w_row.shape(), &[2]);
# assert_eq!(v_row.shape(), &[2, 2]);
# assert_eq!(w_col.shape(), &[2]);
# assert_eq!(v_col.shape(), &[2, 2]);
# let expected_row = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_row));
# let expected_col = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_col));
# assert_eq!(expected_row.shape(), &[2]);
# assert_eq!(expected_col.shape(), &[2]);
# assert!(rt::allclose(&w_row, &expected_row, Some(1e-10)));
# assert!(rt::allclose(&w_col, &expected_col, Some(1e-10)));

// Under RowMajor, omitted UPLO selects Lower: the lower triangle is read.
# let s_lower = rt::asarray((vec![2.0_f64, 4.0, 4.0, 2.0], [2, 2].c(), &device_row));
# let av_row = &s_lower % &v_row;
# let vd_row = &v_row % rt::diag(&w_row);
# assert_eq!(av_row.shape(), &[2, 2]);
# assert_eq!(vd_row.shape(), &[2, 2]);
# assert!(rt::allclose(&av_row, &vd_row, Some(1e-10)));
# let vtv_row = v_row.t() % &v_row;
# let eye_row = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device_row));
# assert_eq!(vtv_row.shape(), &[2, 2]);
# assert_eq!(eye_row.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv_row, &eye_row, Some(1e-10)));

// Under ColMajor, omitted UPLO selects Upper: the upper triangle is read.
# let s_upper = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device_col));
# let av_col = &s_upper % &v_col;
# let vd_col = &v_col % rt::diag(&w_col);
# assert_eq!(av_col.shape(), &[2, 2]);
# assert_eq!(vd_col.shape(), &[2, 2]);
# assert!(rt::allclose(&av_col, &vd_col, Some(1e-10)));
# let vtv_col = v_col.t() % &v_col;
# let eye_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device_col));
# assert_eq!(vtv_col.shape(), &[2, 2]);
# assert_eq!(eye_col.shape(), &[2, 2]);
# assert!(rt::allclose(&vtv_col, &eye_col, Some(1e-10)));

// Explicit UPLO overrides the device default in both directions.
let (w_explicit_upper, _) = rt::linalg::eigh((a_row.view(), Upper)).into();
let (w_explicit_lower, _) = rt::linalg::eigh((a_col.view(), Lower)).into();
# assert_eq!(format!("{w_explicit_upper}"), "[ 1 3]");
# assert_eq!(format!("{w_explicit_lower}"), "[ -2 6]");
# assert_eq!(w_explicit_upper.shape(), &[2]);
# assert_eq!(w_explicit_lower.shape(), &[2]);
# let expected_upper_row = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_row));
# let expected_lower_col = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_col));
# assert!(rt::allclose(&w_explicit_upper, &expected_upper_row, Some(1e-10)));
# assert!(rt::allclose(&w_explicit_lower, &expected_lower_col, Some(1e-10)));
```

# Notes of API accordance

- Array-API: `eigh(x, /)` ([`eigh`](https://data-apis.org/array-api/2024.12/extensions/generated/array_api.linalg.eigh.html)). The standard problem corresponds; RSTSR adds the generalized forms, the explicit `FlagUpLo` slot, mutable/owned write-back, and the 2-D builder. The Array API has no `UPLO` argument and leaves the eigenvalue order unspecified, while RSTSR accepts `uplo` and returns ascending eigenvalues. The Array API returns a namedtuple with `eigenvalues` and `eigenvectors` fields; [`EighResult`] exposes the same names as public fields and converts to the tuple with `.into()`.
- NumPy: `eigh(a, UPLO='L')` ([`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html)). Both solve the standard problem for a stack of matrices; NumPy fixes `UPLO='L'`, while RSTSR's omitted `uplo` follows the device default order ([`Lower`] under [`RowMajor`], [`Upper`] under [`ColMajor`]); an explicit [`Lower`]/[`Upper`] matches `'L'`/`'U'`. NumPy has no generalized form.
- SciPy: `eigh(a, b=None, *, lower=True, eigvals_only=False, overwrite_a=False, overwrite_b=False, type=1, check_finite=True, subset_by_index=None, subset_by_value=None, driver=None)` ([`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)). RSTSR's generalized forms, `eig_type` (`1`, `2`, `3`) and `Lower`/`Upper` correspond to SciPy's `b`, `type` and `lower`; SciPy's default `lower=True` matches RSTSR's [`RowMajor`] default, but under a [`ColMajor`] device the omitted `uplo` defaults to [`Upper`]. Ownership replaces `overwrite_a`/`overwrite_b`: a mutable or owned `a` is written back on the CPU BLAS, CUDA and HIP devices, while read-only inputs stay untouched; the generalized tuple forms are read-only, and a mutable builder `b` (on those devices) may be used as scratch. On the CPU BLAS devices, RSTSR's default driver is `evd` (`gvd` generalized) and accepts `ev`/`evd` (`gv`/`gvd` generalized); CUDA/HIP builders accept only `evd`/`gvd`; SciPy's `evr`, `evx` and `gvx` drivers are not implemented, and `subset_by_index`/`subset_by_value` are accepted by [`EighArgs`] but refused with `UnImplemented` by every current driver. SciPy's `eigvals_only=True` corresponds to [`eigvalsh`], and `check_finite` has no RSTSR counterpart.
- RSTSR: `rt::linalg::eigh(args)` with the overload forms above; `.into()` yields `(eigenvalues, eigenvectors)`, and [`EighArgs`] / [`EighArgs_`] provide the 2-D form. Under [`RowMajor`] the two matrix axes are the trailing axes (as in NumPy, SciPy and the Array API); under [`ColMajor`] they are the leading axes.

# Panics

The panicking form calls [`eigh_f`] and panics on the first error. It panics when:

- `a` or `b` has fewer than two dimensions (`ndim < 2`), which is reported as `InvalidLayout`.
- `a` is not square, `a` and `b` do not have the same matrix shape, or their batch shapes cannot be broadcast.
- `a` and `b` are on different devices.
- A generalized `eig_type` is not `1`, `2` or `3`.
- A builder argument sets `eigvals_only = true`, sets `subset_by_index` or `subset_by_value`, names a driver unsupported by the current device, or omits the required `a` field (the unbuilt [`EighArgs`] is built on call; `.build()` reports the missing field instead).
- The eigensolver fails, for example because `b` is not positive definite or the iteration does not converge. On Faer and the CPU BLAS devices the solver error is returned from [`eigh_f`] and the panicking form panics; on CUDA and HIP the default failed-slice policy NaN-fills the affected output slice and records the failure, and raising the error instead requires the device's `linalg_check_info` flag.

For a fallible version, use [`eigh_f`].

# See also

## Similar function from other crates/libraries

- Array-API: [`linalg.eigh`](https://data-apis.org/array-api/2024.12/extensions/generated/array_api.linalg.eigh.html)
- NumPy: [`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html)
- SciPy: [`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)

## Related functions in RSTSR

- [`eigvalsh`] / [`eigvalsh_f`]: the eigenvalues only; the standard and generalized forms are the same except generalized `eigvalsh` is not implemented on Faer.
- [`eig`] / [`eigvals`]: general (non-Hermitian) eigenproblems.
- [`EighResult`]: the return type, with `eigenvalues` and `eigenvectors` fields.
- [`EighArgs`] / [`EighArgs_`]: the 2-D builder forms on the CPU BLAS, CUDA and HIP devices.

## Variants of this function

- [`eigh`] / [`eigh_f`]: the panicking and fallible free functions.
- [`EighAPI`]: the dispatch trait implemented by the argument forms.
- [`eigh`] with [`EighArgs`] / [`EighArgs_`]: the 2-D builder argument form.
