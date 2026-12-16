Eigenvalues of every symmetric or Hermitian matrix slice of a stack.

`eigvalsh` solves the symmetric/Hermitian eigenproblem for every 2-D matrix slice
of `a` and returns only the eigenvalues. The matrix axes are the trailing two axes
under a [`RowMajor`] device and the leading two axes under a [`ColMajor`] device;
all remaining axes are batch axes, and each matrix slice is solved independently.
The eigenvalues are real and returned in ascending order with their multiplicities.

- **Standard problem** (`eigvalsh(a)` or `eigvalsh((a, uplo))`): the eigenvalues of
  `A v = λ v`, where `A` is real symmetric or complex Hermitian.
- **Generalized problem** (`eigvalsh((a, b))`, `eigvalsh((a, b, uplo))` or
  `eigvalsh((a, b, uplo, eig_type))`): the eigenvalues of a pencil with a
  symmetric/Hermitian positive-definite `B` sharing the matrix shape and device of
  `A`; `eig_type` selects the pencil:
  - `1` (default): `A v = λ B v`.
  - `2`: `A B v = λ v`.
  - `3`: `B A v = λ v`.
  Batch dimensions of `a` and `b` broadcast against each other.

Only the triangle selected by `uplo` is read from `a` and `b`; the other triangle
is ignored. When `uplo` is omitted, the device default order selects the triangle:
[`Lower`] under [`RowMajor`] and [`Upper`] under [`ColMajor`].

No eigenvectors are returned. Most routes request eigenvalues only; the current
KML 2-D route computes and discards the eigenvectors. A read-only input (`&a` or
`a.view()`) is left untouched and the eigenvalues are freshly allocated.
On the CPU BLAS, CUDA and HIP devices, a mutable or owned `a` (for example
`a.view_mut()`, or `a` passed by value) may be overwritten as scratch and must be
treated as destroyed after the call. The generalized tuple forms are read-only and
are not available on the Faer device; the Faer device implements the standard
problem only (`eigvalsh` accepts an owned tensor there but does not modify it, and
does not accept a mutable view).

`EighArgs` / [`EighArgs_`] is a strictly 2-D builder for the CPU BLAS, CUDA and HIP
devices (not the Faer device); see [`EighArgs_`] for its fields and contracts. On
`DeviceKML`, the standard and generalized tuple forms support only 2-D inputs;
stacked standard and generalized inputs are refused.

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
| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard 2-D and stacked | implemented | runtime-CI |
| [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas) | standard 2-D/stacked, generalized 2-D/stacked, and builder (KML stacked forms excluded) | implemented | runtime-CI |
| [CUDA](https://restgroup.github.io/rstsr/docs/reference/device-support/cuda) | standard 2-D/stacked, generalized 2-D/stacked, and builder | conditional | runtime-manual |
| [HIP](https://restgroup.github.io/rstsr/docs/reference/device-support/hip) | standard 2-D/stacked, generalized 2-D/stacked, and builder | conditional | runtime-manual |

- Faer implements eigvalsh standard 2-D and stacked only; those standard forms accept read-only/owned inputs and do not accept mutable views; generalized 2-D/stacked and the builder are not implemented. Verification is runtime-CI.
- CPU BLAS: runtime-CI covers OpenBLAS (all forms) and Accelerate (non-builder forms); MKL, BLIS, AOCL, KML, and Accelerate builders are compile-only; no successful builder solve. KML lacks stacked eigvalsh forms (not implemented, route none, not verified; InvalidLayout); KML 2-D tuple forms discard eigenvectors and the KML builder requires caller-set eigvals_only = true; wrong or omitted values are InvalidValue. Details: [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas).
- CUDA (cuSOLVER) and HIP (hipSOLVER) require the matching runtime; builders are 2-D with drivers evd/gvd only, and generalized forms use the typed sygvd path where the generic Xsygvd route is unavailable (HIP also accepts Effective compute policy only). Verification is runtime-manual on one named host and configuration; host-CI-only and compile-only CI are not runtime evidence.
- DeviceCudaPinned (alias DeviceHipPinned in the HIP prelude) is the pinned transfer endpoint, not a compute device: eigvalsh is not applicable (route none, verification not verified), never not implemented.
<!-- END GENERATED: device-support -->

# Overloads Table

## Standard problem

- `eigvalsh(a) -> Tensor<T::Real, B, D::SmallerOne>`; `a` is `&TensorAny<R, T, B, D>` or `TensorView<'_, T, B, D>`, and omitted `uplo` follows the device order. On the CPU BLAS, CUDA and HIP devices, `a` may also be `TensorMut<'_, T, B, D>` or `Tensor<T, B, D>`, used as scratch and possibly overwritten. On Faer, an owned `Tensor<T, B, D>` is accepted without modification.
- `eigvalsh((a, uplo)) -> Tensor<T::Real, B, D::SmallerOne>`; same input kinds as above, with an explicit [`Lower`]/[`Upper`] triangle.
- `eigvalsh((a, None))` / `eigvalsh((a, Some(uplo))) -> Tensor<...>`; Faer only, where `a` is `&TensorAny`, `TensorView` or `Tensor` and `None` resolves by the device order.

## Generalized problem

- `eigvalsh((a, b)) -> Tensor<T::Real, B, D::SmallerOne>`; `eig_type = 1`, omitted `uplo` follows the device order.
- `eigvalsh((a, b, uplo)) -> Tensor<...>`; `eig_type = 1`, explicit triangle.
- `eigvalsh((a, b, uplo, eig_type)) -> Tensor<...>`; explicit triangle and pencil type `1`, `2` or `3`.

All three forms take read-only inputs (`&TensorAny` or `TensorView`, in any
combination) and return freshly allocated eigenvalues. They are available on the
CPU BLAS devices, CUDA and HIP; the Faer device implements the standard problem
only, so generalized eigenvalues on Faer must be computed with [`eigh`]. Batch
dimensions of `a` and `b` broadcast against each other. On `DeviceKML` these
generalized forms accept 2-D operands only.

## Builder (2-D only)

- `eigvalsh(args) -> Tensor<T::Real, B, Ix1>`; `args` is `EighArgs<'a, 'b, B, T>` (unbuilt, built on call) or `EighArgs_<'a, 'b, B, T>` (built). Available on the CPU BLAS, CUDA and HIP devices. Requires `eigvals_only = true`; `a` is a borrowed `Ix2` view or mutable view and `b`, when present, is a borrowed or mutable `Ix2` view; a mutable `b` may be overwritten with its Cholesky factor; subset options are refused at execution.

# Parameters

- `a`: the real symmetric or complex Hermitian input matrix stack. Accepted as
  `&TensorAny<R, T, B, D>` or `TensorView<'_, T, B, D>` (`&a` or `a.view()`); on the
  CPU BLAS, CUDA and HIP devices also as a mutable `TensorMut<'_, T, B, D>` or
  owned `Tensor<T, B, D>`, which may be overwritten as scratch. On Faer the
  standard forms accept an owned `Tensor` as well (without modifying it). For the
  generalized problem, `a` is read-only. Its two matrix axes must be square; the
  matrix axes are the trailing two under [`RowMajor`] and the leading two under
  [`ColMajor`], with the remaining axes forming the batch. Only the `uplo`
  triangle is read. With the builder, `a` must be a borrowed 2-D view (`Ix2`), not
  a stack and not an owned tensor.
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
  and HIP devices only. `eigvals_only` must be `true`; subset options are accepted
  by the builder and refused at execution with `UnImplemented`; `driver` selects
  the solver (see [`EighArgs_`]).

# Returns

A freshly allocated real tensor (`T::Real`) of eigenvalues in ascending order, each
repeated according to its multiplicity. Under [`RowMajor`] its shape is
`(batch..., M)`; under [`ColMajor`] it is `(M, batch...)`, where `M` is the matrix
size and the batch is the broadcast batch shape. The builder form returns a
length-`M` `Ix1` tensor, `Tensor<T::Real, B, Ix1>`.

The input's ownership affects only whether it may be used as scratch: a read-only
input stays untouched, while a mutable or owned input on the CPU BLAS, CUDA and HIP
devices may be overwritten and must not be relied on afterwards. On Faer an owned
input is not modified, and a mutable view is not accepted.

# Examples

## Standard problem

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

// Device-order default triangle (Lower under RowMajor).
let w = rt::linalg::eigvalsh(a.view());
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(w.shape(), &[2]);
# let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

// An explicit triangle overrides the default.
let w_upper = rt::linalg::eigvalsh((a.view(), Upper));
println!("{w_upper}");
// [ 1 3]
# assert_eq!(format!("{w_upper}"), "[ 1 3]");
# assert_eq!(w_upper.shape(), &[2]);
# assert!(rt::allclose(&w_upper, &expected_w, Some(1e-10)));

// A stack of two matrices: the trailing batch axis leads to w of shape [2, 2].
let stack = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &device));
let w_stack = rt::linalg::eigvalsh(stack.view());
println!("{w_stack}");
// [[ 1 3]
//  [ 2 4]]
# assert_eq!(format!("{w_stack}"), "[[ 1 3]\n [ 2 4]]");
# assert_eq!(w_stack.shape(), &[2, 2]);
# let expected_stack = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
# assert_eq!(expected_stack.shape(), &[2, 2]);
# assert!(rt::allclose(&w_stack, &expected_stack, Some(1e-10)));
# for k in 0..2 {
#     let a_k = stack.i(k).into_dim::<Ix2>();
#     let w_k = w_stack.i(k);
#     assert_eq!(w_k.shape(), &[2]);
#     // Each eigenvalue satisfies the 2x2 characteristic residual.
#     let a00 = a_k.i((0, 0)).to_scalar();
#     let a01 = a_k.i((0, 1)).to_scalar();
#     let a10 = a_k.i((1, 0)).to_scalar();
#     let a11 = a_k.i((1, 1)).to_scalar();
#     for j in 0..2 {
#         let lambda = w_k.i(j).to_scalar();
#         let residual = (a00 - lambda) * (a11 - lambda) - a01 * a10;
#         assert!(residual.abs() < 1e-10, "characteristic residual: {residual}");
#     }
# }
```

## Generalized problem (CPU BLAS)

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
// B = 4I has the exact Cholesky factor 2I, so the spectra display exactly.
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

// Default generalized problem: A v = λ B v (eig_type = 1, device-order triangle).
let w = rt::linalg::eigvalsh((a.view(), b.view()));
println!("{w}");
// [ 0.25 0.75]
# assert_eq!(format!("{w}"), "[ 0.25 0.75]");
# assert_eq!(w.shape(), &[2]);
# let expected_w = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

// Explicit triangle and pencil type 2: A B v = λ v.
let w2 = rt::linalg::eigvalsh((a.view(), b.view(), Lower, 2));
println!("{w2}");
// [ 4 12]
# assert_eq!(format!("{w2}"), "[ 4 12]");
# assert_eq!(w2.shape(), &[2]);
# let expected_w2 = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
# assert_eq!(expected_w2.shape(), &[2]);
# assert!(rt::allclose(&w2, &expected_w2, Some(1e-10)));
```

## Builder form (strictly 2-D, CPU BLAS)

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

// Standard problem: eigvalsh requires eigvals_only = true.
let args = rt::linalg::EighArgs::default().a(a.view()).uplo(Upper).eigvals_only(true).build().unwrap();
let w = rt::linalg::eigvalsh(args);
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");
# assert_eq!(w.shape(), &[2]);
# let expected_w = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device));
# assert_eq!(expected_w.shape(), &[2]);
# assert!(rt::allclose(&w, &expected_w, Some(1e-10)));

// Generalized problem with an explicit triangle and pencil type.
let args = rt::linalg::EighArgs::default()
    .a(a.view())
    .b(b.view())
    .uplo(Lower)
    .eig_type(2)
    .eigvals_only(true)
    .build()
    .unwrap();
let w2 = rt::linalg::eigvalsh(args);
println!("{w2}");
// [ 4 12]
# assert_eq!(format!("{w2}"), "[ 4 12]");
# assert_eq!(w2.shape(), &[2]);
# let expected_w2 = rt::asarray((vec![4.0_f64, 12.0], [2].c(), &device));
# assert_eq!(expected_w2.shape(), &[2]);
# assert!(rt::allclose(&w2, &expected_w2, Some(1e-10)));
```

## Fallible form and builder error contract

```rust
# use rstsr::prelude::*;
# use rstsr_core::prelude_dev::RSTSRError;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
# let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
// The fallible form returns Result instead of panicking.
let w = rt::linalg::eigvalsh_f(a.view()).unwrap();
println!("{w}");
// [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");

// A non-square input is refused with InvalidLayout.
let bad = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
let err = rt::linalg::eigvalsh_f(bad.view()).err().expect("non-square input must be refused");
assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)));

let a2 = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
// The builder accepts a subset, but eigvalsh refuses it at execution.
let args = rt::linalg::EighArgs::default()
    .a(a2.view())
    .uplo(Upper)
    .eigvals_only(true)
    .subset_by_value((-1.0, 1.0))
    .build()
    .unwrap();
let err = rt::linalg::eigvalsh_f(args).err().expect("a subset must be refused");
assert!(matches!(err.inner, RSTSRError::UnImplemented(_)));

// eigvalsh requires eigvals_only = true.
let args = rt::linalg::EighArgs::default().a(a2.view()).uplo(Upper).build().unwrap();
let err = rt::linalg::eigvalsh_f(args).err().expect("eigvals_only = false must be refused");
assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
```

# Overload List

- `eigvalsh(a)` — standard problem, read-only `a` (`&a` or `a.view()`); omitted
  `uplo` follows the device order ([`Lower`] under [`RowMajor`], [`Upper`] under
  [`ColMajor`]). On the CPU BLAS, CUDA and HIP devices, `a` may also be a mutable
  view (`a.view_mut()`) or an owned tensor, which may be overwritten as scratch.
- `eigvalsh((a, uplo))` — standard problem with an explicit [`Lower`]/[`Upper`]
  triangle; accepts the same read-only and (on CPU BLAS, CUDA and HIP) mutable or
  owned input kinds.
- `eigvalsh((a, None))` / `eigvalsh((a, Some(uplo)))` — Faer standard problem with
  an optional triangle slot; `a` may be `&a`, `a.view()` or an owned tensor.
- `eigvalsh((a, b))` — generalized problem, `eig_type = 1`, omitted `uplo`
  follows the device order; `a` and `b` are read-only (`&a` or `a.view()`);
  supported on the CPU BLAS devices, CUDA and HIP (not Faer).
- `eigvalsh((a, b, uplo))` — generalized problem with an explicit triangle,
  `eig_type = 1`.
- `eigvalsh((a, b, uplo, eig_type))` — generalized problem with explicit triangle
  and pencil type `1`, `2` or `3`.
- `eigvalsh(a)` / `eigvalsh((a, uplo))` with a mutable or owned standard input on
  the CPU BLAS, CUDA and HIP devices — the input may be used and destroyed as
  scratch; no eigenvectors are written back.
- `eigvalsh(args)` — 2-D builder form on the CPU BLAS, CUDA and HIP devices, where
  `args` is `EighArgs` (unbuilt, built on call) or `EighArgs_` (built); see
  [`EighArgs_`]. Requires `eigvals_only = true` and 2-D operands; subset options
  are refused at execution.
- Stacked inputs: every tuple form accepts stacks; the builder is strictly 2-D,
  and `DeviceKML` refuses stacked standard and generalized inputs.

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
# let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &row));
# let stack = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0], [2, 2, 2].c(), &row));
// Standard, read-only: default triangle, explicit triangle, Faer's Option slot.
let w = rt::linalg::eigvalsh(a.view());
# assert_eq!(format!("{w}"), "[ 1 3]");
let w = rt::linalg::eigvalsh((a.view(), Upper));
# assert_eq!(format!("{w}"), "[ 1 3]");
let w = rt::linalg::eigvalsh((a.view(), None)); // [ 1 3]
# assert_eq!(format!("{w}"), "[ 1 3]");

// Stacked input.
let w = rt::linalg::eigvalsh(stack.view());
# assert_eq!(format!("{w}"), "[[ 1 3]\n [ 2 4]]");

// Omitted UPLO follows the device order: Lower under RowMajor, Upper under ColMajor.
# let a_row = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &row));
# let a_col = rt::asarray((vec![2.0_f64, 1.0, 4.0, 2.0], [2, 2].c(), &col));
# let w_row = rt::linalg::eigvalsh(a_row.view());
# let w_col = rt::linalg::eigvalsh(a_col.view());
# assert_eq!(format!("{w_row}"), "[ -2 6]");
# assert_eq!(format!("{w_col}"), "[ 1 3]");

// CPU BLAS: generalized forms, mutable/owned scratch inputs, and the builder.
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
# let a_orig = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
# let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
// Generalized: default, explicit triangle, and explicit pencil type.
let w = rt::linalg::eigvalsh((a_orig.view(), b.view()));
# assert_eq!(format!("{w}"), "[ 0.25 0.75]");
let w = rt::linalg::eigvalsh((a_orig.view(), b.view(), Lower, 2));
# assert_eq!(format!("{w}"), "[ 4 12]");

// Mutable and owned standard inputs may be overwritten as scratch.
# let mut a_mut = a_orig.clone();
# let w_mut = rt::linalg::eigvalsh(a_mut.view_mut());
# assert_eq!(format!("{w_mut}"), "[ 1 3]");
# let a_owned = a_orig.clone();
# let w_owned = rt::linalg::eigvalsh(a_owned);
# assert_eq!(format!("{w_owned}"), "[ 1 3]");

// Builder: built EighArgs_, direct unbuilt EighArgs, and a generalized builder.
# let a_b = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
# let b_b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let args = rt::linalg::EighArgs::default().a(a_b.view()).uplo(Upper).eigvals_only(true).build().unwrap();
let w = rt::linalg::eigvalsh(args);
# assert_eq!(format!("{w}"), "[ 1 3]");
let w = rt::linalg::eigvalsh(
    rt::linalg::EighArgs::default().a(a_b.view()).uplo(Upper).eigvals_only(true),
);
# assert_eq!(format!("{w}"), "[ 1 3]");
let args = rt::linalg::EighArgs::default()
    .a(a_b.view())
    .b(b_b.view())
    .uplo(Lower)
    .eig_type(2)
    .eigvals_only(true)
    .build()
    .unwrap();
let w = rt::linalg::eigvalsh(args);
# assert_eq!(format!("{w}"), "[ 4 12]");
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
# assert_eq!(format!("{w_row}"), "[ -2 6]");
# assert_eq!(format!("{w_col}"), "[ 1 3]");
# assert_eq!(w_row.shape(), &[2]);
# assert_eq!(w_col.shape(), &[2]);
# let expected_row = rt::asarray((vec![-2.0_f64, 6.0], [2].c(), &device_row));
# let expected_col = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &device_col));
# assert_eq!(expected_row.shape(), &[2]);
# assert_eq!(expected_col.shape(), &[2]);
# assert!(rt::allclose(&w_row, &expected_row, Some(1e-10)));
# assert!(rt::allclose(&w_col, &expected_col, Some(1e-10)));

// Explicit UPLO overrides the device default in both directions.
let w_explicit_upper = rt::linalg::eigvalsh((a_row.view(), Upper));
let w_explicit_lower = rt::linalg::eigvalsh((a_col.view(), Lower));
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

- Array-API: `eigvalsh(x, /)` ([`eigvalsh`](https://data-apis.org/array-api/2024.12/extensions/generated/array_api.linalg.eigvalsh.html)). The standard problem corresponds; RSTSR adds the generalized forms, the explicit `FlagUpLo` slot, mutable/owned scratch inputs, and the 2-D builder. The Array API has no `UPLO` argument and leaves the eigenvalue order unspecified, while RSTSR accepts `uplo` and returns ascending eigenvalues.
- NumPy: `eigvalsh(a, UPLO='L')` ([`numpy.linalg.eigvalsh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html)). Both solve the standard problem for a stack of matrices; NumPy fixes `UPLO='L'`, while RSTSR's omitted `uplo` follows the device default order ([`Lower`] under [`RowMajor`], [`Upper`] under [`ColMajor`]); an explicit [`Lower`]/[`Upper`] matches `'L'`/`'U'`. NumPy has no generalized form.
- SciPy: `eigvalsh(a, b=None, *, lower=True, overwrite_a=False, overwrite_b=False, type=1, check_finite=True, subset_by_index=None, subset_by_value=None, driver=None)` ([`scipy.linalg.eigvalsh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvalsh.html)). RSTSR's generalized forms, `eig_type` (`1`, `2`, `3`) and `Lower`/`Upper` correspond to SciPy's `b`, `type` and `lower`; SciPy's default `lower=True` matches RSTSR's [`RowMajor`] default, but under a [`ColMajor`] device the omitted `uplo` defaults to [`Upper`]. Ownership replaces `overwrite_a`/`overwrite_b`: a mutable or owned `a` may be used as scratch on the CPU BLAS, CUDA and HIP devices, while read-only inputs stay untouched; a mutable builder `b` (on those devices) may be used as scratch. On the CPU BLAS devices, RSTSR's default driver is `evd` (`gvd` generalized) and accepts `ev`/`evd` (`gv`/`gvd` generalized); CUDA/HIP builders accept only `evd`/`gvd`; SciPy's `evr`, `evx` and `gvx` drivers are not implemented, and `subset_by_index`/`subset_by_value` are accepted by [`EighArgs`] but refused with `UnImplemented` by every current driver. `check_finite` has no RSTSR counterpart. RSTSR's Faer device does not implement generalized `eigvalsh`; use [`eigh`] there and read `.eigenvalues`.
- RSTSR: `rt::linalg::eigvalsh(args)` with the overload forms above; [`EighArgs`] / [`EighArgs_`] provide the 2-D form. Under [`RowMajor`] the two matrix axes are the trailing axes (as in NumPy, SciPy and the Array API); under [`ColMajor`] they are the leading axes.

# Panics

The panicking form calls [`eigvalsh_f`] and panics on the first error. It panics when:

- `a` or `b` has fewer than two dimensions (`ndim < 2`), which is reported as `InvalidLayout`.
- `a` is not square, `a` and `b` do not have the same matrix shape, or their batch shapes cannot be broadcast.
- `a` and `b` are on different devices.
- A generalized `eig_type` is not `1`, `2` or `3`.
- On `DeviceKML`, a stacked standard or generalized input is given (that implementation supports only 2-D inputs).
- A builder argument sets `eigvals_only = false`, sets `subset_by_index` or `subset_by_value`, names a driver unsupported by the current device, or omits the required `a` field (the unbuilt [`EighArgs`] is built on call; `.build()` reports the missing field instead).
- The eigensolver fails, for example because `b` is not positive definite or the iteration does not converge. On Faer and the CPU BLAS devices the solver error is returned from [`eigvalsh_f`] and the panicking form panics; on CUDA and HIP the default failed-slice policy NaN-fills the affected output slice and records the failure, and raising the error instead requires the device's `linalg_check_info` flag.

For a fallible version, use [`eigvalsh_f`].

# See also

## Similar function from other crates/libraries

- Array-API: [`linalg.eigvalsh`](https://data-apis.org/array-api/2024.12/extensions/generated/array_api.linalg.eigvalsh.html)
- NumPy: [`numpy.linalg.eigvalsh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html)
- SciPy: [`scipy.linalg.eigvalsh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvalsh.html)

## Related functions in RSTSR

- [`eigh`] / [`eigh_f`]: eigenvalues and eigenvectors; supports the generalized forms on Faer as well.
- [`eigvals`]: eigenvalues of a general (non-Hermitian) eigenproblem.
- [`EighResult`]: the return type of [`eigh`], with `eigenvalues` and `eigenvectors` fields.
- [`EighArgs`] / [`EighArgs_`]: the 2-D builder forms on the CPU BLAS, CUDA and HIP devices.

## Variants of this function

- [`eigvalsh`] / [`eigvalsh_f`]: the panicking and fallible free functions.
- [`EigvalshAPI`]: the dispatch trait implemented by the argument forms.
- [`eigvalsh`] with [`EighArgs`] / [`EighArgs_`]: the 2-D builder argument form.
