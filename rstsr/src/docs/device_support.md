# Device support

Feature-independent availability and verification summary for the RSTSR eigh and eigvalsh APIs: all five public device classes are listed regardless of the docs.rs feature set, with detailed forms and evidence linked below.

## [eigh](https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/prelude/linalg/fn.eigh.html#device-support)

| Device | Available forms | Status | Verification |
| --- | --- | --- | --- |
| [Serial](https://restgroup.github.io/rstsr/docs/reference/device-support/serial) | none | not implemented | not verified |
| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard and generalized | implemented | runtime-CI |
| [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas) | standard, mutable, generalized, and builder | implemented | runtime-CI |
| [CUDA](https://restgroup.github.io/rstsr/docs/reference/device-support/cuda) | standard, mutable, generalized, and builder | conditional | runtime-manual |
| [HIP](https://restgroup.github.io/rstsr/docs/reference/device-support/hip) | standard, mutable, generalized, and builder | conditional | runtime-manual |

## [eigvalsh](https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/prelude/linalg/fn.eigvalsh.html#device-support)

| Device | Available forms | Status | Verification |
| --- | --- | --- | --- |
| [Serial](https://restgroup.github.io/rstsr/docs/reference/device-support/serial) | none | not implemented | not verified |
| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard 2-D and stacked | implemented | runtime-CI |
| [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas) | standard 2-D/stacked, generalized 2-D/stacked, and builder (KML stacked forms excluded) | implemented | runtime-CI |
| [CUDA](https://restgroup.github.io/rstsr/docs/reference/device-support/cuda) | standard 2-D/stacked, generalized 2-D/stacked, and builder | conditional | runtime-manual |
| [HIP](https://restgroup.github.io/rstsr/docs/reference/device-support/hip) | standard 2-D/stacked, generalized 2-D/stacked, and builder | conditional | runtime-manual |

- Faer implements eigh standard and generalized, and eigvalsh standard 2-D and stacked only; eigvalsh standard forms accept read-only/owned inputs and do not accept mutable views. eigh mutable, eigvalsh generalized 2-D/stacked, and both builders are not implemented. Verification is runtime-CI.
- CPU BLAS: runtime-CI covers OpenBLAS (all forms) and Accelerate non-builder forms; MKL, BLIS, AOCL, KML, and Accelerate builders are compile-only; no successful builder solve. KML implements all eigh forms; lacks stacked eigvalsh forms (not implemented, route none, not verified; InvalidLayout); KML 2-D tuple forms discard eigenvectors; KML builder requires caller-set eigvals_only = true; wrong/omitted values are InvalidValue. See [CPU BLAS](https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas).
- CUDA (cuSOLVER) and HIP (hipSOLVER) require the matching runtime; builders are 2-D with drivers evd/gvd only, and generalized forms use the typed sygvd path where the generic Xsygvd route is unavailable (HIP also accepts Effective compute policy only). Verification is runtime-manual on one named host and configuration; host-CI-only and compile-only CI are not runtime evidence.
- DeviceCudaPinned (alias DeviceHipPinned in the HIP prelude) is the pinned transfer endpoint, not a compute device: eigh and eigvalsh are not applicable (route none, verification not verified), never not implemented.

Details: [Device support](https://restgroup.github.io/rstsr/docs/reference/device-support); machine-readable facts: [capabilities.json](https://restgroup.github.io/rstsr/data/capabilities.json).
