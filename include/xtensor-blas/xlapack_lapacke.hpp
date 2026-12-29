/*****************************************************************************
 * Copyright (c) Wolf Vollprecht, Johan Mabille and Sylvain Corlay          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XTENSOR_BLAS_XLAPACK_LAPACKE_HPP
#define XTENSOR_BLAS_XLAPACK_LAPACKE_HPP

/***************************************************************************
 * LAPACKE backend for the cxxlapack interface.
 *
 * The vendored cxxlapack headers declare the raw Fortran LAPACK symbols
 * (dgetrf_, dgeev_, ...). Those declarations are only valid for one
 * specific Fortran toolchain ABI:
 *   - f2c-style builds return "int" from subroutines and pass no hidden
 *     character-length arguments,
 *   - gfortran/flang builds return "void" and append hidden length
 *     arguments for every character parameter.
 * Calling the raw symbols with declarations that do not match the library
 * is undefined behaviour on native targets, and a hard link error on wasm
 * (which type-checks imports at instantiation time).
 *
 * This header provides an alternative implementation of the cxxlapack
 * functions used by xtensor-blas, forwarding to the LAPACKE C interface
 * instead of the raw Fortran symbols. LAPACKE signatures are stable C and
 * do not depend on the Fortran compiler ABI (no hidden arguments, info
 * returned by value), so this backend is insensitive to how the BLAS/LAPACK
 * library was built.
 *
 * It is selected by defining XTENSOR_BLAS_USE_LAPACKE before including
 * xtensor-blas/xlapack.hpp (see that header). The default backend is
 * unchanged.
 *
 * Requirements:
 *   - the BLAS/LAPACK library must export the LAPACKE symbols (OpenBLAS
 *     does when built with LAPACKE, which is the default),
 *   - LP64 integer interface by default (lapack_int == int); define
 *     XTBLAS_LAPACK_INT_TYPE to the library's integer type for ILP64
 *     builds, in which case blas_index_t must match.
 *
 * Use the LAPACKE work interfaces to preserve LAPACK workspace queries.
 ****************************************************************************/

#include <complex>

// ---------------------------------------------------------------------------
// LAPACKE C API declarations.
//
// Prefer the real <lapacke.h> when the BLAS/LAPACK provider installs it
// (e.g. the emscripten-forge openblas-dev package). LAPACK_COMPLEX_CPP makes
// lapack_complex_float/double alias std::complex, matching what xtensor
// passes; only pointers cross the library boundary, and std::complex is
// layout-compatible with the C99/struct representations the library itself
// was compiled with.
// Falls back to self-contained declarations (LP64 by default) when lapacke.h
// is not installed, following the pattern of the vendored
// xflens/cxxblas/drivers/cblas.h which declares the CBLAS API itself.
// ---------------------------------------------------------------------------

#if defined(__has_include)
#if __has_include(<lapacke.h>)
#ifndef LAPACK_COMPLEX_CPP
#define LAPACK_COMPLEX_CPP 1
#endif
#if __has_include(<lapacke_config.h>)
#include <lapacke_config.h>
#endif
#include <lapacke.h>
#define XTBLAS_HAVE_SYSTEM_LAPACKE 1
#endif
#endif

#ifndef XTBLAS_HAVE_SYSTEM_LAPACKE


#ifndef XTBLAS_LAPACK_INT_TYPE
#define XTBLAS_LAPACK_INT_TYPE int  // LP64
#endif

typedef XTBLAS_LAPACK_INT_TYPE lapack_int;

#ifndef LAPACK_ROW_MAJOR
#define LAPACK_ROW_MAJOR 101
#define LAPACK_COL_MAJOR 102
#endif

#ifdef __cplusplus
// Same convention as lapacke_config.h with LAPACK_COMPLEX_CPP.
typedef std::complex<float> lapack_complex_float;
typedef std::complex<double> lapack_complex_double;
#else
#include <complex.h>
typedef float _Complex lapack_complex_float;
typedef double _Complex lapack_complex_double;
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    //-- gesv ---------------------------------------------------------------------
    lapack_int LAPACKE_sgesv(
        int matrix_layout,
        lapack_int n,
        lapack_int nrhs,
        float* a,
        lapack_int lda,
        lapack_int* ipiv,
        float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_dgesv(
        int matrix_layout,
        lapack_int n,
        lapack_int nrhs,
        double* a,
        lapack_int lda,
        lapack_int* ipiv,
        double* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_cgesv(
        int matrix_layout,
        lapack_int n,
        lapack_int nrhs,
        lapack_complex_float* a,
        lapack_int lda,
        lapack_int* ipiv,
        lapack_complex_float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_zgesv(
        int matrix_layout,
        lapack_int n,
        lapack_int nrhs,
        lapack_complex_double* a,
        lapack_int lda,
        lapack_int* ipiv,
        lapack_complex_double* b,
        lapack_int ldb
    );

    //-- getrf --------------------------------------------------------------------
    lapack_int
    LAPACKE_sgetrf(int matrix_layout, lapack_int m, lapack_int n, float* a, lapack_int lda, lapack_int* ipiv);
    lapack_int
    LAPACKE_dgetrf(int matrix_layout, lapack_int m, lapack_int n, double* a, lapack_int lda, lapack_int* ipiv);
    lapack_int LAPACKE_cgetrf(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        lapack_int* ipiv
    );
    lapack_int LAPACKE_zgetrf(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        lapack_int* ipiv
    );

    //-- getri --------------------------------------------------------------------
    lapack_int LAPACKE_sgetri_work(
        int matrix_layout,
        lapack_int n,
        float* a,
        lapack_int lda,
        const lapack_int* ipiv,
        float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_dgetri_work(
        int matrix_layout,
        lapack_int n,
        double* a,
        lapack_int lda,
        const lapack_int* ipiv,
        double* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_cgetri_work(
        int matrix_layout,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        const lapack_int* ipiv,
        lapack_complex_float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_zgetri_work(
        int matrix_layout,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        const lapack_int* ipiv,
        lapack_complex_double* work,
        lapack_int lwork
    );

    //-- geqrf --------------------------------------------------------------------
    lapack_int LAPACKE_sgeqrf_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        float* a,
        lapack_int lda,
        float* tau,
        float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_dgeqrf_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        double* a,
        lapack_int lda,
        double* tau,
        double* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_cgeqrf_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        lapack_complex_float* tau,
        lapack_complex_float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_zgeqrf_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        lapack_complex_double* tau,
        lapack_complex_double* work,
        lapack_int lwork
    );

    //-- orgqr / ungqr ------------------------------------------------------------
    lapack_int LAPACKE_sorgqr_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int k,
        float* a,
        lapack_int lda,
        const float* tau,
        float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_dorgqr_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int k,
        double* a,
        lapack_int lda,
        const double* tau,
        double* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_cungqr_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int k,
        lapack_complex_float* a,
        lapack_int lda,
        const lapack_complex_float* tau,
        lapack_complex_float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_zungqr_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int k,
        lapack_complex_double* a,
        lapack_int lda,
        const lapack_complex_double* tau,
        lapack_complex_double* work,
        lapack_int lwork
    );

    //-- gesdd --------------------------------------------------------------------
    lapack_int LAPACKE_sgesdd_work(
        int matrix_layout,
        char jobz,
        lapack_int m,
        lapack_int n,
        float* a,
        lapack_int lda,
        float* s,
        float* u,
        lapack_int ldu,
        float* vt,
        lapack_int ldvt,
        float* work,
        lapack_int lwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_dgesdd_work(
        int matrix_layout,
        char jobz,
        lapack_int m,
        lapack_int n,
        double* a,
        lapack_int lda,
        double* s,
        double* u,
        lapack_int ldu,
        double* vt,
        lapack_int ldvt,
        double* work,
        lapack_int lwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_cgesdd_work(
        int matrix_layout,
        char jobz,
        lapack_int m,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        float* s,
        lapack_complex_float* u,
        lapack_int ldu,
        lapack_complex_float* vt,
        lapack_int ldvt,
        lapack_complex_float* work,
        lapack_int lwork,
        float* rwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_zgesdd_work(
        int matrix_layout,
        char jobz,
        lapack_int m,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        double* s,
        lapack_complex_double* u,
        lapack_int ldu,
        lapack_complex_double* vt,
        lapack_int ldvt,
        lapack_complex_double* work,
        lapack_int lwork,
        double* rwork,
        lapack_int* iwork
    );

    //-- geev ---------------------------------------------------------------------
    lapack_int LAPACKE_sgeev_work(
        int matrix_layout,
        char jobvl,
        char jobvr,
        lapack_int n,
        float* a,
        lapack_int lda,
        float* wr,
        float* wi,
        float* vl,
        lapack_int ldvl,
        float* vr,
        lapack_int ldvr,
        float* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_dgeev_work(
        int matrix_layout,
        char jobvl,
        char jobvr,
        lapack_int n,
        double* a,
        lapack_int lda,
        double* wr,
        double* wi,
        double* vl,
        lapack_int ldvl,
        double* vr,
        lapack_int ldvr,
        double* work,
        lapack_int lwork
    );
    lapack_int LAPACKE_cgeev_work(
        int matrix_layout,
        char jobvl,
        char jobvr,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        lapack_complex_float* w,
        lapack_complex_float* vl,
        lapack_int ldvl,
        lapack_complex_float* vr,
        lapack_int ldvr,
        lapack_complex_float* work,
        lapack_int lwork,
        float* rwork
    );
    lapack_int LAPACKE_zgeev_work(
        int matrix_layout,
        char jobvl,
        char jobvr,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        lapack_complex_double* w,
        lapack_complex_double* vl,
        lapack_int ldvl,
        lapack_complex_double* vr,
        lapack_int ldvr,
        lapack_complex_double* work,
        lapack_int lwork,
        double* rwork
    );

    //-- syevd / heevd ------------------------------------------------------------
    lapack_int LAPACKE_ssyevd_work(
        int matrix_layout,
        char jobz,
        char uplo,
        lapack_int n,
        float* a,
        lapack_int lda,
        float* w,
        float* work,
        lapack_int lwork,
        lapack_int* iwork,
        lapack_int liwork
    );
    lapack_int LAPACKE_dsyevd_work(
        int matrix_layout,
        char jobz,
        char uplo,
        lapack_int n,
        double* a,
        lapack_int lda,
        double* w,
        double* work,
        lapack_int lwork,
        lapack_int* iwork,
        lapack_int liwork
    );
    lapack_int LAPACKE_cheevd_work(
        int matrix_layout,
        char jobz,
        char uplo,
        lapack_int n,
        lapack_complex_float* a,
        lapack_int lda,
        float* w,
        lapack_complex_float* work,
        lapack_int lwork,
        float* rwork,
        lapack_int lrwork,
        lapack_int* iwork,
        lapack_int liwork
    );
    lapack_int LAPACKE_zheevd_work(
        int matrix_layout,
        char jobz,
        char uplo,
        lapack_int n,
        lapack_complex_double* a,
        lapack_int lda,
        double* w,
        lapack_complex_double* work,
        lapack_int lwork,
        double* rwork,
        lapack_int lrwork,
        lapack_int* iwork,
        lapack_int liwork
    );

    //-- sygvd --------------------------------------------------------------------
    lapack_int LAPACKE_ssygvd_work(
        int matrix_layout,
        lapack_int itype,
        char jobz,
        char uplo,
        lapack_int n,
        float* a,
        lapack_int lda,
        float* b,
        lapack_int ldb,
        float* w,
        float* work,
        lapack_int lwork,
        lapack_int* iwork,
        lapack_int liwork
    );
    lapack_int LAPACKE_dsygvd_work(
        int matrix_layout,
        lapack_int itype,
        char jobz,
        char uplo,
        lapack_int n,
        double* a,
        lapack_int lda,
        double* b,
        lapack_int ldb,
        double* w,
        double* work,
        lapack_int lwork,
        lapack_int* iwork,
        lapack_int liwork
    );

    //-- potrf / potrs ------------------------------------------------------------
    lapack_int LAPACKE_spotrf(int matrix_layout, char uplo, lapack_int n, float* a, lapack_int lda);
    lapack_int LAPACKE_dpotrf(int matrix_layout, char uplo, lapack_int n, double* a, lapack_int lda);
    lapack_int
    LAPACKE_cpotrf(int matrix_layout, char uplo, lapack_int n, lapack_complex_float* a, lapack_int lda);
    lapack_int
    LAPACKE_zpotrf(int matrix_layout, char uplo, lapack_int n, lapack_complex_double* a, lapack_int lda);
    lapack_int LAPACKE_spotrs(
        int matrix_layout,
        char uplo,
        lapack_int n,
        lapack_int nrhs,
        const float* a,
        lapack_int lda,
        float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_dpotrs(
        int matrix_layout,
        char uplo,
        lapack_int n,
        lapack_int nrhs,
        const double* a,
        lapack_int lda,
        double* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_cpotrs(
        int matrix_layout,
        char uplo,
        lapack_int n,
        lapack_int nrhs,
        const lapack_complex_float* a,
        lapack_int lda,
        lapack_complex_float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_zpotrs(
        int matrix_layout,
        char uplo,
        lapack_int n,
        lapack_int nrhs,
        const lapack_complex_double* a,
        lapack_int lda,
        lapack_complex_double* b,
        lapack_int ldb
    );

    //-- trtrs --------------------------------------------------------------------
    lapack_int LAPACKE_strtrs(
        int matrix_layout,
        char uplo,
        char trans,
        char diag,
        lapack_int n,
        lapack_int nrhs,
        const float* a,
        lapack_int lda,
        float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_dtrtrs(
        int matrix_layout,
        char uplo,
        char trans,
        char diag,
        lapack_int n,
        lapack_int nrhs,
        const double* a,
        lapack_int lda,
        double* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_ctrtrs(
        int matrix_layout,
        char uplo,
        char trans,
        char diag,
        lapack_int n,
        lapack_int nrhs,
        const lapack_complex_float* a,
        lapack_int lda,
        lapack_complex_float* b,
        lapack_int ldb
    );
    lapack_int LAPACKE_ztrtrs(
        int matrix_layout,
        char uplo,
        char trans,
        char diag,
        lapack_int n,
        lapack_int nrhs,
        const lapack_complex_double* a,
        lapack_int lda,
        lapack_complex_double* b,
        lapack_int ldb
    );

    //-- gelsd --------------------------------------------------------------------
    lapack_int LAPACKE_sgelsd_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int nrhs,
        float* a,
        lapack_int lda,
        float* b,
        lapack_int ldb,
        float* s,
        float rcond,
        lapack_int* rank,
        float* work,
        lapack_int lwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_dgelsd_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int nrhs,
        double* a,
        lapack_int lda,
        double* b,
        lapack_int ldb,
        double* s,
        double rcond,
        lapack_int* rank,
        double* work,
        lapack_int lwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_cgelsd_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int nrhs,
        lapack_complex_float* a,
        lapack_int lda,
        lapack_complex_float* b,
        lapack_int ldb,
        float* s,
        float rcond,
        lapack_int* rank,
        lapack_complex_float* work,
        lapack_int lwork,
        float* rwork,
        lapack_int* iwork
    );
    lapack_int LAPACKE_zgelsd_work(
        int matrix_layout,
        lapack_int m,
        lapack_int n,
        lapack_int nrhs,
        lapack_complex_double* a,
        lapack_int lda,
        lapack_complex_double* b,
        lapack_int ldb,
        double* s,
        double rcond,
        lapack_int* rank,
        lapack_complex_double* work,
        lapack_int lwork,
        double* rwork,
        lapack_int* iwork
    );

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // XTBLAS_HAVE_SYSTEM_LAPACKE


// ---------------------------------------------------------------------------
// cxxlapack-compatible implementations forwarding to LAPACKE.
//
// Signatures mirror the vendored xflens/cxxlapack/interface/*.tcc templates
// so that the xt::lapack wrappers in xlapack.hpp resolve unchanged.
// ---------------------------------------------------------------------------

namespace cxxlapack
{

    namespace detail
    {
        template <typename IndexType>
        inline void check_index_type()
        {
            static_assert(
                sizeof(IndexType) == sizeof(lapack_int),
                "the LAPACKE backend requires sizeof(IndexType) == sizeof(lapack_int)"
            );
        }

        template <typename IndexType>
        inline lapack_int* as_lapack_int(IndexType* p)
        {
            check_index_type<IndexType>();
            return reinterpret_cast<lapack_int*>(p);
        }

        template <typename IndexType>
        inline const lapack_int* as_lapack_int(const IndexType* p)
        {
            check_index_type<IndexType>();
            return reinterpret_cast<const lapack_int*>(p);
        }
    }

    //-- gesv ---------------------------------------------------------------------
    template <typename IndexType>
    IndexType
    gesv(IndexType n, IndexType nRhs, float* A, IndexType ldA, IndexType* iPiv, float* B, IndexType ldB)
    {
        return static_cast<IndexType>(
            LAPACKE_sgesv(LAPACK_COL_MAJOR, n, nRhs, A, ldA, detail::as_lapack_int(iPiv), B, ldB)
        );
    }

    template <typename IndexType>
    IndexType
    gesv(IndexType n, IndexType nRhs, double* A, IndexType ldA, IndexType* iPiv, double* B, IndexType ldB)
    {
        return static_cast<IndexType>(
            LAPACKE_dgesv(LAPACK_COL_MAJOR, n, nRhs, A, ldA, detail::as_lapack_int(iPiv), B, ldB)
        );
    }

    template <typename IndexType>
    IndexType gesv(
        IndexType n,
        IndexType nRhs,
        std::complex<float>* A,
        IndexType ldA,
        IndexType* iPiv,
        std::complex<float>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_cgesv(LAPACK_COL_MAJOR, n, nRhs, A, ldA, detail::as_lapack_int(iPiv), B, ldB)
        );
    }

    template <typename IndexType>
    IndexType gesv(
        IndexType n,
        IndexType nRhs,
        std::complex<double>* A,
        IndexType ldA,
        IndexType* iPiv,
        std::complex<double>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_zgesv(LAPACK_COL_MAJOR, n, nRhs, A, ldA, detail::as_lapack_int(iPiv), B, ldB)
        );
    }

    //-- getrf --------------------------------------------------------------------
    template <typename IndexType>
    IndexType getrf(IndexType m, IndexType n, float* A, IndexType ldA, IndexType* iPiv)
    {
        return static_cast<IndexType>(
            LAPACKE_sgetrf(LAPACK_COL_MAJOR, m, n, A, ldA, detail::as_lapack_int(iPiv))
        );
    }

    template <typename IndexType>
    IndexType getrf(IndexType m, IndexType n, double* A, IndexType ldA, IndexType* iPiv)
    {
        return static_cast<IndexType>(
            LAPACKE_dgetrf(LAPACK_COL_MAJOR, m, n, A, ldA, detail::as_lapack_int(iPiv))
        );
    }

    template <typename IndexType>
    IndexType getrf(IndexType m, IndexType n, std::complex<float>* A, IndexType ldA, IndexType* iPiv)
    {
        return static_cast<IndexType>(
            LAPACKE_cgetrf(LAPACK_COL_MAJOR, m, n, A, ldA, detail::as_lapack_int(iPiv))
        );
    }

    template <typename IndexType>
    IndexType getrf(IndexType m, IndexType n, std::complex<double>* A, IndexType ldA, IndexType* iPiv)
    {
        return static_cast<IndexType>(
            LAPACKE_zgetrf(LAPACK_COL_MAJOR, m, n, A, ldA, detail::as_lapack_int(iPiv))
        );
    }

    //-- getri --------------------------------------------------------------------
    template <typename IndexType>
    IndexType getri(IndexType n, float* A, IndexType ldA, const IndexType* iPiv, float* work, IndexType lWork)
    {
        return static_cast<IndexType>(
            LAPACKE_sgetri_work(LAPACK_COL_MAJOR, n, A, ldA, detail::as_lapack_int(iPiv), work, lWork)
        );
    }

    template <typename IndexType>
    IndexType getri(IndexType n, double* A, IndexType ldA, const IndexType* iPiv, double* work, IndexType lWork)
    {
        return static_cast<IndexType>(
            LAPACKE_dgetri_work(LAPACK_COL_MAJOR, n, A, ldA, detail::as_lapack_int(iPiv), work, lWork)
        );
    }

    template <typename IndexType>
    IndexType getri(
        IndexType n,
        std::complex<float>* A,
        IndexType ldA,
        const IndexType* iPiv,
        std::complex<float>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_cgetri_work(LAPACK_COL_MAJOR, n, A, ldA, detail::as_lapack_int(iPiv), work, lWork)
        );
    }

    template <typename IndexType>
    IndexType getri(
        IndexType n,
        std::complex<double>* A,
        IndexType ldA,
        const IndexType* iPiv,
        std::complex<double>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_zgetri_work(LAPACK_COL_MAJOR, n, A, ldA, detail::as_lapack_int(iPiv), work, lWork)
        );
    }

    //-- geqrf --------------------------------------------------------------------
    template <typename IndexType>
    IndexType geqrf(IndexType m, IndexType n, float* A, IndexType ldA, float* tau, float* work, IndexType lWork)
    {
        return static_cast<IndexType>(LAPACKE_sgeqrf_work(LAPACK_COL_MAJOR, m, n, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType
    geqrf(IndexType m, IndexType n, double* A, IndexType ldA, double* tau, double* work, IndexType lWork)
    {
        return static_cast<IndexType>(LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, m, n, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType geqrf(
        IndexType m,
        IndexType n,
        std::complex<float>* A,
        IndexType ldA,
        std::complex<float>* tau,
        std::complex<float>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(LAPACKE_cgeqrf_work(LAPACK_COL_MAJOR, m, n, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType geqrf(
        IndexType m,
        IndexType n,
        std::complex<double>* A,
        IndexType ldA,
        std::complex<double>* tau,
        std::complex<double>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(LAPACKE_zgeqrf_work(LAPACK_COL_MAJOR, m, n, A, ldA, tau, work, lWork));
    }

    //-- orgqr / ungqr ------------------------------------------------------------
    template <typename IndexType>
    IndexType
    orgqr(IndexType m, IndexType n, IndexType k, float* A, IndexType ldA, const float* tau, float* work, IndexType lWork)
    {
        return static_cast<IndexType>(LAPACKE_sorgqr_work(LAPACK_COL_MAJOR, m, n, k, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType
    orgqr(IndexType m, IndexType n, IndexType k, double* A, IndexType ldA, const double* tau, double* work, IndexType lWork)
    {
        return static_cast<IndexType>(LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, n, k, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType ungqr(
        IndexType m,
        IndexType n,
        IndexType k,
        std::complex<float>* A,
        IndexType ldA,
        const std::complex<float>* tau,
        std::complex<float>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(LAPACKE_cungqr_work(LAPACK_COL_MAJOR, m, n, k, A, ldA, tau, work, lWork));
    }

    template <typename IndexType>
    IndexType ungqr(
        IndexType m,
        IndexType n,
        IndexType k,
        std::complex<double>* A,
        IndexType ldA,
        const std::complex<double>* tau,
        std::complex<double>* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(LAPACKE_zungqr_work(LAPACK_COL_MAJOR, m, n, k, A, ldA, tau, work, lWork));
    }

    //-- gesdd --------------------------------------------------------------------
    template <typename IndexType>
    IndexType gesdd(
        char jobZ,
        IndexType m,
        IndexType n,
        float* A,
        IndexType ldA,
        float* s,
        float* U,
        IndexType ldU,
        float* Vt,
        IndexType ldVt,
        float* work,
        IndexType lWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_sgesdd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            m,
            n,
            A,
            ldA,
            s,
            U,
            ldU,
            Vt,
            ldVt,
            work,
            lWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gesdd(
        char jobZ,
        IndexType m,
        IndexType n,
        double* A,
        IndexType ldA,
        double* s,
        double* U,
        IndexType ldU,
        double* Vt,
        IndexType ldVt,
        double* work,
        IndexType lWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_dgesdd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            m,
            n,
            A,
            ldA,
            s,
            U,
            ldU,
            Vt,
            ldVt,
            work,
            lWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gesdd(
        char jobZ,
        IndexType m,
        IndexType n,
        std::complex<float>* A,
        IndexType ldA,
        float* s,
        std::complex<float>* U,
        IndexType ldU,
        std::complex<float>* Vt,
        IndexType ldVt,
        std::complex<float>* work,
        IndexType lWork,
        float* rWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_cgesdd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            m,
            n,
            A,
            ldA,
            s,
            U,
            ldU,
            Vt,
            ldVt,
            work,
            lWork,
            rWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gesdd(
        char jobZ,
        IndexType m,
        IndexType n,
        std::complex<double>* A,
        IndexType ldA,
        double* s,
        std::complex<double>* U,
        IndexType ldU,
        std::complex<double>* Vt,
        IndexType ldVt,
        std::complex<double>* work,
        IndexType lWork,
        double* rWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_zgesdd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            m,
            n,
            A,
            ldA,
            s,
            U,
            ldU,
            Vt,
            ldVt,
            work,
            lWork,
            rWork,
            detail::as_lapack_int(iWork)
        ));
    }

    //-- geev ---------------------------------------------------------------------
    template <typename IndexType>
    IndexType geev(
        char jobVL,
        char jobVR,
        IndexType n,
        float* A,
        IndexType ldA,
        float* wr,
        float* wi,
        float* VL,
        IndexType ldVL,
        float* VR,
        IndexType ldVR,
        float* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_sgeev_work(LAPACK_COL_MAJOR, jobVL, jobVR, n, A, ldA, wr, wi, VL, ldVL, VR, ldVR, work, lWork)
        );
    }

    template <typename IndexType>
    IndexType geev(
        char jobVL,
        char jobVR,
        IndexType n,
        double* A,
        IndexType ldA,
        double* wr,
        double* wi,
        double* VL,
        IndexType ldVL,
        double* VR,
        IndexType ldVR,
        double* work,
        IndexType lWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_dgeev_work(LAPACK_COL_MAJOR, jobVL, jobVR, n, A, ldA, wr, wi, VL, ldVL, VR, ldVR, work, lWork)
        );
    }

    template <typename IndexType>
    IndexType geev(
        char jobVL,
        char jobVR,
        IndexType n,
        std::complex<float>* A,
        IndexType ldA,
        std::complex<float>* w,
        std::complex<float>* VL,
        IndexType ldVL,
        std::complex<float>* VR,
        IndexType ldVR,
        std::complex<float>* work,
        IndexType lWork,
        float* rWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_cgeev_work(LAPACK_COL_MAJOR, jobVL, jobVR, n, A, ldA, w, VL, ldVL, VR, ldVR, work, lWork, rWork)
        );
    }

    template <typename IndexType>
    IndexType geev(
        char jobVL,
        char jobVR,
        IndexType n,
        std::complex<double>* A,
        IndexType ldA,
        std::complex<double>* w,
        std::complex<double>* VL,
        IndexType ldVL,
        std::complex<double>* VR,
        IndexType ldVR,
        std::complex<double>* work,
        IndexType lWork,
        double* rWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_zgeev_work(LAPACK_COL_MAJOR, jobVL, jobVR, n, A, ldA, w, VL, ldVL, VR, ldVR, work, lWork, rWork)
        );
    }

    //-- syevd / heevd ------------------------------------------------------------
    template <typename IndexType>
    IndexType syevd(
        char jobZ,
        char upLo,
        IndexType n,
        float* A,
        IndexType ldA,
        float* w,
        float* work,
        IndexType lWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_ssyevd_work(LAPACK_COL_MAJOR, jobZ, upLo, n, A, ldA, w, work, lWork, detail::as_lapack_int(iWork), liWork)
        );
    }

    template <typename IndexType>
    IndexType syevd(
        char jobZ,
        char upLo,
        IndexType n,
        double* A,
        IndexType ldA,
        double* w,
        double* work,
        IndexType lWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(
            LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, jobZ, upLo, n, A, ldA, w, work, lWork, detail::as_lapack_int(iWork), liWork)
        );
    }

    template <typename IndexType>
    IndexType heevd(
        char jobZ,
        char upLo,
        IndexType n,
        std::complex<float>* A,
        IndexType ldA,
        float* w,
        std::complex<float>* work,
        IndexType lWork,
        float* rWork,
        IndexType lrWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(LAPACKE_cheevd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            upLo,
            n,
            A,
            ldA,
            w,
            work,
            lWork,
            rWork,
            lrWork,
            detail::as_lapack_int(iWork),
            liWork
        ));
    }

    template <typename IndexType>
    IndexType heevd(
        char jobZ,
        char upLo,
        IndexType n,
        std::complex<double>* A,
        IndexType ldA,
        double* w,
        std::complex<double>* work,
        IndexType lWork,
        double* rWork,
        IndexType lrWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(LAPACKE_zheevd_work(
            LAPACK_COL_MAJOR,
            jobZ,
            upLo,
            n,
            A,
            ldA,
            w,
            work,
            lWork,
            rWork,
            lrWork,
            detail::as_lapack_int(iWork),
            liWork
        ));
    }

    //-- sygvd --------------------------------------------------------------------
    template <typename IndexType>
    IndexType sygvd(
        IndexType itype,
        char jobz,
        char uplo,
        IndexType n,
        float* A,
        IndexType ldA,
        float* B,
        IndexType ldB,
        float* w,
        float* work,
        IndexType lWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(LAPACKE_ssygvd_work(
            LAPACK_COL_MAJOR,
            itype,
            jobz,
            uplo,
            n,
            A,
            ldA,
            B,
            ldB,
            w,
            work,
            lWork,
            detail::as_lapack_int(iWork),
            liWork
        ));
    }

    template <typename IndexType>
    IndexType sygvd(
        IndexType itype,
        char jobz,
        char uplo,
        IndexType n,
        double* A,
        IndexType ldA,
        double* B,
        IndexType ldB,
        double* w,
        double* work,
        IndexType lWork,
        IndexType* iWork,
        IndexType liWork
    )
    {
        return static_cast<IndexType>(LAPACKE_dsygvd_work(
            LAPACK_COL_MAJOR,
            itype,
            jobz,
            uplo,
            n,
            A,
            ldA,
            B,
            ldB,
            w,
            work,
            lWork,
            detail::as_lapack_int(iWork),
            liWork
        ));
    }

    //-- potrf / potrs ------------------------------------------------------------
    template <typename IndexType>
    IndexType potrf(char upLo, IndexType n, float* A, IndexType ldA)
    {
        return static_cast<IndexType>(LAPACKE_spotrf(LAPACK_COL_MAJOR, upLo, n, A, ldA));
    }

    template <typename IndexType>
    IndexType potrf(char upLo, IndexType n, double* A, IndexType ldA)
    {
        return static_cast<IndexType>(LAPACKE_dpotrf(LAPACK_COL_MAJOR, upLo, n, A, ldA));
    }

    template <typename IndexType>
    IndexType potrf(char upLo, IndexType n, std::complex<float>* A, IndexType ldA)
    {
        return static_cast<IndexType>(LAPACKE_cpotrf(LAPACK_COL_MAJOR, upLo, n, A, ldA));
    }

    template <typename IndexType>
    IndexType potrf(char upLo, IndexType n, std::complex<double>* A, IndexType ldA)
    {
        return static_cast<IndexType>(LAPACKE_zpotrf(LAPACK_COL_MAJOR, upLo, n, A, ldA));
    }

    template <typename IndexType>
    IndexType
    potrs(char upLo, IndexType n, IndexType nRhs, const float* A, IndexType ldA, float* B, IndexType ldB)
    {
        return static_cast<IndexType>(LAPACKE_spotrs(LAPACK_COL_MAJOR, upLo, n, nRhs, A, ldA, B, ldB));
    }

    template <typename IndexType>
    IndexType
    potrs(char upLo, IndexType n, IndexType nRhs, const double* A, IndexType ldA, double* B, IndexType ldB)
    {
        return static_cast<IndexType>(LAPACKE_dpotrs(LAPACK_COL_MAJOR, upLo, n, nRhs, A, ldA, B, ldB));
    }

    template <typename IndexType>
    IndexType potrs(
        char upLo,
        IndexType n,
        IndexType nRhs,
        const std::complex<float>* A,
        IndexType ldA,
        std::complex<float>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(LAPACKE_cpotrs(LAPACK_COL_MAJOR, upLo, n, nRhs, A, ldA, B, ldB));
    }

    template <typename IndexType>
    IndexType potrs(
        char upLo,
        IndexType n,
        IndexType nRhs,
        const std::complex<double>* A,
        IndexType ldA,
        std::complex<double>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(LAPACKE_zpotrs(LAPACK_COL_MAJOR, upLo, n, nRhs, A, ldA, B, ldB));
    }

    //-- trtrs --------------------------------------------------------------------
    template <typename IndexType>
    IndexType trtrs(
        char upLo,
        char trans,
        char diag,
        IndexType n,
        IndexType nRhs,
        const float* A,
        IndexType ldA,
        float* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_strtrs(LAPACK_COL_MAJOR, upLo, trans, diag, n, nRhs, A, ldA, B, ldB)
        );
    }

    template <typename IndexType>
    IndexType trtrs(
        char upLo,
        char trans,
        char diag,
        IndexType n,
        IndexType nRhs,
        const double* A,
        IndexType ldA,
        double* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_dtrtrs(LAPACK_COL_MAJOR, upLo, trans, diag, n, nRhs, A, ldA, B, ldB)
        );
    }

    template <typename IndexType>
    IndexType trtrs(
        char upLo,
        char trans,
        char diag,
        IndexType n,
        IndexType nRhs,
        const std::complex<float>* A,
        IndexType ldA,
        std::complex<float>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_ctrtrs(LAPACK_COL_MAJOR, upLo, trans, diag, n, nRhs, A, ldA, B, ldB)
        );
    }

    template <typename IndexType>
    IndexType trtrs(
        char upLo,
        char trans,
        char diag,
        IndexType n,
        IndexType nRhs,
        const std::complex<double>* A,
        IndexType ldA,
        std::complex<double>* B,
        IndexType ldB
    )
    {
        return static_cast<IndexType>(
            LAPACKE_ztrtrs(LAPACK_COL_MAJOR, upLo, trans, diag, n, nRhs, A, ldA, B, ldB)
        );
    }

    //-- gelsd --------------------------------------------------------------------
    template <typename IndexType>
    IndexType gelsd(
        IndexType m,
        IndexType n,
        IndexType nRhs,
        const float* A,
        IndexType ldA,
        float* B,
        IndexType ldB,
        float* s,
        float rCond,
        IndexType& rank,
        float* work,
        IndexType lWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_sgelsd_work(
            LAPACK_COL_MAJOR,
            m,
            n,
            nRhs,
            const_cast<float*>(A),
            ldA,
            B,
            ldB,
            s,
            rCond,
            detail::as_lapack_int(&rank),
            work,
            lWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gelsd(
        IndexType m,
        IndexType n,
        IndexType nRhs,
        const double* A,
        IndexType ldA,
        double* B,
        IndexType ldB,
        double* s,
        double rCond,
        IndexType& rank,
        double* work,
        IndexType lWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_dgelsd_work(
            LAPACK_COL_MAJOR,
            m,
            n,
            nRhs,
            const_cast<double*>(A),
            ldA,
            B,
            ldB,
            s,
            rCond,
            detail::as_lapack_int(&rank),
            work,
            lWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gelsd(
        IndexType m,
        IndexType n,
        IndexType nRhs,
        const std::complex<float>* A,
        IndexType ldA,
        std::complex<float>* B,
        IndexType ldB,
        float* s,
        float rCond,
        IndexType& rank,
        std::complex<float>* work,
        IndexType lWork,
        float* rWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_cgelsd_work(
            LAPACK_COL_MAJOR,
            m,
            n,
            nRhs,
            const_cast<std::complex<float>*>(A),
            ldA,
            B,
            ldB,
            s,
            rCond,
            detail::as_lapack_int(&rank),
            work,
            lWork,
            rWork,
            detail::as_lapack_int(iWork)
        ));
    }

    template <typename IndexType>
    IndexType gelsd(
        IndexType m,
        IndexType n,
        IndexType nRhs,
        const std::complex<double>* A,
        IndexType ldA,
        std::complex<double>* B,
        IndexType ldB,
        double* s,
        double rCond,
        IndexType& rank,
        std::complex<double>* work,
        IndexType lWork,
        double* rWork,
        IndexType* iWork
    )
    {
        return static_cast<IndexType>(LAPACKE_zgelsd_work(
            LAPACK_COL_MAJOR,
            m,
            n,
            nRhs,
            const_cast<std::complex<double>*>(A),
            ldA,
            B,
            ldB,
            s,
            rCond,
            detail::as_lapack_int(&rank),
            work,
            lWork,
            rWork,
            detail::as_lapack_int(iWork)
        ));
    }

}  // namespace cxxlapack

#endif  // XTENSOR_BLAS_XLAPACK_LAPACKE_HPP
