/***************************************************************************
 * Copyright (c) Wolf Vollprecht, Johan Mabille and Sylvain Corlay          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include "xtensor/containers/xarray.hpp"
#include "xtensor/generators/xbuilder.hpp"
#include "xtensor/io/xio.hpp"
#include "xtensor/misc/xcomplex.hpp"
#include "xtensor/views/xview.hpp"

#include "doctest/doctest.h"
#include "xtensor-blas/xblas.hpp"
#include "xtensor-blas/xlapack.hpp"
#include "xtensor-blas/xlinalg.hpp"

using namespace std::complex_literals;

namespace xt
{
    TEST_SUITE("xlapack")
    {
        TEST_CASE("eigenvalues")
        {
            xarray<double> eig_arg_0 = {
                {0.89342434, 0.96630682, 0.83113658, 0.9014204, 0.17622395},
                {0.01114647, 0.93096724, 0.35509599, 0.35329223, 0.65759337},
                {0.27868701, 0.376794, 0.63310696, 0.90892131, 0.35454718},
                {0.02962539, 0.20561053, 0.2004051, 0.83641883, 0.08335324},
                {0.76958296, 0.23132089, 0.33539779, 0.70616527, 0.40256713}
            };
            auto eig_res = xt::linalg::eig(eig_arg_0);

            xtensor<std::complex<double>, 1> eig_expected_0 = {
                2.24745601 + 0.i,
                0.24898158 + 0.51158566i,
                0.24898158 - 0.51158566i,
                0.66252212 + 0.i,
                0.28854321 + 0.i
            };

            xtensor<std::complex<double>, 2> eig_expected_1 = {
                {-0.67843725 + 0.i,
                 -0.00104977 + 0.50731553i,
                 -0.00104977 - 0.50731553i,
                 -0.48456457 + 0.i,
                 -0.11153304 + 0.i},
                {-0.38393722 + 0.i,
                 -0.42892828 - 0.30675499i,
                 -0.42892828 + 0.30675499i,
                 -0.60497432 + 0.i,
                 -0.55233486 + 0.i},
                {-0.39453548 + 0.i,
                 0.10153693 - 0.12657944i,
                 0.10153693 + 0.12657944i,
                 0.35111489 + 0.i,
                 0.80267297 + 0.i},
                {-0.15349367 + 0.i,
                 -0.04903747 + 0.08226059i,
                 -0.04903747 - 0.08226059i,
                 0.48726345 + 0.i,
                 -0.10533951 + 0.i},
                {-0.46162383 + 0.i, 0.65501769 + 0.i, 0.65501769 - 0.i, -0.19620376 + 0.i, 0.16463982 + 0.i}
            };
            xarray<std::complex<double>> eigvals = std::get<0>(eig_res);
            xarray<std::complex<double>> eigvecs = std::get<1>(eig_res);

            CHECK(allclose(xt::imag(eigvals), xt::imag(eig_expected_0)));
            CHECK(allclose(xt::real(eigvals), xt::real(eig_expected_0)));
            CHECK(allclose(abs(imag(eigvecs)), abs(imag(eig_expected_1))));
            CHECK(allclose(abs(real(eigvecs)), abs(real(eig_expected_1))));
        }

        TEST_CASE("generalized_eigenvalues")
        {
            xarray<double> eig_arg_0 = {
                {0.24, 0.39, 0.42, -0.16},
                {0.39, -0.11, 0.79, 0.63},
                {0.42, 0.79, -0.25, 0.48},
                {-0.16, 0.63, 0.48, -0.03}
            };
            xarray<double> eig_arg_1 = {
                {4.16, -3.12, 0.56, -0.10},
                {-3.12, 5.03, -0.83, 1.09},
                {0.56, -0.83, 0.76, 0.34},
                {-0.10, 1.09, 0.34, 1.18}
            };
            auto eig_res = xt::linalg::eigh(eig_arg_0, eig_arg_1);
            xtensor<double, 1> eig_expected_0 = {-2.225448, -0.454756, 0.100076, 1.127039};
            xtensor<double, 2> eig_expected_1 = {
                {0.031913, 0.327020, 0.682699, 0.425628},
                {0.265466, 0.565845, 0.056645, 0.520961},
                {0.713483, -0.371290, -0.077102, 0.714215},
                {-0.647650, -0.659561, -0.724409, -0.193227}
            };
            xarray<double> eigvals = std::get<0>(eig_res);
            xarray<double> eigvecs = std::get<1>(eig_res);
            for (unsigned i = 0; i < 4; ++i)
            {
                auto v = xt::view(eigvecs, xt::all(), i);
                v /= xt::linalg::norm(v, 2);
                if (v(0) < 0.0)
                    v = -v;
            }

            CHECK(allclose(eigvals, eig_expected_0));
            CHECK(allclose(abs(eigvecs), abs(eig_expected_1)));
        }

        TEST_CASE("inverse")
        {
            xarray<double> a = {{2, 1, 1}, {-1, 1, -1}, {1, 2, 3}};

            xarray<double> b = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

            auto t = linalg::inv(a);

            xarray<double, layout_type::column_major> expected = {
                {0.55555556, -0.11111111, -0.22222222},
                {0.22222222, 0.55555556, 0.11111111},
                {-0.33333333, -0.33333333, 0.33333333}
            };

            CHECK(allclose(expected, t));

            auto br = linalg::inv(b);
            CHECK_EQ(b, br);
            auto t_r_major = xarray<double>::from_shape({3, 3});
            assign_data(t_r_major, t, true);
            auto almost_eye = linalg::dot(t_r_major, a);
            auto e = xt::eye(3);
            auto d = almost_eye - e;
            auto min = xt::amin(d);
            CHECK(min() == doctest::Approx(0.0).epsilon(1e-6));
        }

        TEST_CASE("single_element_inverse")
        {
            xtensor<double, 2> a = xt::ones<double>({1, 1});
            auto res = linalg::inv(a);
            CHECK_EQ(res(), 1.);
        }

        TEST_CASE("solve")
        {
            xarray<double> a = {{2, 1, 1}, {-1, 1, -1}, {1, 2, 3}};

            xarray<double> vec = {2, 3, -10};
            xarray<double> expected = {3, 1, -5};

            auto res = linalg::solve(a, vec);
            CHECK_EQ(expected, res);

            vec.reshape({3, 1});
            expected.reshape({3, 1});
            auto res2 = linalg::solve(a, vec);
            CHECK_EQ(expected, res2);

            xarray<double> vec2 = {6, 2, -10};
            vec2.reshape({3, 1});

            auto res3 = linalg::solve(a, concatenate(xtuple(vec, vec2 * 3), 1));
            xarray<double> expected3 = {{3, 16}, {1, 4}, {-5, -18}};
            CHECK_EQ(expected3, res3);
        }

        TEST_CASE("solveCholesky")
        {
            xarray<double> A = {
                {1., 0., 0., 0., 0.},
                {0.44615865, 0.89495389, 0., 0., 0.},
                {0.39541532, 0.24253783, 0.88590187, 0., 0.},
                {-0.36681098, -0.26249522, 0.0338034, 0.89185386, 0.},
                {0.0881614, 0.12356345, 0.19887529, -0.35996807, 0.89879433}
            };

            xarray<double> b = {1, 1, 1, -1, -1};
            auto x = linalg::solve_cholesky(A, b);

            const xarray<double> x_expected = {
                0.13757507429403265,
                0.26609253571318064,
                1.03715526610177222,
                -1.3449222878385465,
                -1.81183493755905478
            };

            for (std::size_t i = 0; i < x_expected.shape()[0]; ++i)
            {
                CHECK(x_expected[i] == doctest::Approx(x[i]).epsilon(5e-16));
            }
        }

        TEST_CASE("solve_multiple_rhs")
        {
            const xarray<double> L = {{2., 0.}, {1., 2.}};
            const xarray<double> expected = {{1., 2., -1.}, {3., -1., 4.}};
            const xarray<double> triangular_rhs = {{2., 4., -2.}, {7., 0., 7.}};
            const xarray<double> cholesky_rhs = {{10., 6., 4.}, {17., -1., 18.}};

            CHECK(linalg::solve_triangular(L, triangular_rhs) == expected);
            CHECK(linalg::solve_cholesky(L, cholesky_rhs) == expected);
        }

        TEST_CASE("solve_rhs_view")
        {
            xtensor<double, 2, layout_type::column_major> source = {{9., 4., 8.}, {7., 12., 16.}};
            const auto original = source;
            auto rhs = view(source, all(), range(1, 3));
            const xarray<double> expected = {{1., 2.}, {3., 4.}};

            SUBCASE("triangular")
            {
                const xarray<double> A = {{4., 0.}, {0., 4.}};
                CHECK(linalg::solve_triangular(A, rhs) == expected);
            }
            SUBCASE("cholesky")
            {
                const xarray<double> L = {{2., 0.}, {0., 2.}};
                CHECK(linalg::solve_cholesky(L, rhs) == expected);
            }
            CHECK(source == original);
        }

        TEST_CASE("solveTriangular")
        {
            const xt::xtensor<double, 2> A = {
                {1., 0., 0., 0., 0.},
                {0.44615865, 0.89495389, 0., 0., 0.},
                {0.39541532, 0.24253783, 0.88590187, 0., 0.},
                {-0.36681098, -0.26249522, 0.0338034, 0.89185386, 0.},
                {0.0881614, 0.12356345, 0.19887529, -0.35996807, 0.89879433}
            };

            const xt::xtensor<double, 1> b = {0.38867999, 0.46467046, 0.39042938, -0.2736973, 0.20813322};
            auto x = linalg::solve_triangular(A, b);

            const xarray<double> x_expected = {
                0.38867998999999998,
                0.32544416381003327,
                0.17813128230545805,
                -0.05799057434472885,
                0.08606304705465571
            };

            for (std::size_t i = 0; i < x_expected.shape()[0]; ++i)
            {
                CHECK(x_expected[i] == doctest::Approx(x[i]).epsilon(5e-16));
            }
        }
    }
}  // namespace xt
