/***************************************************************************
 * Copyright (c) Wolf Vollprecht, Johan Mabille and Sylvain Corlay          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

// this test is for https://github.com/xtensor-stack/xtensor-blas/issues/206

#include "xtensor/containers/xarray.hpp"
#include "xtensor/generators/xbuilder.hpp"
#include "xtensor/generators/xrandom.hpp"
#include "xtensor/misc/xmanipulation.hpp"
#include "xtensor/views/xview.hpp"

#include "doctest/doctest.h"
#include "xtensor-blas/xblas.hpp"
#include "xtensor-blas/xlinalg.hpp"

namespace xt
{

    TEST_SUITE("xblas")
    {
        TEST_CASE("norm_complex_float")
        {
            xt::xarray<std::complex<float>> a = {std::complex<float>(1.0f, 2.0f), std::complex<float>(3.0f, 4.0f)};
            auto res = linalg::norm(a);

            CHECK(res.real() == doctest::Approx(5.4772f).epsilon(1e-3f));
            CHECK(res.imag() == doctest::Approx(0.0f).epsilon(1e-3f));
        }

        TEST_CASE("norm_float_arange")
        {
            xt::linalg::norm(xt::arange<float>(15), 1);
        }

        TEST_CASE("norm_reversed_view")
        {
            xt::xarray<double> values = {1, 2, 3, 4, 5};
            auto reversed = xt::flip(values, 0);
            xt::xarray<double> copy = reversed;
            CHECK(xt::linalg::norm(reversed, 1) == doctest::Approx(15));
            CHECK(xt::linalg::norm(reversed, 2) == doctest::Approx(std::sqrt(55.0)));
            CHECK(xt::linalg::norm(reversed, 1) == doctest::Approx(xt::linalg::norm(copy, 1)));
            CHECK(xt::linalg::norm(reversed, 2) == doctest::Approx(xt::linalg::norm(copy, 2)));
            CHECK(xt::linalg::dot(reversed, reversed)() == doctest::Approx(55));

            auto stepped = xt::view(values, xt::range(0, 5, 2));
            auto reversed_step = xt::flip(stepped, 0);
            CHECK(xt::stride_front(reversed_step) == -2);
            CHECK(xt::linalg::norm(reversed_step, 1) == doctest::Approx(9));
            CHECK(xt::linalg::norm(reversed_step, 2) == doctest::Approx(std::sqrt(35.0)));
        }

        TEST_CASE("norm_reversed_complex_view")
        {
            xt::xarray<std::complex<double>> values = {std::complex<double>(1, 2), std::complex<double>(3, 4)};
            auto reversed = xt::flip(values, 0);
            double asum = 0;
            xt::blas::asum(reversed, asum);
            CHECK(asum == doctest::Approx(10));
            CHECK(xt::linalg::norm(reversed, 1) == doctest::Approx(std::sqrt(5.0) + 5));
            CHECK(xt::linalg::norm(reversed, 2) == doctest::Approx(std::sqrt(30.0)));
        }
    }
}  // namespace xt
