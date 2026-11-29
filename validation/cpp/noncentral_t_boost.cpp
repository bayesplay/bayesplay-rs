// Noncentral t density and distribution function from Boost.Math, used as one
// of the two independent references in noncentral_t.csv. Called by
// noncentral_t_reference.py; see that script for how to build and run it.
//
// Reads lines of "x df ncp" from stdin and writes "pdf cdf ccdf" for each, with
// "nan" where Boost raises an error.

#define BOOST_MATH_STANDALONE
#include <boost/math/distributions/non_central_t.hpp>

#include <cstdio>
#include <limits>

int main() {
    double x, df, ncp;
    while (std::scanf("%lf %lf %lf", &x, &df, &ncp) == 3) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        double values[3] = {nan, nan, nan};
        try {
            boost::math::non_central_t dist(df, ncp);
            values[0] = boost::math::pdf(dist, x);
            values[1] = boost::math::cdf(dist, x);
            values[2] = boost::math::cdf(boost::math::complement(dist, x));
        } catch (...) {
            // Leave the remaining values as NaN.
        }
        std::printf("%.17g %.17g %.17g\n", values[0], values[1], values[2]);
    }
    return 0;
}
