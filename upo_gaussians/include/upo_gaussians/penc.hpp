#pragma once
#include "types.hpp"

namespace upo_gaussians {

	template <unsigned Levels, typename Scalar>
	static inline auto make_penc(Scalar v) -> Vec<Levels*2, Scalar>
	{
		Vec<Levels*2, Scalar> ret;

		Scalar factor = 1.0;

		for (unsigned i = 0; i < Levels; i ++) {
			Scalar arg = Scalar{M_TAU}*factor*v;
			ret(2*i+0) = cos(arg);
			ret(2*i+1) = sin(arg);
			factor *= 2;
		}

		return ret;
	}

}
