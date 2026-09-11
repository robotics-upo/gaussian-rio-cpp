#include <upo_gaussians/gaussian_model.hpp>
#include <upo_gaussians/sph.hpp>
#include <upo_gaussians/penc.hpp>

//#define WANT_POS
#define WANT_INC

#define WANT_PENC
#define WANT_SPH

#define WANT_MAP_INCIDENCE

//#define WANT_RANDOM_POS
//#define WANT_RANDOM_INC

#define WANT_ACTIVATION

namespace upo_gaussians {

namespace {

#if defined(WANT_POS) && defined(WANT_PENC)
// XX: Position gradient
#endif

#if defined(WANT_INC) && defined(WANT_SPH) && defined(WANT_MAP_INCIDENCE)

void matlab_rcsSphGradient(
	const double in1[3], const double in2[16],
	const double in3[4], const double in4[4],
	double vnorm, double fun[6]
)
{
	double b_fun_tmp;
	double c_fun_tmp;
	double d_fun_tmp;
	double e_fun_tmp;
	double f_fun_tmp;
	double fun_tmp;
	double fun_tmp_tmp;
	double g_fun_tmp;
	double h_fun_tmp;
	double i_fun_tmp;
	double j_fun_tmp;
	double k_fun_tmp;
	double l_fun_tmp;
	double m_fun_tmp;
	double n_fun_tmp;
	double o_fun_tmp;
	double p_fun_tmp;
	double t10;
	double t11;
	double t12;
	double t13;
	double t14;
	double t15;
	double t16;
	double t17;
	double t18;
	double t19;
	double t20;
	double t21;
	double t22;
	double t23;
	double t24;
	double t240;
	double t244;
	double t246;
	double t249;
	double t25;
	double t250;
	double t253;
	double t254;
	double t262;
	double t269;
	double t270;
	double t29;
	double t30;
	double t31;
	double t35;
	double t36;
	double t37;
	double t38;
	double t39;
	double t40;
	double t41;
	double t42;
	double t43;
	double t44;
	double t46;
	double t47;
	double t48;
	double t49;
	double t51;
	double t52;
	double t8;
	double t9;
	t8 = in3[0] * in3[1] * 2.0;
	t9 = in3[0] * in3[2] * 2.0;
	t10 = in3[0] * in3[3] * 2.0;
	t11 = in3[1] * in3[2] * 2.0;
	t12 = in3[1] * in3[3] * 2.0;
	t13 = in3[2] * in3[3] * 2.0;
	t14 = in4[0] * in4[1] * 2.0;
	t15 = in4[0] * in4[2] * 2.0;
	t16 = in4[0] * in4[3] * 2.0;
	t17 = in4[1] * in4[2] * 2.0;
	t18 = in4[1] * in4[3] * 2.0;
	t19 = in4[2] * in4[3] * 2.0;
	t20 = 1.0 / vnorm;
	t21 = t20 * t20;
	t22 = pow(t20, 3.0);
	t23 = in3[0] * in3[0] * 2.0;
	t24 = in3[1] * in3[1] * 2.0;
	t25 = in3[2] * in3[2] * 2.0;
	t29 = in4[0] * in4[0] * 2.0;
	t30 = in4[1] * in4[1] * 2.0;
	t31 = in4[2] * in4[2] * 2.0;
	t35 = t8 + t13;
	t36 = t9 + t12;
	t37 = t10 + t11;
	t38 = t14 + t19;
	t39 = t15 + t18;
	t40 = t16 + t17;
	t41 = t8 - t13;
	t42 = t9 - t12;
	t43 = t10 - t11;
	t44 = t14 - t19;
	t8 = t15 - t18;
	t46 = t16 - t17;
	t47 = (t23 + t24) - 1.0;
	t48 = (t23 + t25) - 1.0;
	t49 = (t24 + t25) - 1.0;
	t13 = (t29 + t30) - 1.0;
	t51 = (t29 + t31) - 1.0;
	t52 = (t30 + t31) - 1.0;
	t244 =
		(in1[1] * (t39 * t41 + t37 * t52) + -in1[0] * (t39 * t49 - t42 * t52)) +
		in1[2] * (t36 * t39 - t47 * t52);
	t16 = (-in1[0] * (t35 * t46 - t42 * t51) + in1[1] * (t37 * t51 + t46 * t48)) +
			in1[2] * (t43 * t46 - t47 * t51);
	t240 = (in1[2] * (t36 * t40 + t43 * t8) + in1[1] * (t40 * t41 + t8 * t48)) -
			in1[0] * (t35 * t8 + t40 * t49);
	t246 = (in1[1] * (t37 * t8 + t41 * t13) + in1[2] * (t36 * t13 - t8 * t47)) +
			in1[0] * (t42 * t8 - t49 * t13);
	t249 = (in1[2] * ((t36 * t38 + t43 * t51) + t46 * t47) +
			in1[1] * ((t38 * t41 - t37 * t46) + t48 * t51)) -
			in1[0] * ((t42 * t46 + t35 * t51) + t38 * t49);
	t250 = (in1[2] * ((t43 * t44 + t36 * t52) + t39 * t47) +
			in1[1] * ((-(t37 * t39) + t41 * t52) + t44 * t48)) -
			in1[0] * ((t35 * t44 + t39 * t42) + t49 * t52);
	t253 = (in1[0] * ((-(t35 * t40) + t42 * t13) + t8 * t49) +
			in1[1] * ((t37 * t13 + t40 * t48) - t41 * t8)) -
			in1[2] * ((t36 * t8 - t40 * t43) + t47 * t13);
	t30 = t21 * t244 * t250;
	t31 = t30 * 2.0;
	t15 = t21 * t16 * t249;
	t18 = t15 * 2.0;
	t254 = t253 * t253;
	t8 = t21 * (t249 * t249);
	t9 = t21 * (t250 * t250);
	t262 = t21 * t254 * 5.0 - 1.0;
	t269 = t8 - t9;
	t270 = t8 - t9 * 3.0;
	fun[0] = 0.0;
	fun[1] = 0.0;
	fun[2] = 0.0;
	t19 = (in1[0] * (t40 * t42 + t35 * t13) - in1[2] * (t40 * t47 + t43 * t13)) +
			in1[1] * (t37 * t40 - t48 * t13);
	t13 =
		(-(in1[0] * (t35 * t39 - t42 * t44)) + in1[1] * (t37 * t44 + t39 * t48)) +
		in1[2] * (t39 * t43 - t44 * t47);
	t24 = in2[15] * t20;
	t40 = t21 * t250;
	t12 = t40 * t13;
	t10 = t12 * 2.0;
	fun_tmp = in2[5] * t21;
	b_fun_tmp = in2[7] * t21;
	t25 = in2[9] * t20;
	c_fun_tmp = in2[14] * t20;
	t11 = t18 - t10;
	fun_tmp_tmp = in2[10] * t22;
	t14 = fun_tmp_tmp * t249;
	d_fun_tmp = in2[3] * t20;
	e_fun_tmp = in2[2] * t20;
	f_fun_tmp = in2[1] * t20;
	g_fun_tmp = in2[4] * t21;
	h_fun_tmp = in2[6] * t21;
	t29 = in2[13] * t20;
	t23 = t9 - t8 * 3.0;
	t17 = in2[11] * t20;
	t39 = c_fun_tmp * t253;
	i_fun_tmp = t24 * t250;
	j_fun_tmp = t25 * t249;
	k_fun_tmp = in2[11] * t22;
	l_fun_tmp = in2[13] * t22;
	m_fun_tmp = b_fun_tmp * t253;
	n_fun_tmp = t29 * t262;
	o_fun_tmp = t24 * t23;
	p_fun_tmp = t14 * t253;
	fun[3] = (((((((((((-in2[8] * t11 +
						in2[12] * (t20 * t19 * 3.0 - t22 * t254 * t19 * 15.0)) -
						d_fun_tmp * t13) -
						e_fun_tmp * t19) +
					f_fun_tmp * t16) -
					o_fun_tmp * t13) -
					g_fun_tmp * t16 * t250) -
					fun_tmp * t16 * t253) +
				t17 * t16 * t262) -
				t25 * t16 * t270) -
				i_fun_tmp * (t10 - t15 * 6.0)) +
				((((((((-in2[4] * t21 * t249 * t13 + m_fun_tmp * t13) -
					n_fun_tmp * t13) -
					fun_tmp * t249 * t19) +
					b_fun_tmp * t250 * t19) +
					h_fun_tmp * t253 * t19 * 6.0) +
				c_fun_tmp * t269 * t19) -
				j_fun_tmp * (t18 - t12 * 6.0)) +
				t39 * t11)) +
			((((p_fun_tmp * t13 + t14 * t250 * t19) +
				k_fun_tmp * t249 * t253 * t19 * 10.0) -
				l_fun_tmp * t250 * t253 * t19 * 10.0) +
				fun_tmp_tmp * t16 * t250 * t253);
	t12 = (in1[1] * (t37 * t38 + t41 * t46) + in1[2] * (t36 * t46 - t38 * t47)) +
			in1[0] * (t38 * t42 - t46 * t49);
	t10 = t21 * t249;
	t8 = t10 * t12;
	t13 = t8 * 2.0;
	t9 = t31 - t13;
	t18 = g_fun_tmp * t250;
	t16 = fun_tmp * t253;
	t19 = t17 * t262;
	t15 = fun_tmp_tmp * t250 * t253;
	fun[4] =
		((((((((((((((-in2[12] * (t20 * t246 * 3.0 - t22 * t246 * t254 * 15.0) +
						in2[8] * t9) -
					d_fun_tmp * t244) +
					e_fun_tmp * t246) +
					f_fun_tmp * t12) -
					g_fun_tmp * t244 * t249) +
				fun_tmp * t246 * t249) -
				b_fun_tmp * t246 * t250) +
				b_fun_tmp * t244 * t253) -
				h_fun_tmp * t246 * t253 * 6.0) -
			t29 * t244 * t262) -
			c_fun_tmp * t246 * t269) -
			t24 * t244 * t23) -
			t18 * t12) -
		t16 * t12) +
		(((((((((t19 * t12 - t25 * t270 * t12) - t39 * t9) -
				i_fun_tmp * (t31 - t8 * 6.0)) -
				j_fun_tmp * (t13 - t30 * 6.0)) -
			fun_tmp_tmp * t246 * t249 * t250) +
			fun_tmp_tmp * t244 * t249 * t253) -
			k_fun_tmp * t246 * t249 * t253 * 10.0) +
			l_fun_tmp * t246 * t250 * t253 * 10.0) +
		t15 * t12);
	t14 = (-in1[0] * (t35 * t38 - t49 * t51) + in1[2] * (t38 * t43 - t36 * t51)) +
			in1[1] * (t38 * t48 - t41 * t51);
	t11 = (in1[0] * (t35 * t52 - t44 * t49) + in1[2] * (t36 * t44 - t43 * t52)) +
			in1[1] * (t41 * t44 - t48 * t52);
	t12 = t10 * t14;
	t10 = t12 * 2.0;
	t8 = t40 * t11;
	t13 = t8 * 2.0;
	t9 = t10 + t13;
	fun[5] =
		((((((((((-in2[12] * (t20 * t240 * 3.0 - t22 * t240 * t254 * 15.0) -
					in2[8] * t9) +
				e_fun_tmp * t240) +
				f_fun_tmp * t14) +
				d_fun_tmp * t11) +
				fun_tmp * t240 * t249) -
			b_fun_tmp * t240 * t250) -
			h_fun_tmp * t240 * t253 * 6.0) -
			c_fun_tmp * t240 * t269) -
			j_fun_tmp * (t10 + t8 * 6.0)) +
		(((((t39 * t9 + i_fun_tmp * (t12 * 6.0 + t13)) - t18 * t14) -
			t16 * t14) +
			g_fun_tmp * t249 * t11) +
			t19 * t14)) +
		((((((((-in2[9] * t20 * t270 * t14 - m_fun_tmp * t11) + n_fun_tmp * t11) +
				o_fun_tmp * t11) -
			fun_tmp_tmp * t240 * t249 * t250) -
			k_fun_tmp * t240 * t249 * t253 * 10.0) +
			l_fun_tmp * t240 * t250 * t253 * 10.0) +
			t15 * t14) -
		p_fun_tmp * t11);
}

#endif

}

static constexpr unsigned G_SPH_LEVEL  = 3;
static constexpr unsigned G_SPH_NCOEFS = SPH_NUM_COEFS<G_SPH_LEVEL>;

template <typename Scalar>
struct RcsIn {

#ifdef WANT_POS
#ifndef WANT_PENC
	Vec<2,              Scalar> position_xy{};
#else
	Vec<G_SPH_NCOEFS/2, Scalar> position_penc_x{};
	Vec<G_SPH_NCOEFS/2, Scalar> position_penc_y{};
#endif
#endif

#ifdef WANT_INC
#ifndef WANT_SPH
	Vec<2,              Scalar> incidence_xy{};
#else
	Vec<G_SPH_NCOEFS,   Scalar> incidence_sph{};
#endif
#endif

	void set(RadarPoint const& p, PosedLocalPoint const& plp, GaussianModel const& gm, size_t gidx)
	{
#ifdef WANT_POS
			Vec<3> gpos = gm.map2g(gidx, p.getVector3fMap().cast<double>());
			gpos = (gpos.array().tanh()*0.5 + 0.5).matrix();

#if !defined(WANT_PENC)
			position_xy = gpos.segment<2>(0).cast<Scalar>();
#else
			position_penc_x = make_penc<G_SPH_NCOEFS/4,double>(gpos(0)).cast<Scalar>();
			position_penc_y = make_penc<G_SPH_NCOEFS/4,double>(gpos(1)).cast<Scalar>();
#endif
#endif

#ifdef WANT_INC
#ifndef WANT_MAP_INCIDENCE
			Vec<3> incidence = plp.getVector3fMap().cast<double>();
#else
			Vec<3> incidence = (plp.local_rot()*plp.getVector3fMap()).cast<double>();
#endif
			incidence.normalize();

#if !defined(WANT_SPH)
			incidence_xy = incidence.segment<2>(0).cast<Scalar>();
#else
			incidence_sph = make_sph<G_SPH_LEVEL,double>(incidence).cast<Scalar>();
#endif
#endif
	}

	static constexpr unsigned numCoefs() {
		return sizeof(RcsIn)/sizeof(Scalar);
	}

	using VectorType = Eigen::Vector<Scalar, Eigen::Dynamic>;

	Eigen::Map<VectorType> map() {
		return Eigen::Map<VectorType>((Scalar*)this, numCoefs());
	}

};

using RcsInf = RcsIn<float>;
using RcsInd = RcsIn<double>;

double GaussianModel::rcs_gradient(
	Vec<3> const& radar_point,
	Vec<3> const& g_center,
	RcsCoefRef g_rcscoefs,
	Vec<3> const& r_pos,
	Quat const& r_rot,
	Quat const& r_auxrot,
	Vec<6>& out_grad
)
{
	RcsInd rcscoefs;
	rcscoefs.map() = g_rcscoefs.cast<double>();

	double rcs = 0.0;

#if defined(WANT_INC)
# if defined(WANT_MAP_INCIDENCE)
	Vec<3> incidence = r_auxrot*r_rot*radar_point;
# else
	Vec<3> incidence = radar_point;
# endif
	double incidencenorm = incidence.norm();

# if defined(WANT_SPH)
	rcs += make_sph<G_SPH_LEVEL,double>(incidence/incidencenorm).dot(rcscoefs.incidence_sph);
#  if defined(WANT_MAP_INCIDENCE)
	matlab_rcsSphGradient(radar_point.data(), rcscoefs.incidence_sph.data(), r_rot.coeffs().data(), r_auxrot.coeffs().data(), incidencenorm, out_grad.data());
#  endif
# endif
#endif

#if defined(WANT_ACTIVATION)
	// Activation
	out_grad *= cos(rcs);
	rcs = sin(rcs);
#endif

	return rcs;
}

void GaussianModel::fit_rcs(
	RadarCloud const& cl,
	IncidenceCloud const& incicl,
	RcsParams const& p
)
{
	size_t numg = size();
	auto gm_match = matchup(cl);

	static constexpr double nan = std::numeric_limits<double>::quiet_NaN();
	rcs_scales.resize(Eigen::NoChange, numg);
	rcs_scales.fill(nan);
	rcs_coefs.resize(RcsInf::numCoefs(), numg);
	rcs_coefs.fill(nan);

	struct Study {
		std::vector<uint32_t> children;
	};

	std::vector<Study> studies(numg);

	for (uint32_t i = 0; i < gm_match.size(); i++) {
		int32_t gidx = gm_match[i];
		if (gidx < 0) continue;
		studies[gidx].children.push_back(i);
	}

	size_t okgaussians = 0;
	size_t okpoints = 0;

	unsigned mindegree = 2;
	unsigned minpoints = mindegree*mindegree;

	double mrmse = 0.0;

#if defined(WANT_RANDOM_POS) || defined(WANT_RANDOM_INC)
	std::mt19937 mt{3135134162};
	std::normal_distribution<float> nd;
#endif

	for (size_t gidx = 0; gidx < numg; gidx ++) {
		Study& study = studies[gidx];
		if (study.children.size() < minpoints) {
			continue;
		}

		//if (gidx==mg) printf("## Gaussian %zu: %zu points ##\n", gidx, study.children.size());

		std::vector<int8_t> rcses(study.children.size());
		for (size_t j = 0; j < rcses.size(); j ++) {
			rcses[j] = cl[study.children[j]].power;
		}

		std::sort(rcses.begin(), rcses.end());

		int median = rcses[rcses.size()/2];

		int min = median - rcses[0];
		int max = rcses[rcses.size()-1] - median;
		int range = std::min(min, max);
		if (!range) {
			range = 1;
		}

		std::vector<RcsInf> rcsmtx;
		std::vector<float> rcstgt;

		for (uint32_t idx : study.children) {
			int rcslog = cl[idx].power;
			if (rcslog < median - range || rcslog > median + range) {
				continue;
			}

			//float rcs = std::pow(10.0, (float)(rcslog - median) / range);
			float rcs = (float)(rcslog - median) / range;
#if defined(WANT_ACTIVATION)
			rcs = std::asin(rcs);
#endif

			RcsInf in;
			in.set(cl[idx], incicl[idx], *this, gidx);

#if defined(WANT_POS) && defined(WANT_RANDOM_POS)
#if !defined(WANT_PENC)
			in.position_xy(0) = nd(mt);
			in.position_xy(1) = nd(mt);
#else
			for (unsigned i = 0; i < G_SPH_NCOEFS/2; i ++) {
				in.position_penc_x(i) = nd(mt);
				in.position_penc_y(i) = nd(mt);
			}
#endif
#endif

#if defined(WANT_INC) && defined(WANT_RANDOM_INC)
#if !defined(WANT_SPH)
			in.incidence_xy(0) = nd(mt);
			in.incidence_xy(1) = nd(mt);
#else
			for (unsigned i = 0; i < G_SPH_NCOEFS; i ++) {
				in.incidence_sph(i) = nd(mt);
			}
#endif
#endif

			rcsmtx.emplace_back(std::move(in));
			rcstgt.emplace_back(rcs);
		}

		//printf("  Ignored %zu / %zu points\n", rcses.size() - rcstgt.size(), rcses.size());

		if (rcstgt.size() < minpoints) {
			//printf("    Noping out of this Gaussian\n");
			continue;
		}

		auto eig_shmtx = Eigen::Map<Eigen::MatrixXf>((float*)rcsmtx.data(), RcsInf::numCoefs(), rcsmtx.size()).transpose();
		auto eig_rcstgt = Eigen::Map<Eigen::VectorXf>(rcstgt.data(), rcstgt.size());

		Vec<RcsInf::numCoefs(),float> gen_coefs = Vec<RcsInf::numCoefs(),float>::Zero();

		//if (gidx==mg) std::cout << eig_shmtx << std::endl;

		auto solver = eig_shmtx.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV);
		if (solver.info() != Eigen::Success) {
			printf("  SVD returned Pifia\n");
			continue;
		}

		gen_coefs.segment(0, eig_shmtx.cols()) = solver.solve(eig_rcstgt);

		//if (gidx==mg) std::cout << "   coefs=[" << gen_coefs.transpose() << "]" << std::endl;
		//if (gidx==mg) std::cout << "   trgts=[" << eig_rcstgt.transpose() << "]" << std::endl;

		Eigen::VectorXf rcs_error = (eig_shmtx*gen_coefs).array().sin().matrix() - eig_rcstgt.array().sin().matrix();

		//if (gidx==mg) std::cout << "   [" << rcs_error.transpose() << "]" << std::endl;

		rcs_scales(0,gidx) = median;
		rcs_scales(1,gidx) = range;
		rcs_coefs.col(gidx) = gen_coefs;

		okgaussians++;
		okpoints += rcs_error.size();
		mrmse += rcs_error.array().square().sum();
	}

	mrmse = okpoints ? std::sqrt(mrmse/okpoints) : -1;

	printf("  RCS FIT    NumG = %zu out of %zu\n", okgaussians, numg);
	printf("             NumP = %zu out of %zu\n", okpoints, cl.size());
	printf("  RCS RMSE = %f\n", mrmse);

}

double GaussianModel::test_rcs(
	RadarCloud const& cl,
	IncidenceCloud const& incicl,
	const char* name
)
{
	auto gm_match = matchup(cl);

	uint32_t total_pt = 0;
	double total_rmse = 0.0;

	uint32_t rejected_due_to_bad_gaussian = 0;
	uint32_t rejected_due_to_no_rcs = 0;
	uint32_t rejected_due_to_outlier = 0;

	for (uint32_t i = 0; i < gm_match.size(); i ++) {
		int32_t gidx = gm_match[i];
		if (gidx < 0) {
			rejected_due_to_bad_gaussian++;
			continue;
		}

		Vecf<2> rcs_scale = rcs_scales.col(gidx);
		if (std::isnan(rcs_scale(0))) {
			rejected_due_to_no_rcs++;
			continue;
		}

		float rcs_real = (cl[i].power - rcs_scale(0)) / rcs_scale(1);
		if (rcs_real < -1.0f || rcs_real > 1.0f) {
			rejected_due_to_outlier++;
			continue;
		}

		RcsInf in;
		in.set(cl[i], incicl[i], *this, gidx);

		float rcs_pred = rcs_coefs.col(gidx).dot(in.map());
#if defined(WANT_ACTIVATION)
		rcs_pred = std::sin(rcs_pred);
#endif
		double err = rcs_pred - rcs_real;

		//printf("  pt[%u] real=%f pred=%f err=%f\n", i, rcs_real, rcs_pred, std::abs(err));

		total_pt ++;
		total_rmse += err*err;
	}

	if (!total_pt) {
		fprintf(stderr, "RCS test: Error: no points\n");
		return -1.0;
	}

	total_rmse = std::sqrt(total_rmse/total_pt);

	fprintf(stderr, "RCS %s: RMSE = %f (%u / %zu points)\n", name, total_rmse, total_pt, cl.size());
	fprintf(stderr, "  Rejected mix: %u / %u / %u\n",
		rejected_due_to_bad_gaussian,
		rejected_due_to_no_rcs,
		rejected_due_to_outlier
	);

	return total_rmse;
}

}
