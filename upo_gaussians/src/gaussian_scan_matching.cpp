#include "gaussian_scan_matching.hpp"
#include <chrono>
#include "correction.hpp"

namespace upo_gaussians {

namespace detail {

IcgContext::IcgContext(
	AnyCloudIn cl,
	GaussianModel const& model,
	Pose const& init_pose,
	PoseArray const& particles,
	Eigen::Index rcs_index
) :
	m_gm{model},
	m_initPose{init_pose},
	m_numPoints{(uint32_t)cl.cols()},
	m_numGaussians{(uint32_t)model.size()},
	m_numParticles{(uint32_t)particles.rows()},
	m_numBlocks{(m_numPoints + UPO_CUDA_NUM_THREADS - 1) / UPO_CUDA_NUM_THREADS}
{
	m_partidx.reserve(m_numParticles);
	m_points.reserve(m_numPoints);
	for (uint32_t i = 0; i < m_numPoints; i ++) {
		m_points[i].segment<3>(0) = cl.col(i).segment<3>(0);
	}

	if (rcs_index >= 0 && model.has_rcs()) {
		m_pointRcs.resize(m_numPoints);
		m_pointRcs = cl.row(rcs_index).transpose();
	}

	Pose inv_pose = init_pose.inverse();

	m_g_centers.reserve(m_numGaussians);
	m_g_invscale.reserve(m_numGaussians);
	m_g_invrot.reserve(m_numGaussians);
	for (uint32_t i = 0; i < m_numGaussians; i ++) {
		m_g_centers[i].segment<3>(0) = (inv_pose*model.centers.col(i)).cast<float>();
		m_g_invscale[i].segment<3>(0) = (-model.log_scales.col(i).array()).exp().matrix().cast<float>();
		m_g_invrot[i] = (Quat{inv_pose.rotation()}*model.quats(i)).conjugate().cast<float>();
	}

	m_T_tran.reserve(m_numParticles);
	m_T_rot.reserve(m_numParticles);
	for (uint32_t i = 0; i < m_numParticles; i ++) {
		m_T_tran[i].segment<3>(0) = particles(i).translation().cast<float>();
		m_T_rot[i] = Quat(particles(i).rotation()).cast<float>();
	}

	m_matchups.reserve(m_numPoints*m_numParticles);
	m_sum_reduce_temp.reserve(m_numBlocks*m_numParticles);
}

std::pair<size_t,double> IcgContext::matchup(float max_mahal)
{
	cuda_matchupP2G();
	cudaDeviceSynchronize();
	m_disabledParticles |= m_convergedParticles;

	size_t best_particle = 0;
	double best_sqmahal = 0.0;

	for (uint32_t i = 0; i < m_numParticles; i ++) {
		MatchOutd out = { 0.0, 0 };
		for (size_t j = 0; j < m_numBlocks; j ++) {
			auto& in = sr_matchOut()[j + m_numBlocks*i];
			float mahal = sqrt(double(in.sqmahal));
			if (mahal > max_mahal) {
				mahal = max_mahal;
			}

			out.sqmahal += mahal;
			out.matches += in.matches;
		}

		if (i == 0 || out.sqmahal < best_sqmahal) {
			best_particle = i;
			best_sqmahal = out.sqmahal;
		}
	}

	return { best_particle, best_sqmahal / m_numPoints };
}

void IcgContext::iteration(float mahal_thresh, double min_change_rot, double min_change_tran, double rcs_weight)
{
	double max_sqmahal = double(mahal_thresh)*mahal_thresh;

	Quat auxrot = Quat{m_initPose.rotation()};

	for (size_t i = 0; i < m_numParticles; i ++) {
		if (is_converged(i)) {
			continue;
		}

		Mat<6> H = Mat<6>::Zero();
		Vec<6> b = Vec<6>::Zero();

		Mat<6> H_rcs = Mat<6>::Zero();
		Vec<6> b_rcs = Vec<6>::Zero();

		Matchup const* matchups = &m_matchups[i*m_numPoints];

		//printf("  # for particle %zu\n", i);

		Quat T_rot = m_T_rot[i].cast<double>();
		Vec<3> T_tran = m_T_tran[i].head<3>().cast<double>();

		unsigned num_rcs_points = 0;

		for (size_t j = 0; j < m_numPoints; j ++) {
			int32_t gid = matchups[j].gidx;
			if (gid < 0) {
				continue;
			}

			double sqmahal = matchups[j].sqmahal;
			double factor = 1.0;
			if (sqmahal > max_sqmahal) {
				factor = max_sqmahal/sqmahal;
			}

			Vec<3> radar_point = m_points[j].head<3>().cast<double>();
			Vec<3> transed_point = T_rot*radar_point + T_tran;

			Vec<3> g_center = m_g_centers[gid].head<3>().cast<double>();
			Vec<3> g_invscale = m_g_invscale[gid].head<3>().cast<double>();
			Quat g_invrot = m_g_invrot[gid].cast<double>();

			Mat<3> M = g_invscale.asDiagonal() * g_invrot.toRotationMatrix();
			Mat<3> P = M.transpose() * M;

			Mat<3,6> J;
			J.block<3,3>(0,0).setIdentity();
			J.block<3,3>(0,3) = -skewsym(transed_point);

			H += factor * J.transpose() * P * J;
			b += factor * J.transpose() * P * (transed_point - g_center);

			if (m_pointRcs.size()) {
				Vecf<2> rcs_scale = m_gm.rcs_scales.col(gid);
				if (std::isnan(rcs_scale(0))) {
					continue;
				}

				//double real_rcs = std::pow(10.0, (m_pointRcs(j) - rcs_scale)/10.0);
				double real_rcs = (m_pointRcs(j) - rcs_scale(0)) / rcs_scale(1);
				if (real_rcs < -1.0 || real_rcs > 1.0) {
					continue;
				}

				Vec<6> rcs_grad;
				double pred_rcs = GaussianModel::rcs_gradient(radar_point, g_center, m_gm.rcs_coefs_for(gid), T_tran, T_rot, auxrot, rcs_grad);

				double rcs_residual = pred_rcs - real_rcs;

//#define WANT_ROBUST_RCS
#ifdef WANT_ROBUST_RCS
				double rcs_cost = rcs_residual*rcs_residual;

				auto rho = detail::cauchy_loss(rcs_cost, 1.0);
				//auto rho = detail::tanh_loss(rcs_cost);
				//printf("  RCS cost=%f rho=%f\n", rcs_cost, rho(0));

				detail::Corrector cor{rcs_cost, rho};
				cor.correct_gradient(rcs_grad, rcs_residual);
				cor.correct_residual(rcs_residual);
#endif

				//std::cout << "    SMRCS grad=" << rcs_grad.transpose() << std::endl;
				//std::cout << "      RCS real=" << real_rcs << "; pred=" << pred_rcs << std::endl;
				H_rcs += rcs_grad * rcs_grad.transpose();
				//H_rcs += Mat<6>::Identity();
				b_rcs += rcs_grad * rcs_residual;

				num_rcs_points++;
			}
		}

		H /= double(m_numPoints);
		b /= double(m_numPoints);

		if (num_rcs_points) {
			H_rcs /= num_rcs_points;
			b_rcs /= num_rcs_points;

			for (unsigned i = 0; i < 3; i ++) {
				H_rcs.row(i).setZero();
				H_rcs.col(i).setZero();
				H_rcs(i,i) = 1;
				b_rcs(i) = 0;
			}

			double geo_weight = 1.0 - rcs_weight;
			H = geo_weight*H + rcs_weight*H_rcs;
			b = geo_weight*b + rcs_weight*b_rcs;
		}


		Vec<6> change = H.ldlt().solve(-b);
		//std::cout << "  change = [" << change.transpose() << "]" << std::endl;

		Vec<3> ch_tran = change.head<3>();
		Vec<3> ch_rot_so3 = change.tail<3>();
		Quat ch_rot = so3_exp(ch_rot_so3);

		m_T_rot[i] = (ch_rot*T_rot).cast<float>();
		m_T_tran[i].head<3>() = (ch_rot*T_tran + ch_tran).cast<float>();

		if (ch_tran.norm() <= min_change_tran && ch_rot_so3.norm() <= min_change_rot) {
			m_convergedParticles |= UINT64_C(1) << i;
		}

		for (size_t j = 0; j < i; j ++) {
			Vec<3> diff_t = (m_T_tran[j].head<3>() - m_T_tran[i].head<3>()).cast<double>();
			Vec<3> diff_r = so3_log((m_T_rot[i].conjugate()*m_T_rot[j]).cast<double>());
			if (diff_t.norm() <= min_change_tran && diff_r.norm() <= min_change_rot) {
				m_convergedParticles |= UINT64_C(1) << i;
				break;
			}
		}
	}
}

}

std::vector<int32_t> GaussianModel::matchup(
	AnyCloudIn cl,
	float max_mahal
)
{
	PoseArray pa;
	pa.resize(1);
	pa(0) = Pose::Identity();
	detail::IcgContext icg{cl, *this, pa(0), pa};
	icg.matchup(max_mahal);

	float sqmahal = max_mahal*max_mahal;

	std::vector<int32_t> ret((size_t)cl.cols());
	for (size_t i = 0; i < ret.size(); i ++) {
		auto& mup = icg.matchup_for(i);
		ret[i] = mup.sqmahal <= sqmahal ? mup.gidx : -1;
	}

	return ret;
}

bool GaussianModel::match(
	MatchResults& out,
	AnyCloudIn cl,
	Pose const& init_pose,
	PoseArray const& init_particles,
	MatchParams const& p,
	Eigen::Index rcs_idx,
	RcsMatchParams const* rcsp
)
{
	if ((rcs_idx < 3) != !rcsp || rcs_idx >= cl.rows()) {
		return false;
	}

	detail::IcgContext icg{cl, *this, init_pose, init_particles, rcs_idx};
	size_t iter = 0;
	std::pair<size_t, double> best_so_far;

	icg.matchup(p.mahal_thresh);

	do {
		iter ++;
		icg.iteration(p.mahal_thresh, p.min_change_rot, p.min_change_tran, rcsp ? rcsp->rcs_weight : 0.0);
		best_so_far = icg.matchup(p.mahal_thresh);
	} while (iter < p.max_iters && icg.num_converged_particles() < icg.num_particles());

	auto [ best_particle, best_score ] = best_so_far;
	if (!icg.is_converged(best_particle)) {
		return false;
	}

	out.pose = icg.particle(best_particle);
	out.score = best_score;
	return true;
}

}
