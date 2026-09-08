#pragma once
#include "types.hpp"
#include "radar.hpp"

namespace upo_gaussians {

	namespace detail {

		struct GaussianFitParams {
			uint32_t max_gaussians  = 4096;
			uint32_t points_per_g   = 16;
			double   initial_scale  = 1.0;
			double   min_scale      = 0.05;
			double   disc_thickness = 0.15;
			uint16_t num_threads    = 4;
			bool     verbose        = false;
		};

		struct GaussianRcsParams {
			double   db_thresh      = 10.0;
			uint16_t min_ppg        = 16;
			bool     use_incident   = false;
		};

		struct GaussianMatchParams {
			uint32_t max_iters       = 20;
			float    mahal_thresh    = 4.0f;
			double   min_change_tran = 0.05;
			double   min_change_rot  = 1.0*M_TAU/360.0;
		};

		struct GaussianRcsMatchParams {
			double   rcs_weight      = 0.25;
		};

		struct GaussianMatchResults {
			Pose     pose;
			double   score;
		};

		inline PoseArray default_swarm() {
			PoseArray ret;
			ret.resize(1);
			ret(0) = Pose::Identity();
			return ret;
		}

	}

	struct GaussianModel {
		using FitParams    = detail::GaussianFitParams;
		using RcsParams    = detail::GaussianRcsParams;
		using MatchParams  = detail::GaussianMatchParams;
		using RcsMatchParams = detail::GaussianRcsMatchParams;
		using MatchResults = detail::GaussianMatchResults;

		VecArray<3> centers;
		VecArray<3> log_scales;
		QuatArray   quats;

		VecArray<2,             float> rcs_scales;
		VecArray<Eigen::Dynamic,float> rcs_coefs;

		Eigen::Index size() const {
			return centers.cols();
		}

		bool has_rcs() const {
			return rcs_scales.cols() != 0;
		}

		auto quats_array() {
			return Eigen::Map<VecArray<4>>{ quats.data()->coeffs().data(), Eigen::NoChange, quats.rows() };
		}

		auto quats_array() const {
			return Eigen::Map<VecArray<4> const>{ quats.data()->coeffs().data(), Eigen::NoChange, quats.rows() };
		}

		void transform(Pose const& pose) {
			for (Eigen::Index i = 0; i < size(); i ++) {
				centers.col(i) = pose*centers.col(i);
				quats(i) = pose.rotation()*quats(i);
				quats(i).normalize();
			}
		}

		Vec<3> map2g(size_t gidx, Vec<3> const& p) const {
			return (-log_scales.col(gidx)).array().exp()*(quats(gidx).conjugate()*(p - centers.col(gidx))).array();
		}

		void fit(AnyCloudIn cl, FitParams const& p);
		void fit_server(AnyCloudIn cl, FitParams const& p);
		void fit_ablation(AnyCloudIn cl);

		std::vector<int32_t> matchup(AnyCloudIn cl, float max_mahal);

		void fit_rcs(RadarCloud const& cl, IncidenceCloud const& incicl, RcsParams const& p = RcsParams{});
		double test_rcs(RadarCloud const& cl, IncidenceCloud const& incicl, const char* name = "test");

		void save(const char* fname) const;
		bool load(const char* fname);

		bool match(
			MatchResults& out,
			AnyCloudIn cl,
			Pose const& init_pose,
			PoseArray const& init_particles,
			MatchParams const& p,
			Eigen::Index rcs_idx = -1,
			RcsMatchParams const* rcsp = nullptr
		);

		template <typename PointType>
		void fit(pcl::PointCloud<PointType> const& cl, FitParams const& p = FitParams{}) {
			fit(cl.getMatrixXfMap(), p);
		}

		template <typename PointType>
		void fit_server(pcl::PointCloud<PointType> const& cl, FitParams const& p = FitParams{}) {
			fit_server(cl.getMatrixXfMap(), p);
		}

		template <typename PointType>
		void fit_ablation(pcl::PointCloud<PointType> const& cl) {
			fit_ablation(cl.getMatrixXfMap());
		}

		template <typename PointType>
		std::vector<int32_t> matchup(pcl::PointCloud<PointType> const& cl, float max_mahal = 100.0f) {
			return matchup(cl.getMatrixXfMap(), max_mahal);
		}

		template <typename PointType>
		bool match(
			MatchResults& out,
			pcl::PointCloud<PointType> const& cl,
			Pose const& init_pose = Pose::Identity(),
			PoseArray const& init_particles = detail::default_swarm(),
			MatchParams const& p = MatchParams{}
		) {
			return match(out, cl.getMatrixXfMap(), init_pose, init_particles, p);
		}

		bool match_rcs(
			MatchResults& out,
			RadarCloud const& cl,
			Pose const& init_pose = Pose::Identity(),
			PoseArray const& init_particles = detail::default_swarm(),
			MatchParams const& p = MatchParams{},
			RcsMatchParams const& rcsp = RcsMatchParams{}
		) {
			return match(out, cl.getMatrixXfMap(), init_pose, init_particles, p,
				offsetof(RadarPoint,power)/sizeof(float), &rcsp);
		}

		using RcsCoefRef = Eigen::Map<Eigen::VectorXf const>;

		RcsCoefRef rcs_coefs_for(Eigen::Index gidx) const {
			return RcsCoefRef(rcs_coefs.col(gidx).data(), rcs_coefs.rows());
		}

		static double rcs_gradient(
			Vec<3> const& radar_point,
			Vec<3> const& g_center,
			RcsCoefRef g_rcscoefs,
			Vec<3> const& r_pos,
			Quat const& r_rot,
			Quat const& r_auxrot,
			Vec<6>& out_grad
		);
	};

}
