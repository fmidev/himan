/**
 * @file   interpolate.h
 *
 */

#ifndef INTERPOLATE_H
#define INTERPOLATE_H

#include "info.h"
#include "latitude_longitude_grid.h"
#include "plugin_configuration.h"
#include "reduced_gaussian_grid.h"

#ifndef __NVCC__
#include <Eigen/SparseCore>
#include <mutex>
#include <variant>
#endif

namespace himan
{
namespace interpolate
{
#ifndef __NVCC__

/**
 * @brief matrix_interpolation provides grid to grid interpolation
 * through solving linear equations A*x = y
 * where:
 *   source data => x
 *   target data => y
 * and A containing the linear coefficients to interpolate data
 * from source grid to target grid.
 *
 * @example (using Einstein convention)
 * For a single grid point in target grid problem can be expressed as:
 *   Y = W[1]*X[1] + W[2]*X[2] + ... + W[N-1]*X[N-1] + W[N]*X[N]
 * or
 *   Y = W[i]*X[i]
 * where W[i] denotes the Weight applied to the value X[i] at location i
 * on the source grid.
 *
 * applied to all points in target grid
 *   Y[j] = W[i,j]*X[i]
 * with i denotin source locations and j target locations
 */

template <typename T>
class matrix_interpolation
{
   public:
	matrix_interpolation() = default;
	matrix_interpolation(grid& source, grid& target, HPInterpolationMethod method);
	void Interpolate(base<T>& source, base<T>& target);
	size_t SourceSize() const;
	size_t TargetSize() const;

   private:
	Eigen::SparseMatrix<T, Eigen::RowMajor> itsInterpolation;
};

template class matrix_interpolation<double>;
template class matrix_interpolation<float>;

/**
 * @brief stencil_interpolation is for methods whose weights depend on the data (pchip):
 * instead of a matrix the position of each target point in source grid index space is
 * stored, and the weights are computed from the source values around it at each call.
 */

template <typename T>
class stencil_interpolation
{
   public:
	stencil_interpolation(grid& source, grid& target);
	void Interpolate(base<T>& source, base<T>& target) const;
	size_t SourceSize() const
	{
		return itsSourceNi * itsSourceNj;
	}
	size_t TargetSize() const
	{
		return itsSourceXY.size();
	}

   private:
	std::vector<point> itsSourceXY;
	size_t itsSourceNi = 0;
	size_t itsSourceNj = 0;
	bool itsWrapX = false;  // source is a global lat-lon grid: x neighbours wrap around
};

template class stencil_interpolation<double>;
template class stencil_interpolation<float>;

/**
 * @brief area_interpolation holds the interpolation implementation selected by the method
 */

template <typename T>
class area_interpolation
{
   public:
	area_interpolation() = default;
	area_interpolation(grid& source, grid& target, HPInterpolationMethod method)
	{
		if (method == kPchip)
			itsImpl.template emplace<stencil_interpolation<T>>(source, target);
		else
			itsImpl.template emplace<matrix_interpolation<T>>(source, target, method);
	}
	void Interpolate(base<T>& source, base<T>& target)
	{
		std::visit([&](auto& impl) { impl.Interpolate(source, target); }, itsImpl);
	}
	size_t SourceSize() const
	{
		return std::visit([](const auto& impl) { return impl.SourceSize(); }, itsImpl);
	}
	size_t TargetSize() const
	{
		return std::visit([](const auto& impl) { return impl.TargetSize(); }, itsImpl);
	}

   private:
	std::variant<matrix_interpolation<T>, stencil_interpolation<T>> itsImpl;
};

template class area_interpolation<double>;
template class area_interpolation<float>;

/**
 * @brief interpolator is a cache that holds area_interpolation instances
 * once calculated and offers an interface to access the interpolation from
 * grid to grid. Interpolations are cached based on unique hash values computed
 * from unique grid identifiers and interpolation method.
 */

template <typename T>
class interpolator
{
   public:
	static bool Insert(const base<T>& source, const base<T>& target, HPInterpolationMethod method);
	bool Interpolate(base<T>& source, base<T>& target, HPInterpolationMethod method);

   private:
	static std::mutex interpolatorAccessMutex;
	static std::map<size_t, area_interpolation<T>> cache;
};
template class interpolator<double>;
template class interpolator<float>;

#endif

template <typename T>
bool InterpolateArea(const grid* baseGrid, std::shared_ptr<info<T>> source);

template <typename T>
bool Interpolate(const grid* baseGrid, const std::vector<std::shared_ptr<info<T>>>& infos);

bool IsVectorComponent(const std::string& paramName);

HPInterpolationMethod InterpolationMethod(const std::string& paramName, HPInterpolationMethod interpolationMethod);

template <typename T>
void RotateVectorComponents(const grid* from, const grid* to, himan::info<T>& U, himan::info<T>& V, bool useCuda);

template <typename T>
void RotateVectorComponentsCPU(const grid* from, const grid* to, himan::matrix<T>& U, himan::matrix<T>& V);

#ifdef HAVE_CUDA
template <typename T>
void RotateVectorComponentsGPU(const grid* from, const grid* to, himan::matrix<T>& U, himan::matrix<T>& V,
                               cudaStream_t& stream, T* d_u, T* d_v, double* d_lon);
#endif

bool IsSupportedGridForRotation(HPGridType type);

/**
 * @brief Provide the non-zero weights and corresponding indices for a
 * single target point from a source grid using bilinear interpolation
 *
 * If point lies outside grid weight will be Missing Value
 */

template <typename T>
std::pair<std::vector<size_t>, std::vector<T>> InterpolationWeights(reduced_gaussian_grid& source, point target);

template <typename T>
std::pair<std::vector<size_t>, std::vector<T>> InterpolationWeights(const regular_grid& source, const point& target);

template <typename T>
std::vector<std::pair<std::vector<size_t>, std::vector<T>>> InterpolationWeights(const regular_grid& source,
                                                                                 const std::vector<point>& targets);

/**
 * @brief Monotone piecewise cubic Hermite (PCHIP, Fritsch & Carlson 1980) interpolation
 * between p0 and p1 at fraction t, with uniform spacing.
 *
 * Properties:
 * - passes through the source values
 * - no overshoot: the result is always between p0 and p1, so no new maxima,
 *   minima or negative values are created
 * - peaks are kept: at a local maximum or minimum the slope is zero
 * - smooth: the slope is continuous across source points (unlike bilinear)
 * - linear data is reproduced exactly
 * - not linear in the data (the weights depend on the values), so the total
 *   over an area is not exactly preserved
 *
 * pm (point before p0) and p2 (point after p1) give the slopes; either can be missing,
 * then a one-sided slope is used. Missing if p0 or p1 is missing, except
 * at t=0 and t=1 where the result is p0 and p1.
 */

double Pchip(double pm, double p0, double p1, double p2, double t);

/**
 * @brief Provide the nearest point index for a single target point with weight 1.0
 *
 * If point lies outside grid weight will be MissingValue
 */

template <typename T>
std::pair<size_t, T> NearestPoint(reduced_gaussian_grid& source, point target);

template <typename T>
std::pair<size_t, T> NearestPoint(const regular_grid& source, const point& target);

template <typename T>
std::vector<std::pair<size_t, T>> NearestPoint(const regular_grid& source, const std::vector<point>& targets);
}
}

#endif /* INTERPOLATE_H */
