#include "lambert_conformal_grid.h"
#include "info.h"
#include <functional>
#include <ogr_spatialref.h>

using namespace himan;
using namespace std;

lambert_conformal_grid::lambert_conformal_grid(HPScanningMode theScanningMode, const point& theFirstPoint, size_t ni,
                                               size_t nj, double di, double dj, double orientation,
                                               double standardParallel1, double standardParallel2,
                                               const earth_shape<double>& earthShape, bool firstPointIsProjected,
                                               const std::string& theName)
    : regular_grid(kLambertConformalConic, theScanningMode, di, dj, ni, nj, false, theName)
{
	itsLogger = logger("lambert_conformal_grid");

	if (IsMissing(earthShape.A()) && IsMissing(earthShape.B()))
	{
		itsLogger.Fatal("Cannot create area without knowing earth shape");
		himan::Abort();
	}

	const std::string ref =
	    fmt::format("+proj=lcc +lat_1={} +lat_2={} +lat_0={} +lon_0={} {} +units=m +no_defs +wktext", standardParallel1,
	                standardParallel2, standardParallel1, orientation, earthShape.Proj4String());

	itsSpatialReference = std::unique_ptr<OGRSpatialReference>(new OGRSpatialReference());
	itsSpatialReference->importFromProj4(ref.c_str());

#if GDAL_VERSION_MAJOR > 1
	itsSpatialReference->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
#endif

	CreateCoordinateTransformations(theFirstPoint, firstPointIsProjected);
	itsLogger.Trace(Proj4String());
}

lambert_conformal_grid::lambert_conformal_grid(HPScanningMode theScanningMode, const point& theFirstPoint, size_t ni,
                                               size_t nj, double di, double dj,
                                               std::unique_ptr<OGRSpatialReference> spRef, bool firstPointIsProjected,
                                               const std::string& theName)
    : regular_grid(kLambertConformalConic, theScanningMode, di, dj, ni, nj, false, theName)
{
	itsLogger = logger("lambert_conformal_grid");
	itsSpatialReference = std::move(spRef);

#if GDAL_VERSION_MAJOR > 1
	itsSpatialReference->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
#endif

	CreateCoordinateTransformations(theFirstPoint, firstPointIsProjected);
	itsLogger.Trace(Proj4String());
}

lambert_conformal_grid::lambert_conformal_grid(const lambert_conformal_grid& other) : regular_grid(other)
{
	itsLogger = logger("lambert_conformal_grid");
	itsSpatialReference = std::unique_ptr<OGRSpatialReference>(other.itsSpatialReference->Clone());
	itsLatLonToXYTransformer = std::unique_ptr<OGRCoordinateTransformation>(other.itsLatLonToXYTransformer->Clone());
	itsXYToLatLonTransformer = std::unique_ptr<OGRCoordinateTransformation>(other.itsXYToLatLonTransformer->Clone());
}

void lambert_conformal_grid::CreateCoordinateTransformations(const point& firstPoint, bool firstPointIsProjected)
{
	ASSERT(itsSpatialReference);
	ASSERT(itsSpatialReference->IsProjected());

	auto geogCS = std::unique_ptr<OGRSpatialReference>(itsSpatialReference->CloneGeogCS());

	itsLatLonToXYTransformer = std::unique_ptr<OGRCoordinateTransformation>(
	    OGRCreateCoordinateTransformation(geogCS.get(), itsSpatialReference.get()));
	itsXYToLatLonTransformer = std::unique_ptr<OGRCoordinateTransformation>(
	    OGRCreateCoordinateTransformation(itsSpatialReference.get(), geogCS.get()));

	const auto [fe, fn] = regular_grid::FalseEastingAndNorthing(
	    itsSpatialReference.get(), itsLatLonToXYTransformer.get(), firstPoint, firstPointIsProjected);

	if (fabs(fe) < 1e-4 && fabs(fn) < 1e-4)
	{
		return;
	}

	// Set falsings to the existing spatial reference. Recreating it (with SetLCC) would
	// lose the latitude of origin if it differs from the first standard parallel, and the
	// scale factor of the 1SP variant.
	if (itsSpatialReference->SetProjParm(SRS_PP_FALSE_EASTING, fe) != OGRERR_NONE ||
	    itsSpatialReference->SetProjParm(SRS_PP_FALSE_NORTHING, fn) != OGRERR_NONE)
	{
		itsLogger.Error("Failed to set false easting and northing to LCC projection");
		return;
	}

	itsLatLonToXYTransformer = std::unique_ptr<OGRCoordinateTransformation>(
	    OGRCreateCoordinateTransformation(geogCS.get(), itsSpatialReference.get()));
	itsXYToLatLonTransformer = std::unique_ptr<OGRCoordinateTransformation>(
	    OGRCreateCoordinateTransformation(itsSpatialReference.get(), geogCS.get()));
}

size_t lambert_conformal_grid::Hash() const
{
	vector<size_t> hashes;
	hashes.push_back(Type());
	hashes.push_back(FirstPoint().Hash());
	hashes.push_back(Ni());
	hashes.push_back(Nj());
	hashes.push_back(hash<double>{}(Di()));
	hashes.push_back(hash<double>{}(Dj()));
	hashes.push_back(ScanningMode());
	hashes.push_back(hash<double>{}(Orientation()));
	hashes.push_back(hash<double>{}(StandardParallel1()));
	hashes.push_back(hash<double>{}(StandardParallel2()));
	return boost::hash_range(hashes.begin(), hashes.end());
}

double lambert_conformal_grid::Orientation() const
{
	return itsSpatialReference->GetProjParm(SRS_PP_CENTRAL_MERIDIAN, MissingDouble());
}
bool lambert_conformal_grid::operator!=(const grid& other) const
{
	return !(other == *this);
}
bool lambert_conformal_grid::operator==(const grid& other) const
{
	const lambert_conformal_grid* g = dynamic_cast<const lambert_conformal_grid*>(&other);

	if (g)
	{
		return EqualsTo(*g);
	}

	return false;
}

bool lambert_conformal_grid::EqualsTo(const lambert_conformal_grid& other) const
{
	if (!regular_grid::EqualsTo(other))
	{
		return false;
	}

	if (!itsSpatialReference->IsSame(other.itsSpatialReference.get()))
	{
		itsLogger.Trace("Areas are not equal");
		return false;
	}

	return true;
}

unique_ptr<grid> lambert_conformal_grid::Clone() const
{
	return unique_ptr<grid>(new lambert_conformal_grid(*this));
}

ostream& lambert_conformal_grid::Write(std::ostream& file) const
{
	regular_grid::Write(file);

	file << "__itsOrientation__ " << Orientation() << endl
	     << "__itsStandardParallel1__ " << StandardParallel1() << endl
	     << "__itsStandardParallel2__ " << StandardParallel2() << endl;

	return file;
}

double lambert_conformal_grid::StandardParallel1() const
{
	// 1SP variant has a single standard parallel, the latitude of origin
	if (IsOneStandardParallel())
	{
		return itsSpatialReference->GetProjParm(SRS_PP_LATITUDE_OF_ORIGIN, 0.0);
	}
	return itsSpatialReference->GetProjParm(SRS_PP_STANDARD_PARALLEL_1, 0.0);
}
double lambert_conformal_grid::StandardParallel2() const
{
	if (IsOneStandardParallel())
	{
		return itsSpatialReference->GetProjParm(SRS_PP_LATITUDE_OF_ORIGIN, 0.0);
	}
	return itsSpatialReference->GetProjParm(SRS_PP_STANDARD_PARALLEL_2, 0.0);
}
bool lambert_conformal_grid::IsOneStandardParallel() const
{
	const char* proj = itsSpatialReference->GetAttrValue("PROJECTION");
	return proj != nullptr && std::string(proj) == SRS_PT_LAMBERT_CONFORMAL_CONIC_1SP;
}

double lambert_conformal_grid::Cone() const
{
	const double sp1 = StandardParallel1(), sp2 = StandardParallel2();

	if (fabs(sp1 - sp2) < 0.0001)
	{
		return sin(fabs(sp1) * constants::kDeg);
	}

	return (log(cos(sp1 * constants::kDeg)) - log(cos(sp2 * constants::kDeg))) /
	       (log(tan((90 - fabs(sp1)) * constants::kDeg * 0.5)) - log(tan(90 - fabs(sp2)) * constants::kDeg * 0.5));
}
