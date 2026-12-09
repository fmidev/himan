#include "grib.h"
#include "NFmiGrib.h"
#include "file_accessor.h"
#include "filename.h"
#include "geostationary_grid.h"
#include "grid.h"
#include "grid_cache.h"
#include "lambert_conformal_grid.h"
#include "latitude_longitude_grid.h"
#include "logger.h"
#include "plugin_factory.h"
#include "producer.h"
#include "reduced_gaussian_grid.h"
#include "s3.h"
#include "stereographic_grid.h"
#include "timer.h"
#include "transverse_mercator_grid.h"
#include "util.h"
#include <algorithm>
#include <filesystem>
#include <ogr_spatialref.h>
#include <regex>

using namespace std;
using namespace himan;
using namespace himan::plugin;

#include "radon.h"

#include "cuda_helper.h"
#include "packed_data.h"

#define BitMask1(i) (1u << i)

#ifndef BitTest
#define BitTest(n, i) !!((n) & BitMask1(i))
#endif

std::string GetParamNameFromGribShortName(const std::string& paramFileName, const std::string& shortName);
void UnpackBitmap(const unsigned char* __restrict__ bitmap, int* __restrict__ unpacked, size_t len, size_t unpackedLen);

static mutex singleGribMessageCounterMutex, mapModificationMutex;
static map<string, std::mutex> singleGribMessageCounterMap;

double ApplyScaling(long val, long exp)
{
	double dval = static_cast<double>(val);
	if (exp == 0)
	{
		return dval;
	}

	return dval * std::pow(10., static_cast<double>(exp));
}

long DetermineProductDefinitionTemplateNumber(long agg, long proc, long ftype)
{
	// Determine which code table to use to represent our data
	// We have four options:
	//
	//  aggregation | processing
	//  ------------+-----------
	//       0      |     0
	//       0      |     1
	//       1      |     0
	//       1      |     1

	using namespace himan;

	long templateNumber = 0;  // default: No aggregation, no processing

	if (agg == kUnknownAggregationType && proc == kUnknownProcessingType)
	{
		// Case 1: No aggregation, no processing, for example T-K

		templateNumber = 0;  // Analysis or forecast at a horizontal level or in a horizontal layer at a point in time

		if (ftype == kEpsPerturbation || ftype == kEpsControl)
		{
			templateNumber = 1;  // Individual ensemble forecast, control and perturbed, at a horizontal level or in
			                     // a horizontal layer at a point in time
		}
	}
	else if (agg == kUnknownAggregationType && proc != kUnknownProcessingType)
	{
		// Case 2: not aggregated, but processed, for example F50-T-K

		switch (proc)
		{
			default:
				templateNumber = 2;  // Derived forecasts based on all ensemble members at a horizontal level or in
				                     // a horizontal layer at a point in time.
				break;
			case kProbabilityGreaterThan:
			case kProbabilityLessThan:
			case kProbabilityGreaterThanOrEqual:
			case kProbabilityLessThanOrEqual:
			case kProbabilityBetween:
			case kProbabilityEquals:
			case kProbabilityNotEquals:
			case kProbabilityEqualsIn:
			case kAreaProbabilityGreaterThan:
			case kAreaProbabilityLessThan:
			case kAreaProbabilityGreaterThanOrEqual:
			case kAreaProbabilityLessThanOrEqual:
			case kAreaProbabilityBetween:
			case kAreaProbabilityEquals:
			case kAreaProbabilityNotEquals:
			case kAreaProbabilityEqualsIn:
				// probabilities
				templateNumber =
				    5;  // Probability forecasts at a horizontal level or in a horizontal layer at a point in time
				break;

			case kFractile:
				templateNumber =
				    6;  //  Percentile forecasts at a horizontal level or in a horizontal layer at a point in time
				break;
			case kProbability:
				// A non-ensemble based probability product
				templateNumber = (ftype == kEpsPerturbation || ftype == kEpsControl) ? 1 : 0;
				break;
		}
	}
	else if (agg != kUnknownAggregationType && proc == kUnknownProcessingType)
	{
		// Case 3: aggregated, but not processed, for example RR-1-H

		templateNumber = 8;  // Average, accumulation, extreme values or other statistically processed values
		                     // at a horizontal level or in a horizontal layer in a continuous or
		                     // non-continuous time interval

		if (ftype == kEpsPerturbation || ftype == kEpsControl)
		{
			templateNumber = 11;  // Individual ensemble forecast, control and perturbed, at a horizontal level or
			                      // in a horizontal layer, in a continuous or non-continuous time interval.
		}
	}
	else if (agg != kUnknownAggregationType && proc != kUnknownProcessingType)
	{
		// Case 4: aggregated and processed, for example PROB-RR-1

		switch (proc)
		{
			default:
				templateNumber = 12;  // Derived forecasts based on all ensemble members at a horizontal level or in a
				                      // horizontal layer, in a continuous or non-continuous interval
				break;
			case kProbabilityGreaterThan:
			case kProbabilityLessThan:
			case kProbabilityGreaterThanOrEqual:
			case kProbabilityLessThanOrEqual:
			case kProbabilityBetween:
			case kProbabilityEquals:
			case kProbabilityNotEquals:
			case kProbabilityEqualsIn:
			case kAreaProbabilityGreaterThan:
			case kAreaProbabilityLessThan:
			case kAreaProbabilityGreaterThanOrEqual:
			case kAreaProbabilityLessThanOrEqual:
			case kAreaProbabilityBetween:
			case kAreaProbabilityEquals:
			case kAreaProbabilityNotEquals:
			case kAreaProbabilityEqualsIn:
				// probabilities
				templateNumber = 9;  //  Probability forecasts at a horizontal level or in a horizontal layer in a
				                     //  continuous or non-continuous time interval
				break;
			case kFractile:
				templateNumber = 10;  // Percentile forecasts at a horizontal level or in a horizontal layer in a
				                      // continuous or non-continuous time interval
				break;
			case kProbability:
				// A non-ensemble based probability product
				templateNumber = (ftype == kEpsPerturbation || ftype == kEpsControl) ? 11 : 8;
				break;
		}
	}

	return templateNumber;
}

template <typename T>
long DetermineBitsPerValue(const vector<T>& values, int precision)
{
	/*
	 * Calculate the minimum amount of bits required to represent the data in the precision specified.
	 * We calculate the number manually here because if we let grib_api do it it leads to the data
	 * being packed twice:
	 * - first time with 24 bits when we set the data array (grib_set_double_array(...))
	 * - second time when we request precision change (grib_set_long(changeDecimalPrecision, ...))
	 */

	himan::logger log("grib");

	int bitsPerValue = 24;  // default if no precision is set

	if (precision == himan::kHPMissingInt)
	{
		return bitsPerValue;
	}

	// https://www.wmo.int/pages/prog/www/WDM/Guides/Guide-binary-2.html

	// define manual minmax search as std::minmax_element uses std::less
	// for comparison which does not work well with nan
	T min = himan::MissingValue<T>(), max = himan::MissingValue<T>();

	for (const auto& v : values)
	{
		// man fmin:
		// "If one argument is a NaN, the other argument is returned."
		min = fmin(min, v);
		max = fmax(max, v);
	}

	// Required scale value to reach wanted precision
	const T D = static_cast<T>(std::pow(10, precision));

	// Range of scaled data, ie the largest value we must be able to write
	const int range = static_cast<int>(ceil(D * max - D * min));

	if (himan::IsMissing(min) || himan::IsMissing(max) || range == 0)
	{
		// static grid (max == min)
		bitsPerValue = 0;
	}
	else
	{
		// Number of bits required to represent the largest value
		// Range is incremented with one because we have to able to encode
		// value zero also. For example if range=4 and precision=0, possible values
		// are 0,1,2,3,4 --> 3 bits are required.

		bitsPerValue = static_cast<int>(ceil(log2(range + 1)));
	}

	// Fallback if the calculation above fails
	if (bitsPerValue < 0 || bitsPerValue > 24)
	{
		log.Error(fmt::format("Bits per value calculation failed for precision={}, defaulting to 24", precision));
		log.Trace(fmt::format("D={} min={} max=p{} range={}", D, min, max, range));
		bitsPerValue = 24;
	}

	return bitsPerValue;
}

template <>
long DetermineBitsPerValue(const vector<short>& values, int precision)
{
	auto mm = std::minmax_element(values.begin(), values.end());
	const int range = *mm.second - *mm.first;
	if (range == 0)
		return 0;

	return static_cast<int>(ceil(log2(range + 1)));
}

template <>
long DetermineBitsPerValue(const vector<unsigned char>& values, int precision)
{
	return 8;
}

template <typename T>
void EncodePrecipitationFormToGrib2(vector<T>& arr)
{
	for (auto& val : arr)
	{
		if (himan::IsMissing(val))
			continue;

		switch (static_cast<int>(val))
		{
			// rain
			case 1:
				break;
			// drizzle
			case 0:
				val = 11;
				break;
			// sleet
			case 2:
				val = 7;
				break;
			// snow
			case 3:
				val = 5;
				break;
			// freezing drizzle
			case 4:
				val = 12;
				break;
			// freezing rain
			case 5:
				val = 3;
				break;
			// graupel
			case 6:
				val = 9;
				break;
			// snow pellet
			case 7:
				val = 13;
				break;
			// ice pellet
			case 8:
				break;
			default:
				throw runtime_error(fmt::format("Unknown precipitation form: {}", val));
		}
	}
}

template <typename T>
void DecodePrecipitationFormFromGrib2(vector<T>& arr)
{
	bool issueWarning(false);

	for (auto& val : arr)
	{
		if (himan::IsMissing(val))
			continue;

		switch (static_cast<int>(val))
		{
			// reserved
			case 0:
				val = MissingValue<T>();
				break;
			// rain
			case 1:
				break;
			// drizzle
			case 11:
				val = 0.;
				break;
			// sleet
			case 7:
				val = 2.;
				break;
			// snow
			case 5:
			case 6:
				val = 3.;
				break;
			// freezing drizzle
			case 12:
				val = 4.;
				break;
			// freezing rain
			case 3:
				val = 5.;
				break;
			// graupel
			case 9:
				val = 6;
				break;
			// snow pellet
			case 13:
				val = 7;
				break;
			// ice pellet
			case 8:
				break;
			case 2:   // thunderstorm
			case 4:   // mixed/ice
			case 10:  // hail
				val = MissingValue<T>();
				issueWarning = true;
				break;
			default:
				throw runtime_error(fmt::format("Unknown precipitation form: {}", val));
		}
	}
	if (issueWarning)
	{
		himan::logger logr("grib");
		logr.Warning(
		    "Encountered unsupported precipitation form values when decoding data (2, 4 or 10). These values have been "
		    "removed from data");
	}
}

// Precipitation form parameters (PRECFORM-N, PRECFORM2-N, ...) are stored in GRIB2 using WMO code table 4.201
bool IsPrecipitationForm(const string& paramName)
{
	static const regex pfRegex("^PRECFORM[0-9]*-N");
	return regex_search(paramName, pfRegex);
}

himan::time_duration DurationFromTimeRange(long unitOfTimeRange)
{
	using namespace himan;

	switch (unitOfTimeRange)
	{
		case 1:
			return ONE_HOUR;
		case 10:
			return THREE_HOURS;
		case 11:
			return SIX_HOURS;
		case 12:
			return TWELVE_HOURS;
		case 0:
			return time_duration("00:01:00");
		case 254:
		case 13:
			return FIFTEEN_MINUTES;
		case 14:
			return time_duration("00:30:00");
		case -999:
			return time_duration();
		default:
			throw invalid_argument("Unsupported unit of time range: " + to_string(unitOfTimeRange));
	}
}

grib::grib()
{
	itsLogger = logger("grib");
}

// Smallest grib scale factor (max 2: scaled value is 32 bits) that represents value exactly, so that fractional
// earth axes (e.g. MSG b=6356583.8) are not truncated while whole-metre axes are written as before
long EarthAxisScaleFactor(double value)
{
	long scale = 0;
	while (scale < 2 && fabs(value * pow(10., scale) - round(value * pow(10., scale))) > 1e-6)
	{
		scale++;
	}
	return scale;
}

void WriteAreaAndGrid(NFmiGribMessage& message, const shared_ptr<himan::grid>& grid, const producer& prod)
{
	const long edition = message.Edition();
	HPScanningMode scmode = kUnknownScanningMode;

	auto firstGridPoint = grid->FirstPoint();

	if (edition == 2)
	{
		while (firstGridPoint.X() < 0)
			firstGridPoint.X(firstGridPoint.X() + 360.);
	}

	logger logr("grib");
	// UVRelativeToGrid is set in ToFile()

	switch (grid->Type())
	{
		case kLatitudeLongitude:
		{
			auto rg = dynamic_pointer_cast<latitude_longitude_grid>(grid);

			long gridType = 0;  // Grib 1

			auto lastGridPoint = grid->LastPoint();

			if (edition == 2)
			{
				while (lastGridPoint.X() < 0)
					lastGridPoint.X(lastGridPoint.X() + 360.);
				gridType = message.GridTypeToAnotherEdition(gridType, 2);
			}

			message.GridType(gridType);

			message.X0(firstGridPoint.X());
			message.X1(lastGridPoint.X());
			message.Y0(firstGridPoint.Y());
			message.Y1(lastGridPoint.Y());

			message.iDirectionIncrement(rg->Di());
			message.jDirectionIncrement(rg->Dj());

			message.SizeX(static_cast<long>(rg->Ni()));
			message.SizeY(static_cast<long>(rg->Nj()));

			scmode = rg->ScanningMode();

			break;
		}

		case kRotatedLatitudeLongitude:
		{
			auto rg = dynamic_pointer_cast<rotated_latitude_longitude_grid>(grid);

			long gridType = 10;  // Grib 1

			// In grib we put rotated coordinates as first and last point
			firstGridPoint = rg->Rotate(grid->FirstPoint());
			auto lastGridPoint = rg->Rotate(rg->LastPoint());

			if (edition == 2)
			{
				while (firstGridPoint.X() < 0)
					firstGridPoint.X(firstGridPoint.X() + 360.);
				while (lastGridPoint.X() < 0)
					lastGridPoint.X(lastGridPoint.X() + 360.);
				gridType = message.GridTypeToAnotherEdition(gridType, 2);
			}

			message.GridType(gridType);

			message.X0(firstGridPoint.X());
			message.Y0(firstGridPoint.Y());
			message.X1(lastGridPoint.X());
			message.Y1(lastGridPoint.Y());

			message.SouthPoleX(rg->SouthPole().X());
			message.SouthPoleY(rg->SouthPole().Y());

			message.iDirectionIncrement(rg->Di());
			message.jDirectionIncrement(rg->Dj());

			message.GridType(gridType);

			message.SizeX(static_cast<long>(rg->Ni()));
			message.SizeY(static_cast<long>(rg->Nj()));

			scmode = rg->ScanningMode();

			break;
		}

		case kStereographic:
		{
			auto rg = dynamic_pointer_cast<stereographic_grid>(grid);

			long gridType = 5;  // Grib 1

			if (edition == 2)
			{
				gridType = message.GridTypeToAnotherEdition(gridType, 2);
			}

			message.GridType(gridType);

			message.X0(firstGridPoint.X());
			message.Y0(firstGridPoint.Y());

			message.GridOrientation(rg->Orientation());

			message.XLengthInMeters(rg->Di());
			message.YLengthInMeters(rg->Dj());

			message.SizeX(static_cast<long>(rg->Ni()));
			message.SizeY(static_cast<long>(rg->Nj()));

			scmode = rg->ScanningMode();

			if (edition == 2)
			{
				message.SetDoubleKey("LaDInDegrees", rg->LatitudeOfOrigin());
			}

			break;
		}

		case kReducedGaussian:
		{
			auto gg = dynamic_pointer_cast<reduced_gaussian_grid>(grid);

			long gridType = 4;  // Grib 1

			if (edition == 2)
			{
				gridType = message.GridTypeToAnotherEdition(gridType, 2);
			}

			message.GridType(gridType);

			const double lonMin = firstGridPoint.X();
			const double lonMax = gg->LatLon(gg->NumberOfPointsAlongParallels()[gg->N()], gg->N()).X();
			const double latMin = gg->Latitudes().back();
			const double latMax = gg->Latitudes().front();

			message.X0(lonMin);
			message.Y0(latMax);
			message.X1(lonMax);
			message.Y1(latMin);

			message.SetLongKey("N", static_cast<long>(gg->N()));
			message.PL(gg->NumberOfPointsAlongParallels());

			if (edition == 1)
			{
				message.SetLongKey("iDirectionIncrement", 65535);
				message.SetLongKey("numberOfPointsAlongAParallel", 65535);
			}

			scmode = kTopLeft;

			break;
		}

		case kLambertConformalConic:
		{
			auto lccg = dynamic_pointer_cast<lambert_conformal_grid>(grid);

			long gridType = 3;  // Grib 1

			if (edition == 2)
			{
				gridType = message.GridTypeToAnotherEdition(gridType, 2);
			}

			message.GridType(gridType);

			message.X0(firstGridPoint.X());
			message.Y0(firstGridPoint.Y());

			message.GridOrientation(lccg->Orientation());

			message.XLengthInMeters(lccg->Di());
			message.YLengthInMeters(lccg->Dj());

			message.SizeX(static_cast<long>(lccg->Ni()));
			message.SizeY(static_cast<long>(lccg->Nj()));

			message.SetDoubleKey("Latin1InDegrees", lccg->StandardParallel1());

			if (!IsKHPMissingValue(lccg->StandardParallel2()))
			{
				message.SetDoubleKey("Latin2InDegrees", lccg->StandardParallel2());
			}

			scmode = lccg->ScanningMode();

			if (edition == 2)
			{
				message.SetDoubleKey("LaDInDegrees", lccg->StandardParallel1());
			}

			// STU-35393: Add SouthPole coordinates to grib2 message
			// We don't have south pole coordinates in our lambert_conformal_grid implementation,
			// but as all LCC data we have currently is lon=0,lat=-90, we'll just hard code it for
			// now and apply a proper fix later if needed.

			message.SouthPoleX(0.0);
			message.SouthPoleY(-90.0);

			break;
		}

		case kLambertEqualArea:
		{
			auto leag = dynamic_pointer_cast<lambert_equal_area_grid>(grid);

			if (edition == 1)
			{
				logr.Fatal("lambert equal area only supported with grib2");
				himan::Abort();
			}

			long gridType = 140;  // Grib 2

			message.GridType(gridType);

			message.X0(firstGridPoint.X());
			message.Y0(firstGridPoint.Y());

			message.XLengthInMeters(leag->Di());
			message.YLengthInMeters(leag->Dj());

			message.SizeX(static_cast<long>(leag->Ni()));
			message.SizeY(static_cast<long>(leag->Nj()));

			message.SetDoubleKey("centralLongitudeInDegrees", leag->Orientation());
			message.SetDoubleKey("standardParallelInDegrees", leag->StandardParallel());

			scmode = leag->ScanningMode();

			break;
		}

		case kTransverseMercator:
		{
			auto tmg = dynamic_pointer_cast<transverse_mercator_grid>(grid);

			if (edition == 1)
			{
				logr.Fatal("transverse mercator only supported with grib2");
				himan::Abort();
			}

			message.GridType(12);

			message.SizeX(static_cast<long>(tmg->Ni()));
			message.SizeY(static_cast<long>(tmg->Nj()));

			message.SetLongKey("longitudeOfReferencePoint", static_cast<long>(tmg->Orientation() * 1000000));
			message.SetLongKey("latitudeOfReferencePoint", static_cast<long>(tmg->StandardParallel() * 1000000));

			message.SetLongKey("XRInMetres", static_cast<long>(-tmg->FalseEasting()));
			message.SetLongKey("YRInMetres", static_cast<long>(-tmg->FalseNorthing()));
			message.SetLongKey("scaleFactorAtReferencePoint", static_cast<long>(tmg->Scale()));
			const auto fp = tmg->Projected(tmg->FirstPoint());
			const auto lp = tmg->Projected(tmg->LastPoint());
			message.SetLongKey("X1InGridLengths", static_cast<long>(fp.X()));
			message.SetLongKey("Y1InGridLengths", static_cast<long>(fp.Y()));
			message.SetLongKey("X2InGridLengths", static_cast<long>(lp.X()));
			message.SetLongKey("Y2InGridLengths", static_cast<long>(lp.Y()));

			scmode = tmg->ScanningMode();

			break;
		}

		case kGeostationary:
		{
			auto svg = dynamic_pointer_cast<geostationary_grid>(grid);

			if (edition == 1)
			{
				// grib1 has space view as data representation type 90, but
				// it cannot express a sub-pixel sub-satellite point (Xp, Yp are
				// integer grid lengths) or an arbitrary earth ellipsoid
				logr.Fatal("Geostationary grid is only supported with grib2");
				himan::Abort();
			}

			if (svg->SweepAxis() != 'y')
			{
				logr.Fatal("Writing geostationary grids to grib2 requires sweep axis 'y'");
				himan::Abort();
			}

			message.GridType(90);

			message.SizeX(static_cast<long>(svg->Ni()));
			message.SizeY(static_cast<long>(svg->Nj()));

			message.SetLongKey("latitudeOfSubSatellitePoint", svg->SubSatelliteLatitude());
			message.SetLongKey("longitudeOfSubSatellitePoint", svg->SubSatelliteLongitude());
			message.SetLongKey("dx", svg->Dx());
			message.SetLongKey("dy", svg->Dy());
			message.SetLongKey("Xp", svg->Xp());
			message.SetLongKey("Yp", svg->Yp());
			message.SetLongKey("orientationOfTheGrid", 0);
			message.SetLongKey("Nr", svg->Nr());
			message.SetLongKey("Xo", 0);
			message.SetLongKey("Yo", 0);

			scmode = svg->ScanningMode();

			break;
		}

		default:
			logr.Fatal("Invalid projection while writing grib: " + to_string(grid->Type()));
			himan::Abort();
	}

	if (message.Edition() == 2)
	{
		// Set earth shape correctly to grib2 metadata
		//
		// Do not bother to do this for grib1 as it does not have
		// correct keys to describe but two different spheres; if
		// writing grib1 just go with the default value 6367470 m
		//
		// The default value for writing gribs is also 6367470 m, whereas
		// when reading gribs it is 6371220 m. This is to maintain
		// backwards compatibility; with time we hope to have the
		// correct values in place in code and database.
		//
		// When writing gribs we do not force the earth shape value per
		// producer as we do when reading gribs: at this stage we
		// can have more fine-grained control over the shape value.
		// Assuming of course that the values in database are set.

		earth_shape<double> earth = grid->EarthShape();

		if (IsMissing(earth.A()) || (earth.A() == 6371220. && grid->Name().find("SMARTMET") == string::npos))
		{
			earth = earth_shape<double>(6367470);
		}

		const string name = earth.Name();

		if (name.empty())
		{
			if (earth.A() == earth.B())
			{
				if (earth.A() == 6367470)
				{
					message.SetLongKey("shapeOfTheEarth", 0);
				}
				else if (earth.A() == 6371229)
				{
					message.SetLongKey("shapeOfTheEarth", 6);
				}
				else
				{
					message.SetLongKey("shapeOfTheEarth", 1);
					message.SetLongKey("scaleFactorOfRadiusOfSphericalEarth", 0);
					message.SetLongKey("scaledValueOfRadiusOfSphericalEarth", static_cast<long>(earth.A()));
				}
			}
			else
			{
				message.SetLongKey("shapeOfTheEarth", 7);

				const long sa = EarthAxisScaleFactor(earth.A()), sb = EarthAxisScaleFactor(earth.B());
				message.SetLongKey("scaleFactorOfEarthMajorAxis", sa);
				message.SetLongKey("scaledValueOfEarthMajorAxis", lround(earth.A() * pow(10., sa)));
				message.SetLongKey("scaleFactorOfEarthMinorAxis", sb);
				message.SetLongKey("scaledValueOfEarthMinorAxis", lround(earth.B() * pow(10., sb)));
			}
		}
		else
		{
			if (name == "newbase")
			{
				message.SetLongKey("shapeOfTheEarth", 1);
				message.SetLongKey("scaleFactorOfRadiusOfSphericalEarth", 0);
				message.SetLongKey("scaledValueOfRadiusOfSphericalEarth", static_cast<long>(earth.A()));
			}
			else if (name == "WGS84")
			{
				message.SetLongKey("shapeOfTheEarth", 5);
			}
			else if (name == "GRS80")
			{
				message.SetLongKey("shapeOfTheEarth", 4);
			}
			else
			{
				logr.Warning(fmt::format("Don't know how to write earth shape '{}' to grib", name));
			}
		}
	}

	message.Centre(prod.Centre() == kHPMissingInt ? 86 : prod.Centre());
	message.Process(prod.Process() == kHPMissingInt ? 255 : prod.Process());

	bool iNegative, jPositive;

	switch (scmode)
	{
		case kTopLeft:
			iNegative = false;
			jPositive = false;
			break;

		case kTopRight:
			iNegative = true;
			jPositive = false;
			break;

		case kBottomLeft:
			iNegative = false;
			jPositive = true;
			break;

		case kBottomRight:
			iNegative = true;
			jPositive = true;
			break;

		default:
			logr.Fatal("Unknown scanning mode when writing grib");
			himan::Abort();
	}

	message.IScansNegatively(iNegative);
	message.JScansPositively(jPositive);
}

void WriteTime(NFmiGribMessage& message, const forecast_time& ftime, const producer& prod, const param& par)
{
	message.DataDate(stol(ftime.OriginDateTime().ToDate()));
	message.DataTime(stol(ftime.OriginDateTime().String("%H%M")));

	logger logr("grib");
	if (message.Edition() == 1)
	{
		time_duration stepUnit = ONE_HOUR;

		if (ftime.Step().Minutes() % 60 != 0)
		{
			logr.Fatal("Sub-hour output ony in grib2");
			himan::Abort();
		}
		else if (ftime.Step().Hours() > 255)  // Forecast with stepvalues that don't fit in one byte
		{
			const long hours = ftime.Step().Hours();

			if (hours % 3 == 0 && hours / 3 < 255)
			{
				message.UnitOfTimeRange(10);  // 3 hours
				stepUnit = THREE_HOURS;
			}
			else if (hours % 6 == 0 && hours / 6 < 255)
			{
				message.UnitOfTimeRange(11);  // 6 hours
				stepUnit = SIX_HOURS;
			}
			else if (hours % 12 == 0 && hours / 12 < 255)
			{
				message.UnitOfTimeRange(12);  // 12 hours
				stepUnit = TWELVE_HOURS;
			}
			else
			{
				logr.Fatal("Step too large, unable to continue");
				himan::Abort();
			}
		}

		// These are used if parameter is aggregated
		long p1 = 0, p2 = 0;

		if (par.Aggregation().TimeDuration().Empty() == false)
		{
			p1 = ((ftime.Step() + par.Aggregation().TimeOffset()) / static_cast<int>(stepUnit.Hours())).Hours();
			p2 = p1 + par.Aggregation().TimeDuration().Hours() / static_cast<int>(stepUnit.Hours());
		}

		switch (par.Aggregation().Type())
		{
			default:
			case kUnknownAggregationType:
				// Forecast product valid for reference time + P1 (P1 > 0)
				message.TimeRangeIndicator(0);
				message.P1((ftime.Step() / static_cast<int>(stepUnit.Hours())).Hours());
				break;
			case kMaximum:
			case kMinimum:
				// Product with a valid time ranging between reference time + P1 and reference time + P2
				message.TimeRangeIndicator(2);

				if (p1 < 0)
				{
					logr.Warning("Forcing starting step from negative value to zero");
					p1 = 0;
				}

				message.P1(p1);
				message.P2(p2);
				break;
			case kAverage:
				// Average (reference time + P1 to reference time + P2)
				message.TimeRangeIndicator(3);

				if (p1 < 0)
				{
					logr.Warning("Forcing starting step from negative value to zero");
					p1 = 0;
				}

				message.P1(p1);
				message.P2(p2);
				break;
			case kAccumulation:
				// Accumulation (reference time + P1 to reference time + P2) product considered valid at reference time
				// + P2
				message.TimeRangeIndicator(4);

				if (p1 < 0)
				{
					logr.Warning("Forcing starting step from negative value to zero");
					p1 = 0;
				}
				message.P1(p1);
				message.P2(p2);
				break;
			case kDifference:
				// Difference (reference time + P2 minus reference time + P1) product considered valid at reference time
				// + P2
				message.TimeRangeIndicator(5);

				if (p1 < 0)
				{
					logr.Warning("Forcing starting step from negative value to zero");
					p1 = 0;
				}

				message.P1(p1);
				message.P2(p2);
				break;
		}

		ASSERT(message.TimeRangeIndicator() != 10);
	}
	else
	{
		// Set in WriteParam()
		const long templateNumber = message.ProductDefinitionTemplateNumber();

		// leadtime for this prognosis
		long unitOfTimeRange = 1;  // hours
		long stepValue = ftime.Step().Hours();

		if (ftime.Step().Minutes() % 60 != 0)
		{
			unitOfTimeRange = 0;  // minutes
			stepValue = ftime.Step().Minutes();
		}

		message.UnitOfTimeRange(unitOfTimeRange);
		// Statistical processing is set in WriteParameter()
		switch (par.Aggregation().Type())
		{
			default:
			case kUnknownAggregationType:
				message.ForecastTime(stepValue);
				break;
			case kAverage:
			case kAccumulation:
			case kDifference:
			case kMinimum:
			case kMaximum:
				// duration of the aggregation period, if any

				if (par.Aggregation().TimeDuration().Empty() == false)
				{
					long unitForTimeRange = 1;  // hours
					long lengthOfTimeRange = par.Aggregation().TimeDuration().Hours();

					long timeOffset = par.Aggregation().TimeOffset().Hours();

					if (par.Aggregation().TimeDuration().Minutes() % 60 != 0)
					{
						unitForTimeRange = 0;  // minutes
						lengthOfTimeRange = par.Aggregation().TimeDuration().Minutes();
					}

					if (unitOfTimeRange == unitForTimeRange)
					{
						stepValue += timeOffset;
					}
					else if (unitOfTimeRange == 1 && unitForTimeRange == 0)
					{
						stepValue += timeOffset / 60;
					}
					else if (unitOfTimeRange == 0 && unitForTimeRange == 1)
					{
						stepValue += timeOffset * 60;
					}

					message.SetLongKey("indicatorOfUnitForTimeRange", unitForTimeRange);
					message.LengthOfTimeRange(lengthOfTimeRange);
				}

				message.ForecastTime(stepValue);  // start step

				// Following productDefinitionTemplateNumbers have extra keys for "end of overall time interval"
				if ((templateNumber >= 8 && templateNumber <= 14) || templateNumber == 34 ||
				    (templateNumber != 44 && (templateNumber >= 42 && templateNumber <= 47)) ||
				    (templateNumber >= 61 && templateNumber <= 63) || templateNumber == 72 || templateNumber == 73)
				{
					raw_time endOfInterval = raw_time(ftime.ValidDateTime());

					if (par.Aggregation().TimeDuration().Empty() == false)
					{
						// If parameter is time-aggregated, adjust the end date. Otherwise
						// end date is valid time.

						endOfInterval += par.Aggregation().TimeOffset() + par.Aggregation().TimeDuration();
					}

					message.SetLongKey("yearOfEndOfOverallTimeInterval", stol(endOfInterval.String("%Y")));
					message.SetLongKey("monthOfEndOfOverallTimeInterval", stol(endOfInterval.String("%m")));
					message.SetLongKey("dayOfEndOfOverallTimeInterval", stol(endOfInterval.String("%d")));
					message.SetLongKey("hourOfEndOfOverallTimeInterval", stol(endOfInterval.String("%H")));
					message.SetLongKey("minuteOfEndOfOverallTimeInterval", stol(endOfInterval.String("%M")));
					message.SetLongKey("secondOfEndOfOverallTimeInterval", 0);
				}
				break;
		}
	}
}

void WriteExtraMetadata(NFmiGribMessage& message, const vector<pair<string, string>>& extra_metadata)
{
	logger logr("grib");

	for (const auto& kv : extra_metadata)
	{
		std::string k = kv.first;
		const std::string v = kv.second;

		// key might contain information about the data type, for example
		// LaD:f=60.3
		// extract the (possible) type information

		// default to integer/long
		char type = 'i';

		const int colon_pos = max(static_cast<int>(k.size() - 2), 0);

		if (k[colon_pos] == ':')
		{
			type = k[colon_pos + 1];
			k = k.substr(0, colon_pos);
		}

		logr.Trace(fmt::format("Setting extra file metadata: {} -> {}", k, v));

		try
		{
			switch (type)
			{
				case 'i':
					message.SetLongKey(k, stol(v));
					break;
				case 'd':
					message.SetDoubleKey(k, stod(v));
					break;
				case 's':
					logr.Error("fmigrib doesn't support setting string keys");
					break;
				default:
					logr.Error(fmt::format("Invalid type specifier: {}", type));
					break;
			}
		}
		catch (const std::invalid_argument& e)
		{
			logr.Error(fmt::format("Error casting {} to '{}': {}", v, type, e.what()));
		}
		catch (const int& e)
		{
			logr.Error(fmt::format("eccodes reported error '{}' when setting {}={}", grib_get_error_message(e), k, v));
		}
	}
}

void WriteParameter(NFmiGribMessage& message, const param& par, const producer& prod, const forecast_type& ftype)
{
	logger logr("grib");
	if (message.Edition() == 1)
	{
		if (par.GribTableVersion() != kHPMissingInt && par.GribIndicatorOfParameter() != kHPMissingInt)
		{
			// In radon table version is a parameter property, not a
			// producer property

			message.Table2Version(par.GribTableVersion());
			message.ParameterNumber(par.GribIndicatorOfParameter());
		}
		else if (prod.Id() != kHPMissingInt)  // no-database example has 999999 as producer
		{
			logr.Warning(
			    fmt::format("Parameter {} does not have mapping for producer {}"
			                " in radon, setting table2version to 203",
			                par.Name(), prod.Id()));
			message.ParameterNumber(0);
			message.Table2Version(203);
		}
	}
	else if (message.Edition() == 2)
	{
		if (par.GribParameter() == kHPMissingInt)
		{
			logr.Warning(fmt::format("Parameter information not found from radon for producer {} name {}", prod.Id(),
			                         par.Name()));
		}
		else
		{
			message.ParameterNumber(par.GribParameter());
			message.ParameterCategory(par.GribCategory());
			message.ParameterDiscipline(par.GribDiscipline());
		}

		const auto aggType = par.Aggregation().Type();
		const auto procType = par.ProcessingType().Type();

		const long templateNumber = DetermineProductDefinitionTemplateNumber(aggType, procType, ftype.Type());

		message.ProductDefinitionTemplateNumber(templateNumber);

		switch (aggType)
		{
			case kAverage:
				message.TypeOfStatisticalProcessing(0);
				break;
			case kAccumulation:
				message.TypeOfStatisticalProcessing(1);
				break;
			case kMaximum:
				message.TypeOfStatisticalProcessing(2);
				break;
			case kMinimum:
				message.TypeOfStatisticalProcessing(3);
				break;
			default:
			case kUnknownAggregationType:
				break;
		}

		long num = static_cast<long>(par.ProcessingType().NumberOfEnsembleMembers());

		if (num == static_cast<long>(kHPMissingInt))
		{
			num = 0;
		}

		if (procType == kProbability)
		{
			// If this is a probability product not derived from an ensemble, hence it is
			// impossible to add further grib2 metadata
			return;
		}

		/*
		 * Note: there is some signal that probabilites with area aggregation are making their
		 * way into grib2 standard but as of 20241216 they are not the yet.
		 *
		 * https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-0.shtml
		 * - number 121
		 */

		switch (procType)
		{
			default:
				break;
			case kProbabilityGreaterThan:  // Probability of event above upper limit
			case kProbabilityGreaterThanOrEqual:
			case kAreaProbabilityGreaterThan:
			case kAreaProbabilityGreaterThanOrEqual:
			{
				message.SetLongKey("probabilityType", 1);
				auto s = util::GetScaledValue(par.ProcessingType().Value().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfUpperLimit", s.first);
				message.SetLongKey("scaleFactorOfUpperLimit", s.second);
				break;
			}
			case kProbabilityLessThan:  // Probability of event below lower limit
			case kProbabilityLessThanOrEqual:
			case kAreaProbabilityLessThan:
			case kAreaProbabilityLessThanOrEqual:
			{
				message.SetLongKey("probabilityType", 0);
				auto s = util::GetScaledValue(par.ProcessingType().Value().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfLowerLimit", s.first);
				message.SetLongKey("scaleFactorOfLowerLimit", s.second);
				break;
			}
			case kProbabilityBetween:
			case kAreaProbabilityBetween:
			{
				message.SetLongKey("probabilityType", 192);
				auto s = util::GetScaledValue(par.ProcessingType().Value().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfLowerLimit", s.first);
				message.SetLongKey("scaleFactorOfLowerLimit", s.second);
				s = util::GetScaledValue(par.ProcessingType().Value2().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfUpperLimit", s.first);
				message.SetLongKey("scaleFactorOfUpperLimit", s.second);
				break;
			}
			case kProbabilityEquals:
			case kAreaProbabilityEquals:
			{
				message.SetLongKey("probabilityType", 193);
				auto s = util::GetScaledValue(par.ProcessingType().Value().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfLowerLimit", s.first);
				message.SetLongKey("scaleFactorOfLowerLimit", s.second);
				break;
			}
			case kProbabilityNotEquals:
			case kAreaProbabilityNotEquals:
			{
				message.SetLongKey("probabilityType", 193);
				auto s = util::GetScaledValue(par.ProcessingType().Value().value_or(MissingDouble()));
				message.SetLongKey("scaledValueOfLowerLimit", s.first);
				message.SetLongKey("scaleFactorOfLowerLimit", s.second);
				break;
			}
			case kProbabilityEqualsIn:
			case kAreaProbabilityEqualsIn:
				message.SetLongKey("probabilityType", 194);
				break;
			case kProbability:
				message.SetLongKey("probabilityType", 195);
				break;
			case kFractile:
				message.SetLongKey("percentileValue",
				                   static_cast<long>(par.ProcessingType().Value().value_or(MissingDouble())));
				break;
			case kMean:
				message.SetLongKey("derivedForecast", 0);
				message.SetLongKey("numberOfForecastsInEnsemble", num);
				break;
			case kSpread:
				message.SetLongKey("derivedForecast", 4);
				message.SetLongKey("numberOfForecastsInEnsemble", num);
				break;
			case kStandardDeviation:
				message.SetLongKey("derivedForecast", 2);
				message.SetLongKey("numberOfForecastsInEnsemble", num);
				break;
			case kEFI:
				message.SetLongKey("derivedForecast", 199);
				message.SetLongKey("numberOfForecastsInEnsemble", num);
				break;
		}
	}
}

void WriteLevel(NFmiGribMessage& message, const level& lev)
{
	const long edition = message.Edition();

	// Himan levels equal to grib 1

	if (edition == 1)
	{
		message.LevelType(lev.Type());
	}
	else if (edition == 2)
	{
		if (lev.Type() == kHeightLayer)
		{
			message.LevelType(103);
			message.SetLongKey("typeOfSecondFixedSurface", 103);
		}
		else if (lev.Type() == kGroundDepth)
		{
			message.LevelType(106);
			message.SetLongKey("typeOfSecondFixedSurface", 106);
		}
		else if (lev.Type() == kGeneralizedVerticalLayer)
		{
			// Seems like a workaround to for genVertHeightCoords but that's
			// how it works _shrug_
			message.SetLongKey("genVertHeightCoords", 1);
			message.LevelType(150);
			// These are from ICON data -- we have no other producer that
			// uses this level type
			message.SetLongKey("NV", 6);
			message.SetDoubleKey("nlev", 75.);  // number of half-levels
			message.SetDoubleKey("numberOfVGridUsed", 4.);
		}
		else
		{
			// TODO: get rid of 'LevelTypeToAnotherEdition()' function
			message.LevelType(message.LevelTypeToAnotherEdition(lev.Type(), 2));
		}
	}

	if (lev.Value() < 0)
	{
		logger logr("grib");
		logr.Fatal("Cannot encode negative level value to grib");
		himan::Abort();
	}

	auto [lev1s, lev1f] = util::GetScaledValue(lev.Value());
	auto [lev2s, lev2f] = util::GetScaledValue(lev.Value2());

	if (edition == 1)
	{
		// grib1 does not support 'scaleFactorOf...', so return
		// the value to its scaled form
		lev1s *= static_cast<long>(pow(10., static_cast<double>(-lev1f)));
		lev2s *= static_cast<long>(pow(10., static_cast<double>(-lev2f)));
	}

	// Do not use scaled value if original value is small - just to be
	// more backwards compatible (a number of tests would brake)
	if (lev.Value() <= 1000.)
	{
		lev1s = static_cast<long>(lev.Value());
		lev1f = 0L;
	}
	if (lev.Value2() <= 1000.)
	{
		lev2s = static_cast<long>(lev.Value2());
		lev2f = 0L;
	}

	switch (lev.Type())
	{
		case kHeightLayer:
		{
			message.LevelValue(lev1s, lev1f);   // top
			message.LevelValue2(lev2s, lev2f);  // bottom
			break;
		}
		case kGroundDepth:
		{
			// Convert values from cm -> m
			message.LevelValue(lev1s, lev1f + 2);   // top (closer to ground surface)
			message.LevelValue2(lev2s, lev2f + 2);  // bottom
			break;
		}
		case kPressure:
		{
			if (edition == 2)
			{
				// Convert values from hPa -> Pa
				message.LevelValue(lev1s, lev1f - 2);
			}
			else
			{
				message.LevelValue(lev1s, lev1f);
			}
			break;
		}
		case kGeneralizedVerticalLayer:
		{
			const double v2 = lev.Value2();

			if (v2 != kHPMissingValue)
			{
				message.SetLongKey("typeOfSecondFixedSurface", message.GetLongKey("typeOfFirstFixedSurface"));
				message.LevelValue2(static_cast<long>(v2));
			}

			message.LevelValue(lev1s, lev1f);
			break;
		}
		default:
			message.LevelValue(lev1s, lev1f);
			break;
	}
}

void WriteForecastType(NFmiGribMessage& message, const forecast_type& forecastType, const producer& prod,
                       HPDatabaseType dbtype)
{
	// For grib1 this is simple: we only support analysis and deterministic forecasts
	// (when writing). Those do not need any extra metadata.

	if (message.Edition() == 1)
	{
		return;
	}

	// For grib2 there are several keys:
	// - type of processed data (https://apps.ecmwf.int/codes/grib/format/grib2/ctables/1/4)
	// - type of generating process (https://apps.ecmwf.int/codes/grib/format/grib2/ctables/4/3)
	// - product definition template number (https://apps.ecmwf.int/codes/grib/format/grib2/ctables/4/0)
	//
	// The key 'productDefinitionTemplateNumber' is set at WriteParameter()

	logger logr("grib");

	switch (forecastType.Type())
	{
		case kAnalysis:
			message.TypeOfGeneratingProcess(0);
			message.SetLongKey("typeOfProcessedData", 0);
			break;
		case kDeterministic:
			message.TypeOfGeneratingProcess(2);
			message.SetLongKey("typeOfProcessedData", 2);
			break;
		case kEpsControl:
		case kEpsPerturbation:
		{
			const long gribTOPD = (forecastType.Type() == kEpsControl ? 3 : 4);
			message.SetLongKey("typeOfProcessedData", gribTOPD);
			message.TypeOfGeneratingProcess(4);
			message.PerturbationNumber(static_cast<long>(forecastType.Value()));

			if (dbtype == kRadon)
			{
				auto r = GET_PLUGIN(radon);

				try
				{
					const long ensembleSize = stol(r->RadonDB().GetProducerMetaData(prod.Id(), "ensemble size"));
					message.SetLongKey("numberOfForecastsInEnsemble", ensembleSize);
				}
				catch (const invalid_argument& e)
				{
					logr.Warning("Unable to get valid ensemble size information from radon for producer " +
					             to_string(prod.Id()));
				}
			}
		}
		break;

		case kStatisticalProcessing:
			// "Post-processed forecast", one could consider everything produced by
			// Himan to be of this category but we only use this to represent statistical
			// post processing using an ensemble
			message.TypeOfGeneratingProcess(13);
			// Use locally reserved number because standard tables do not have a suitable
			// option
			message.SetLongKey("typeOfProcessedData", 192);
			break;

		default:
			logr.Warning("Unrecognized forecast type: " + static_cast<string>(forecastType));
			break;
	}
}

template <typename T>
void WriteDataValues(const vector<T>& values, NFmiGribMessage& msg, double missingValue)
{
	double* arr = new double[values.size()];
	replace_copy_if(
	    values.begin(), values.end(), arr, [](const T& val) { return himan::IsMissing(val); }, missingValue);

	msg.Values(arr, static_cast<long>(values.size()), missingValue);

	delete[] arr;
}

template <>
void WriteDataValues(const vector<double>& values, NFmiGribMessage& msg, double missingValue)
{
	msg.Values(values.data(), static_cast<long>(values.size()), missingValue);
}

std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile(info<double>& anInfo)
{
	return ToFile<double>(anInfo);
}

int DetermineCorrectGribEdition(int edition, const himan::forecast_type& ftype, const himan::forecast_time& ftime,
                                const himan::level& lvl, const himan::param& par)
{
	if (edition == 2)
	{
		// never switch from 2 to 1
		return 2;
	}

	// Check levelvalue, forecast type and param processing type since those might force us to change to grib2!

	using namespace himan;

	const bool lvlCondition = lvl.AB().size() > 255 || lvl.Value() > 65535 ||
	                          (lvl.Value2() != kHPMissingValue && (lvl.Value() > 255 || lvl.Value2() > 255));
	const bool ftypeCondition = (ftype.Type() != kAnalysis && ftype.Type() != kDeterministic);
	const bool parCondition = par.ProcessingType().Type() != kUnknownProcessingType;
	const bool timeCondition = ftime.Step().Minutes() % 60 != 0;

	if (lvlCondition || ftypeCondition || parCondition || timeCondition)
	{
		himan::logger lgr("grib");
		lgr.Debug(
		    fmt::format("File type forced to GRIB2 (level value: {}, forecast type: {}, processing type: {}, step: {})",
		                lvl.Value(), HPForecastTypeToString.at(ftype.Type()),
		                HPProcessingTypeToString.at(par.ProcessingType().Type()), static_cast<string>(ftime.Step())));
		return 2;
	}

	return edition;
}

himan::forecast_type DetermineCorrectForecastType(const himan::forecast_type& ftype, const himan::param& par)
{
	// Placeholder function
	return ftype;
}

template <typename T>
void WriteData(NFmiGribMessage& message, info<T>& anInfo, bool useBitmap, int precision,
               const vector<pair<string, string>>& extra_metadata)
{
	// set to missing value to a large value to prevent it from mixing up with valid
	// values in the data. eccodes does not support nan as missing value.

	const double gribMissing = 1e38;
	message.MissingValue(static_cast<T>(gribMissing));

	if (useBitmap && anInfo.Data().MissingCount() > 0)
	{
		message.Bitmap(true);
	}

	/*
	 * If extra metadata (given by user in the configuration file) contains
	 * keys related to precision (ie. bitsPerValue or setDecimalPrecision),
	 * those keys/values override anything in the database.
	 */

	long bitsPerValue = kHPMissingInt;
	int myprecision = (precision == kHPMissingInt) ? anInfo.Param().Precision() : precision;

	for (const auto& kv : extra_metadata)
	{
		// loop and find, because key can be 'bitsPerValue' or 'bitsPerValue:i'
		if (kv.first.find("bitsPerValue") != string::npos)
		{
			bitsPerValue = stol(kv.second);
		}
		else if (kv.first.find("setDecimalPrecision") != string::npos)
		{
			myprecision = stoi(kv.second);
		}
	}

	/*
	 * Possible precipitation form value encoding must be done before determining
	 * bits per value, as the range of values is changed.
	 */

	const auto paramName = anInfo.Param().Name();

	if (message.Edition() == 2 && IsPrecipitationForm(paramName))
	{
		// We take a copy of the data, because the values at cache should not change
		auto values = anInfo.Data().Values();

		EncodePrecipitationFormToGrib2(values);
		// bitsPerValue = DetermineBitsPerValue(values, myprecision);
		bitsPerValue = (bitsPerValue == kHPMissingInt) ? DetermineBitsPerValue(values, myprecision) : bitsPerValue;

		// Change missing value 'nan' to a real fp value
		replace_if(values.begin(), values.end(), [](const T& v) { return IsMissing(v); }, static_cast<T>(gribMissing));

		message.BitsPerValue(bitsPerValue);
		WriteDataValues<T>(values, message, gribMissing);
	}
	else
	{
		// In this branch no copy is made
		const auto& values = anInfo.Data().Values();
		bitsPerValue = (bitsPerValue == kHPMissingInt) ? DetermineBitsPerValue(values, myprecision) : bitsPerValue;

		// Change missing value 'nan' to a real fp value
		anInfo.Data().MissingValue(static_cast<T>(gribMissing));

		message.BitsPerValue(bitsPerValue);

		WriteDataValues<T>(values, message, gribMissing);
	}

	logger logr("grib");
	logr.Trace(fmt::format("Using {} decimals ({} bits) to store {}",
	                       (myprecision == kHPMissingInt) ? "maximum precision" : to_string(myprecision), bitsPerValue,
	                       paramName));

	// Return missing value to nan if info is recycled (luatool)
	anInfo.Data().MissingValue(MissingValue<T>());
}

template <typename T>
pair<himan::file_information, NFmiGribMessage> grib::CreateGribMessage(info<T>& anInfo)
{
	// Write only that data which is currently set at descriptors

	file_information finfo;
	finfo.file_location = util::filename::MakeFileName(anInfo, *itsWriteOptions.configuration);
	finfo.storage_type = itsWriteOptions.configuration->WriteStorageType();

	long edition = DetermineCorrectGribEdition(static_cast<int>(itsWriteOptions.configuration->OutputFileType()),
	                                           anInfo.ForecastType(), anInfo.Time(), anInfo.Level(), anInfo.Param());

	finfo.file_type = static_cast<HPFileType>(edition);

	if (edition == 2 && itsWriteOptions.configuration->OutputFileType() == kGRIB1)
	{
		// backwards compatibility: previously grib version number was
		// not appended to filename when 'file_write' : 'single'
		if ((itsWriteOptions.configuration->LegacyWriteMode() == false ||
		     itsWriteOptions.configuration->WriteMode() != kAllGridsToAFile) &&
		    itsWriteOptions.configuration->FilenameTemplate().empty())
		{
			finfo.file_location += "2";
		}
	}

	if (itsWriteOptions.configuration->FileCompression() == kGZIP)
	{
		finfo.file_location += ".gz";
	}
	else if (itsWriteOptions.configuration->FileCompression() == kBZIP2)
	{
		finfo.file_location += ".bz2";
	}

	NFmiGribMessage message;

	if (edition == 2 && anInfo.Grid()->Type() == kReducedGaussian)
	{
		// Due to eccodes inconsistencies, we have to initialize
		// the message with reduced_gg template. Just setting the
		// grid type to reduced_gg is not enough, because eccodes
		// does not expost the correct grib keys.
		message = NFmiGribMessage("reduced_gg_pl_32_grib2", 28);
	}

	message.Edition(edition);

	if (anInfo.Producer().Centre() == kHPMissingInt)
	{
		message.Centre(86);
		message.Process(255);
	}
	else
	{
		message.Centre(anInfo.Producer().Centre());
		message.Process(anInfo.Producer().Process());
	}

	// Parameter

	WriteParameter(message, anInfo.Param(), anInfo.Producer(), anInfo.ForecastType());

	// Forecast type

	WriteForecastType(message, DetermineCorrectForecastType(anInfo.ForecastType(), anInfo.Param()), anInfo.Producer(),
	                  itsWriteOptions.configuration->DatabaseType());

	// Area and Grid

	WriteAreaAndGrid(message, anInfo.Grid(), anInfo.Producer());

	// Time information

	WriteTime(message, anInfo.Time(), anInfo.Producer(), anInfo.Param());

	// Level

	WriteLevel(message, anInfo.Level());

	// Extra grib metadata

	WriteExtraMetadata(message, itsWriteOptions.extra_metadata);

	// Set data to grib with correct precision and missing value

	WriteData<T>(message, anInfo, itsWriteOptions.use_bitmap, itsWriteOptions.precision,
	             itsWriteOptions.extra_metadata);

	if (edition == 2)
	{
		switch (itsWriteOptions.configuration->PackingType())
		{
			case kJpegPacking:
				message.PackingType("grid_jpeg");
				break;
			case kCcsdsPacking:
				message.PackingType("grid_ccsds");
				break;
			default:
				break;
		}
	}
	/*
	 *  GRIB 1
	 *
	 * 	BIT	VALUE	MEANING
	 *	1	0		Direction increments not given
	 *	1	1		Direction increments given
	 *	2	0		Earth assumed spherical with radius = 6367.47 km
	 *	2	1		Earth assumed oblate spheroid with size as determined by IAU in 1965: 6378.160 km, 6356.775 km,
	 *f = 1/297.0 3-4	0		reserved (set to 0) 5	0		u- and v-components of vector quantities resolved
	 *relative to easterly and northerly directions 5	1		u and v components of vector quantities resolved
	 *relative to the defined grid in the direction of increasing x and y (or i and j) coordinates respectively
	 *	6-8	0		reserved (set to 0)
	 *
	 *	GRIB2
	 *
	 *	Bit No. 	Value 	Meaning
	 *	1-2			Reserved
	 *	3		0	i direction increments not given
	 *	3		1	i direction increments given
	 *	4		0	j direction increments not given
	 *	4		1	j direction increments given
	 *	5		0	Resolved u and v components of vector quantities relative to easterly and northerly directions
	 *	5		1	Resolved u and v components of vector quantities relative to the defined grid in the direction
	 *				of increasing x and y (or i and j) coordinates, respectively.
	 *	6-8			Reserved - set to zero
	 *
	 */

	if (anInfo.Grid()->Type() == kReducedGaussian)
	{
		message.ResolutionAndComponentFlags(0);
	}
	else if (anInfo.Grid()->Type() == kGeostationary)
	{
		// Direction increments (bits 3, 4) have no meaning for geostationary grid
		message.ResolutionAndComponentFlags(0);

		if (anInfo.Grid()->UVRelativeToGrid())
		{
			message.UVRelativeToGrid(true);
		}
	}
	else
	{
		if (edition == 1)
		{
			message.ResolutionAndComponentFlags(128);  // 10000000
		}
		else
		{
			message.ResolutionAndComponentFlags(48);  // 00110000
		}

		if (anInfo.Grid()->UVRelativeToGrid())
		{
			message.UVRelativeToGrid(true);
		}
	}

	vector<double> AB = anInfo.Level().AB();

	if (!AB.empty())
	{
		message.NV(static_cast<long>(AB.size()));
		message.PV(AB, AB.size());
	}

	return make_pair(finfo, message);
}

template pair<himan::file_information, NFmiGribMessage> grib::CreateGribMessage<double>(info<double>&);
template pair<himan::file_information, NFmiGribMessage> grib::CreateGribMessage<float>(info<float>&);
template pair<himan::file_information, NFmiGribMessage> grib::CreateGribMessage<short>(info<short>&);
template pair<himan::file_information, NFmiGribMessage> grib::CreateGribMessage<unsigned char>(info<unsigned char>&);

void DetermineMessageNumber(NFmiGribMessage& message, file_information& finfo, HPWriteMode writeMode)
{
	// message length can only be received from eccodes since it includes
	// all grib headers etc
	finfo.length = message.GetLongKey("totalLength");

	// appending to a file is a serial operation -- two threads cannot
	// do it to a single file simultaneously. therefore offset is just
	// the size of the file so far.
	// because we don't want to actually fetch the file size every time
	// (too slow), store the size in a variable

	// handling message number is a bit tricker. fmigrib library cannot really
	// be used for tracking message number of written messages, because neither it
	// nor eccodes has any visibility to any possibly existing messages in a file
	// that is being appended to. therefore here we are tracking the message count
	// per file

	static map<string, unsigned long> offsets, messages;

	try
	{
		messages.at(finfo.file_location) = messages.at(finfo.file_location) + 1;
	}
	catch (const out_of_range& e)
	{
		if (filesystem::exists(finfo.file_location) == false)
		{
			// Need to modify the map, not just the elements -- need to
			// protect from simultaneous access from other threads
			lock_guard<mutex> lock(mapModificationMutex);

			// file does not exist yet --> start counting from msg 0
			offsets[finfo.file_location] = 0;
			messages[finfo.file_location] = 0;
		}
		else
		{
			// file existed before Himan started --> count the messages from
			// the existing files and start numbering from there
			NFmiGrib rdr;
			rdr.Open(finfo.file_location);
			const int msgCount = rdr.MessageCount();

			if (msgCount == INVALID_INT_VALUE)
			{
				// HIMAN-319
				// Existing grib file is not finished correctly, it has 'GRIB'
				// but not '7777'
				//
				// What can we do now? We cannot append to this file because that will
				// cause problems to readers.
				//
				// 1. Abort and log this information
				//  + Not destructive
				//  - Needs manual intervention
				//  - Log line is easily lost as a lot of logging is produced
				//
				// 2. Rename invalid file to something else and continue
				//    with new file
				//  + No data is lost
				//  + Processing can continue without intervention
				//  - Old file is left as an 'orphan', it will not be cleaned
				//
				// 3. Remove invalid file
				//  + Clean solution
				//  + Processing can continue without intervention
				//  - Data is lost, could be very bad (if accidentally the filename is
				//    the same as some very important data file)
				//  - Possible existing memory mapping of file will cause signals
				//    to reading programs
				//
				// 4. Truncate file so that invalid message is removed
				//   + Clean solution
				//   + Processing can continue without intervention
				//   + Older messages are left intact and information is radon is accurate
				//   - Slow operation
				//
				// Choose option 4.

				logger logr("grib");
				logr.Warning(fmt::format("Found incomplete grib file '{}', truncating to last complete message",
				                         finfo.file_location));

				ifstream fp(finfo.file_location.c_str(), ios::in | ios::binary | ios::ate);
				ASSERT(fp);

				const long long origlen = fp.tellg();
				long long len = origlen;
				char buffer[8];

				for (long long i = 8; i <= origlen; i++)
				{
					fp.seekg(-i, fp.end);
					fp.read(buffer, 8);
					if (strncmp(buffer, "7777GRIB", 8) == 0)
					{
						break;
					}
					len = fp.tellg();
				}

				if (len <= 8)
				{
					logr.Error(fmt::format("Unable to truncate file '{}', remove it manually", finfo.file_location));
					himan::Abort();
				}

				len -= 4;
				filesystem::resize_file(finfo.file_location, len);

				logr.Debug(fmt::format("Truncated file '{}' from {} to {} bytes", finfo.file_location, origlen, len));

				return DetermineMessageNumber(message, finfo, writeMode);
			}
			else
			{
				messages[finfo.file_location] = msgCount;
				offsets[finfo.file_location] = std::filesystem::file_size(finfo.file_location);
			}
		}
	}

	finfo.offset = offsets.at(finfo.file_location);
	finfo.message_no = messages.at(finfo.file_location);

	offsets.at(finfo.file_location) = offsets.at(finfo.file_location) + finfo.length.value();
}

HPWriteStatus WriteMessageToFile(NFmiGribMessage& message, const file_information& finfo, const write_options& wopts)
{
	timer aTimer(true);
	logger logr("grib");

	bool appendToFile =
	    (wopts.configuration->WriteMode() == kAllGridsToAFile || wopts.configuration->WriteMode() == kFewGridsToAFile);

	if (appendToFile &&
	    (wopts.configuration->FileCompression() == kGZIP || wopts.configuration->FileCompression() == kBZIP2))
	{
		logr.Warning("Unable to write multiple grids to a packed file");
		appendToFile = false;
	}

	namespace fs = filesystem;
	fs::path pathname(finfo.file_location);

	if (!pathname.parent_path().empty() && !fs::is_directory(pathname.parent_path()))
	{
		fs::create_directories(pathname.parent_path());
	}

	message.Write(finfo.file_location, appendToFile);

	aTimer.Stop();

	const float duration = static_cast<float>(aTimer.GetTime());
	const float bytes = static_cast<float>(finfo.length.value());  // TODO: does not work correctly if file is packed
	const float speed = (bytes / 1024.f / 1024.f) / (duration / 1000.f);

	stringstream ss;

	ss.precision((speed < 1) ? 1 : 0);

	string verb = (appendToFile ? "Appended to " : "Wrote ");

	ss << verb << "file '" << finfo.file_location << "' (" << fixed << speed << " MB/s)";
	logr.Info(ss.str());
	return HPWriteStatus::kFinished;
}

template <typename T>
std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile(info<T>& anInfo)
{
	if (anInfo.Grid()->Class() == kIrregularGrid && anInfo.Grid()->Type() != kReducedGaussian)
	{
		itsLogger.Error("Unable to write irregular grid of type " + HPGridTypeToString.at(anInfo.Grid()->Type()) +
		                " to grib");
		throw kInvalidWriteOptions;
	}

	if (itsWriteOptions.configuration->WriteStorageType() == kS3ObjectStorageSystem)
	{
		return make_pair(HPWriteStatus::kPending, file_information());
	}

	auto ret = CreateGribMessage<T>(anInfo);
	auto finfo = ret.first;
	auto msg = ret.second;

	HPWriteStatus status;

	if (itsWriteOptions.configuration->WriteMode() != kSingleGridToAFile)
	{
		pair<map<string, std::mutex>::iterator, bool> muret;

		{
			// Acquire mutex to (possibly) modify map containing "file name":"mutex" pairs
			lock_guard<mutex> lock(singleGribMessageCounterMutex);

			// create or refer to a mutex for this specific file name
			muret = singleGribMessageCounterMap.emplace(piecewise_construct, forward_as_tuple(finfo.file_location),
			                                            forward_as_tuple());
			// allow other threads to modify the map so as not to block threads writing
			// to other files
		}

		// lock the mutex for this file name
		lock_guard<mutex> lock(muret.first->second);

		DetermineMessageNumber(msg, finfo, itsWriteOptions.configuration->WriteMode());
		status = WriteMessageToFile(msg, finfo, itsWriteOptions);
	}
	else
	{
		finfo.offset = 0;
		finfo.message_no = 0;
		finfo.length = msg.GetLongKey("totalLength");
		status = WriteMessageToFile(msg, finfo, itsWriteOptions);
	}

	return make_pair(status, finfo);
}

template std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile<double>(info<double>&);
template std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile<float>(info<float>&);
template std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile<short>(info<short>&);
template std::pair<himan::HPWriteStatus, himan::file_information> grib::ToFile<unsigned char>(info<unsigned char>&);

// ---------------------------------------------------------------------------

himan::earth_shape<double> ReadEarthShape(const NFmiGribMessage& msg)
{
	// cannot trust this information too much :-(
	// it is still kept here for now to maintain backwards compatibility
	// with the data we produce currently
	himan::logger logr("grib");

	double a = himan::MissingDouble(), b = himan::MissingDouble();
	std::string name;

	if (msg.Edition() == 1)
	{
		const long flag = msg.ResolutionAndComponentFlags();

		if (flag & (1 << 6))
		{
			// Earth assumed oblate spheroid with size as determined by IAU in 1965:
			// 6378.160 km, 6356.775 km, f = 1/297.0
			a = 6378160;
			b = 6356775;
		}
		else
		{
			// Earth assumed spherical with radius = 6367.47 km
			a = 6367470;
			b = 6367470;
		}
	}
	else
	{
		const long flag = msg.GetLongKey("shapeOfTheEarth");

		switch (flag)
		{
			// http://apps.ecmwf.int/codes/grib/format/grib2/ctables/3/2
			case 0:
				// Earth assumed spherical with radius = 6,367,470.0 m
				a = b = 6367470;
				break;
			case 1:
			{
				// Earth assumed spherical with radius specified (in m) by data producer
				const double scale = static_cast<double>(msg.GetLongKey("scaleFactorOfRadiusOfSphericalEarth"));
				const double r = static_cast<double>(msg.GetLongKey("scaledValueOfRadiusOfSphericalEarth"));
				a = b = r / pow(10., scale);
				break;
			}
			case 2:
				// Earth assumed oblate spheroid with size as determined by IAU in 1965 (major axis = 6,378,160.0 m,
				// minor axis = 6,356,775.0 m, f = 1/297.0)
				a = 6378160;
				b = 6356775;
				break;
			case 3:
			{
				// Earth assumed oblate spheroid with major and minor axes specified (in km) by data producer
				double scale = static_cast<double>(msg.GetLongKey("scaleFactorOfEarthMajorAxis"));
				double val = static_cast<double>(msg.GetLongKey("scaledValueOfEarthMajorAxis"));
				a = 1000. * val / pow(10., scale);

				scale = static_cast<double>(msg.GetLongKey("scaleFactorOfEarthMinorAxis"));
				val = static_cast<double>(msg.GetLongKey("scaledValueOfEarthMinorAxis"));
				b = 1000. * val / pow(10., scale);

				if (a == 6378388 && (b == 6356911.946 || b == 6356911 || b == 6356912))
				{
					b = 6356911.946;
					name = "Hayford";
				}
				break;
			}
			case 4:
				// Earth assumed oblate spheroid as defined in IAG-GRS80 model (major axis = 6,378,137.0 m, minor
				// axis = 6,356,752.314 m, f = 1/298.257222101)
				a = 6378137;
				b = 6356752.314;
				name = "GRS80";
				break;
			case 5:
				// Earth assumed represented by WGS84 (as used by ICAO since 1998)
				a = 6378137;
				b = 6356752.314245;
				name = "WGS84";
				break;
			case 6:
				// Earth assumed spherical with radius of 6,371,229.0 m
				a = b = 6371229;
				break;
			case 7:
			{
				// Earth assumed oblate spheroid with major and minor axes specified (in m) by data producer
				double scale = static_cast<double>(msg.GetLongKey("scaleFactorOfEarthMajorAxis"));
				double val = static_cast<double>(msg.GetLongKey("scaledValueOfEarthMajorAxis"));
				a = val / pow(10., scale);

				scale = static_cast<double>(msg.GetLongKey("scaleFactorOfEarthMinorAxis"));
				val = static_cast<double>(msg.GetLongKey("scaledValueOfEarthMinorAxis"));
				b = val / pow(10., scale);

				if (a == 6378388 && (b == 6356911.946 || b == 6356911 || b == 6356912))
				{
					b = 6356911.946;
					name = "Hayford";
				}

				break;
			}
			case 8:
				// Earth model assumed spherical with radius 6371200 m, but the horizontal datum of the resulting
				// latitude/longitude field is the WGS84 reference frame
				a = b = 6371200;
				break;
			case 9:
				//  Earth represented by the Ordnance Survey Great Britain 1936 Datum, using the Airy 1830 Spheroid,
				//  the Greenwich meridian as 0 longitude, and the Newlyn datum as mean sea level, 0 height
				a = 6377563.396;
				b = 6356256.909;
				break;
			default:
			{
				logr.Fatal("Unknown shape of earth in grib: " + to_string(flag));
				himan::Abort();
			}
		}
	}

	// Fixing invalid grib metadata....

	if (a == 63712200. || b == 63712200. || a == 637120. || b == 637120.)
	{
		logr.Warning(fmt::format("Invalid earth shape found: a={}, b={}\n", a, b));
		a = b = 6371220.;
	}
	else if (a == 63674700. || b == 63674700.)
	{
		logr.Warning(fmt::format("Invalid earth shape found: a={}, b={}\n", a, b));
		a = b = 6367470.;
	}

	return himan::earth_shape<double>(a, b, name);
}

unique_ptr<himan::grid> ReadAreaAndGrid(const NFmiGribMessage& message, const producer& prod)
{
	bool iNegative = message.IScansNegatively();
	bool jPositive = message.JScansPositively();

	HPScanningMode m = kUnknownScanningMode;

	if (!iNegative && !jPositive)
	{
		m = kTopLeft;
	}
	else if (iNegative && !jPositive)
	{
		m = kTopRight;
	}
	else if (iNegative && jPositive)
	{
		m = kBottomRight;
	}
	else if (!iNegative && jPositive)
	{
		m = kBottomLeft;
	}
	else
	{
		throw runtime_error("WHAT?");
	}

	double X0 = message.X0();
	double Y0 = message.Y0();

	// GRIB2 has longitude 0 .. 360, but in Himan we internally normalize it to -180 .. 180
	//
	// Make conversion to GRIB1 style coordinates, but in the long run we should figure out how to
	// handle grib 1 & grib 2 longitude values in a smart way. (a single geometry
	// can have coordinates in both ways!)

	if (X0 > 180)
	{
		X0 -= 360.;
	}

	const himan::point firstPoint(X0, Y0);

	unique_ptr<grid> newGrid;

	auto earth = ReadEarthShape(message);

	long grid_type;

	if (message.Edition() == 2 && (message.GridType() == 140 || message.GridType() == 90))
	{
		// No grib1 equivalent (lambert equal area), or the grib2 -> himan mapping
		// is not available in all fmigrib versions (space view, template 3.90)
		grid_type = message.GridType();
	}
	else
	{
		grid_type = message.NormalizedGridType();
	}

	switch (grid_type)
	{
		case 0:
		{
			newGrid = grid_cache::Instance().Get<latitude_longitude_grid>(
			    m, firstPoint, static_cast<size_t>(message.SizeX()), static_cast<size_t>(message.SizeY()),
			    message.iDirectionIncrement(), message.jDirectionIncrement(), earth);
			break;
		}
		case 3:
		{
			newGrid = grid_cache::Instance().Get<lambert_conformal_grid>(
			    m, firstPoint, message.SizeX(), message.SizeY(), message.XLengthInMeters(), message.YLengthInMeters(),
			    message.GridOrientation(), static_cast<double>(message.GetDoubleKey("Latin1InDegrees")),
			    static_cast<double>(message.GetDoubleKey("Latin2InDegrees")), earth, false);
			break;
		}

		case 4:
		{
			if (m == kTopLeft || m == kUnknownScanningMode)
			{
				newGrid = unique_ptr<reduced_gaussian_grid>(new reduced_gaussian_grid);
				reduced_gaussian_grid* const gg = dynamic_cast<reduced_gaussian_grid*>(newGrid.get());

				gg->N(static_cast<int>(message.GetLongKey("N")));
				gg->NumberOfPointsAlongParallels(message.PL());
				gg->EarthShape(earth);

				break;
			}
			break;
		}

		case 5:
		{
			const double lad = (message.Edition() == 2) ? message.GetDoubleKey("LaDInDegrees") : 60.;

			newGrid = grid_cache::Instance().Get<stereographic_grid>(
			    m, firstPoint, message.SizeX(), message.SizeY(), message.XLengthInMeters(), message.YLengthInMeters(),
			    message.GridOrientation(), 90., lad, earth, false);
			break;
		}

		case 10:
		{
			newGrid = grid_cache::Instance().Get<rotated_latitude_longitude_grid>(
			    m, firstPoint, static_cast<size_t>(message.SizeX()), static_cast<size_t>(message.SizeY()),
			    message.iDirectionIncrement(), message.jDirectionIncrement(), earth,
			    point(message.SouthPoleX(), message.SouthPoleY()));
			break;
		}
		case 6:
		{
			// For some reason tm has DiInMetres and DjInMetres, whereas other
			// projections have DxInMetres and DyInMetres
			const auto di = message.GetDoubleKey("DiInMetres");
			const auto dj = message.GetDoubleKey("DjInMetres");
			const auto fe = message.GetDoubleKey("XRInMetres");
			const auto fn = message.GetDoubleKey("YRInMetres");
			const auto sp = message.GetDoubleKey("latitudeOfReferencePointInDegrees");
			const auto scale = message.GetDoubleKey("scaleFactorAtReferencePoint");
			const auto ori = message.GetDoubleKey("longitudeOfReferencePointInDegrees");
			// tm gives first point as projected
			X0 = message.GetDoubleKey("X1InGridLengths");
			Y0 = message.GetDoubleKey("Y1InGridLengths");

			newGrid = grid_cache::Instance().Get<transverse_mercator_grid>(
			    m, point(X0, Y0), message.SizeX(), message.SizeY(), di, dj, ori, sp, scale, fe, fn, earth, true);

			break;
		}
		case 140:
		{
			double centralLongitude = static_cast<double>(message.GetDoubleKey("centralLongitudeInDegrees"));
			double standardParallel = static_cast<double>(message.GetDoubleKey("standardParallelInDegrees"));

			newGrid = grid_cache::Instance().Get<lambert_equal_area_grid>(
			    m, firstPoint, message.SizeX(), message.SizeY(), message.XLengthInMeters(), message.YLengthInMeters(),
			    centralLongitude, standardParallel, earth, false);
			break;
		}

		case 90:
		{
			if (message.Edition() != 2)
			{
				logger logr("grib");
				// grib1 has space view as data representation type 90, but
				// it cannot express a sub-pixel sub-satellite point (Xp, Yp are
				// integer grid lengths) or an arbitrary earth ellipsoid
				logr.Fatal("Geostationary grid is only supported with grib2");
				himan::Abort();
			}

			if (!geostationary_grid::IsSupportedScanningMode(m))
			{
				logger logr("grib");
				logr.Fatal(
				    fmt::format("Geostationary grid scanning mode {} is not supported", HPScanningModeToString.at(m)));
				himan::Abort();
			}

			const long xo = message.GetLongKey("Xo");
			const long yo = message.GetLongKey("Yo");

			if (xo != 0 || yo != 0)
			{
				logger logr("grib");
				logr.Fatal(fmt::format("Only full disk geostationary grids are supported (Xo={}, Yo={})", xo, yo));
				himan::Abort();
			}

			const long orientation = message.GetLongKey("orientationOfTheGrid");

			if (orientation != 0)
			{
				logger logr("grib");
				logr.Fatal(fmt::format("Geostationary grid orientation {} is not supported", orientation));
				himan::Abort();
			}

			// The sweep axis of the instrument is not encoded in grib; default to 'y'
			// which is used by EUMETSAT satellites (MSG, MTG).

			newGrid = grid_cache::Instance().Get<geostationary_grid>(
			    m, static_cast<size_t>(message.SizeX()), static_cast<size_t>(message.SizeY()), message.GetLongKey("Nr"),
			    message.GetLongKey("dx"), message.GetLongKey("dy"), message.GetLongKey("Xp"), message.GetLongKey("Yp"),
			    message.GetLongKey("longitudeOfSubSatellitePoint"), message.GetLongKey("latitudeOfSubSatellitePoint"),
			    earth, 'y', string());
			break;
		}

		default:
			logger logr("grib");
			logr.Fatal("Unsupported grid type: " + to_string(message.NormalizedGridType()));
			himan::Abort();
	}

	newGrid->UVRelativeToGrid(message.UVRelativeToGrid());

	return newGrid;
}

himan::param ReadParam(const search_options& options, const producer& prod, const NFmiGribMessage& message,
                       bool trustMetadata)
{
	param p;

	long number = message.ParameterNumber();

	shared_ptr<radon> r;

	auto dbtype = options.configuration->DatabaseType();
	logger logr("grib");

	if (trustMetadata)
	{
		// Metadata validation is disabled and the location of this message is known
		// (file, offset and message number). Trust that the message contains the parameter
		// that was requested and skip the database lookup.

		p = options.param;

		p.GribParameter(number);

		if (message.Edition() == 1)
		{
			p.GribTableVersion(message.Table2Version());
		}
		else
		{
			p.GribDiscipline(message.ParameterDiscipline());
			p.GribCategory(message.ParameterCategory());
		}
	}
	else if (message.Edition() == 1)
	{
		long no_vers = message.Table2Version();

		long timeRangeIndicator = message.TimeRangeIndicator();

		string parmName = "";
		int parmId = 0;

		if (dbtype == kRadon)
		{
			r = GET_PLUGIN(radon);

			auto parminfo = r->RadonDB().GetParameterFromGrib1(prod.Id(), no_vers, number, timeRangeIndicator,
			                                                   message.NormalizedLevelType(),
			                                                   static_cast<double>(message.LevelValue()));

			if (!parminfo.empty())
			{
				parmName = parminfo["name"];
				parmId = std::stoi(parminfo["id"]);
			}
		}

		if (parmName.empty() && dbtype == kNoDatabase)
		{
			parmName =
			    GetParamNameFromGribShortName(options.configuration->ParamFile(), message.GetStringKey("shortName"));

			if (parmName.empty())
			{
				logr.Warning(fmt::format("Parameter mapping for shortName '{}' not found in '{}'",
				                         message.GetStringKey("shortName"), options.configuration->ParamFile()));
			}
		}

		if (parmName.empty())
		{
			if (dbtype != kNoDatabase)
			{
				logr.Warning(
				    fmt::format("Parameter name not found from {} for producer: {} table version: {} number: {} "
				                "timeRangeIndicator: {}",
				                HPDatabaseTypeToString.at(dbtype), prod.Id(), no_vers, number, timeRangeIndicator));

				if (options.configuration->ValidateMetadata())
				{
					throw kFileMetaDataNotFound;
				}
			}
		}
		else
		{
			p.Name(parmName);
			p.Id(parmId);
		}

		p.GribParameter(number);
		p.GribTableVersion(no_vers);

		// Determine aggregation

		aggregation a;

		switch (timeRangeIndicator)
		{
			case 0:   // forecast
			case 1:   // analysis
			case 10:  // forecast with timestep > 255
				if (prod.Id() == 131 || prod.Id() == 134)
				{
					// yeah, sometimes timeRangeIndicator=0 even if shortName=tp,
					// what can we do :shrug:
					a = util::GetAggregationFromParamName(p.Name(), forecast_time());

					if (a.Type() != kUnknownAggregationType)
					{
						// only P1 used in grib if tri=0/1
						if (timeRangeIndicator <= 1)
						{
							a.TimeDuration(DurationFromTimeRange(message.UnitOfTimeRange()) *
							               static_cast<int>(message.P1()));
						}
						else if (timeRangeIndicator == 10)
						{
							int step = (static_cast<int>(message.P1()) << 8) | static_cast<int>(message.P2());
							a.TimeDuration(DurationFromTimeRange(message.UnitOfTimeRange()) * step);
						}
					}
				}
				break;

			case 2:  // typically max / min
			{
				a = util::GetAggregationFromParamName(parmName, forecast_time());
				const auto td =
				    DurationFromTimeRange(message.UnitOfTimeRange()) * static_cast<int>(message.P2() - message.P1());

				a.TimeDuration(td);
				a.TimeOffset(td * -1);
			}
			break;

			case 3:  // average
				a.Type(kAverage);
				a.TimeDuration(DurationFromTimeRange(message.UnitOfTimeRange()) *
				               static_cast<int>(message.P2() - message.P1()));
				break;
			case 4:  // accumulation
				a.Type(kAccumulation);
				a.TimeDuration(DurationFromTimeRange(message.UnitOfTimeRange()) *
				               static_cast<int>(message.P2() - message.P1()));
				break;
		}

		if (a.Type() != kUnknownAggregationType)
		{
			p.Aggregation(a);
		}
	}
	else
	{
		aggregation a;
		processing_type pt;

		const long unitForTimeRange = message.GetLongKey("indicatorOfUnitForTimeRange");
		const long category = message.ParameterCategory();
		const long discipline = message.ParameterDiscipline();
		long tosp = (message.TypeOfStatisticalProcessing() == -999) ? -1 : message.TypeOfStatisticalProcessing();

		// If there is no time aggregation, set td values to "not_a_time_duration" to indicate
		// that there is no time aggregation (aggregation is done in some other dimension)
		const auto td = (message.LengthOfTimeRange() == 0)
		                    ? himan::time_duration()
		                    : DurationFromTimeRange(unitForTimeRange) * static_cast<int>(message.LengthOfTimeRange());

		// Type of statistical processign key is defined only for
		// parameters "in a continuous or non-continuous time interval"
		switch (tosp)
		{
			case 0:  // Average
				a.Type(kAverage);
				a.TimeDuration(td);
				break;

			case 1:  // Accumulation
				a.Type(kAccumulation);
				a.TimeDuration(td);
				break;

			case 2:  // Maximum
				a.Type(kMaximum);
				a.TimeDuration(td);
				break;

			case 3:  // Minimum
				a.Type(kMinimum);
				a.TimeDuration(td);
				break;
			case 6:  // Standard deviation
				pt.Type(kStandardDeviation);
				break;
		}

		// "derivedForecasts" is defined also for
		// "at a point in time"
		const long df = message.GetLongKey("derivedForecast");

		switch (df)
		{
			case 0:  // Unweighted Mean of All Members
			case 1:  // Weighted Mean of All Members
				pt.Type(kMean);
				break;
			case 2:  // Standard Deviation with respect to Cluster Mean
				pt.Type(kStandardDeviation);
				break;
			case 4:  // Spread of All Members
				pt.Type(kSpread);
				break;
			case 199:  // Extreme Forecast Index
				pt.Type(kEFI);
				break;
		}

		// ... and of course "productDefinitionTemplateNumber" for probability products
		const long pdtn = message.GetLongKey("productDefinitionTemplateNumber");

		if (pdtn == 5 || pdtn == 9)
		{
			// 5: Probability forecasts at a horizontal level or in a horizontal layer at a point in time
			// 9: Probability forecasts at a horizontal level or in a horizontal layer in a continuous or
			// non-continuous time interval
			const long probType = message.GetLongKey("probabilityType");
			const long scaleFactorLower = message.GetLongKey("scaleFactorOfLowerLimit");
			const long scaledValueLower = message.GetLongKey("scaledValueOfLowerLimit");
			const long scaleFactorUpper = message.GetLongKey("scaleFactorOfUpperLimit");
			const long scaledValueUpper = message.GetLongKey("scaledValueOfUpperLimit");

			switch (probType)
			{
				case 0:  // Probability of event below lower limit
					pt.Type(kProbabilityLessThan);
					pt.Value(ApplyScaling(scaledValueLower, scaleFactorLower));
					break;
				case 1:  // Probability of event above upper limit
					pt.Type(kProbabilityGreaterThan);
					pt.Value(ApplyScaling(scaledValueUpper, scaleFactorUpper));
					break;
				default:
					break;
			}
		}
		else if (pdtn == 6 || pdtn == 10)
		{
			// 6: Percentile forecasts at a horizontal level or in a horizontal layer at a point in time
			// 10: Percentile forecasts at a horizontal level or in a horizontal layer in a continuous or
			// non-continuous time interval

			pt.Type(kFractile);
			pt.Value(static_cast<double>(message.GetLongKey("percentileValue")));
		}

		string parmName = "";
		int parmId = 0;

		if (dbtype == kRadon)
		{
			r = GET_PLUGIN(radon);

			// Because database table param_grib2 has only column 'type_of_statistical_processing',
			// we have to use grib2 key 'derivedForecast' to fake the value. When grib2 has
			// productDefinitionTemplateNumber, the statistical processing is not given with
			// 'typeOfStatisticalProcessing' but with 'derivedForecast'.

			long effective_tosp = tosp;

			if (tosp == -1)
			{
				switch (pt.Type())
				{
					case kMean:
						effective_tosp = 0;
						break;
					case kStandardDeviation:
						effective_tosp = 6;
						break;
					default:
						break;
				}
			}

			if (tosp != effective_tosp)
			{
				logr.Trace(fmt::format("Changing typeOfStatisticatalProcessing to {} as param processing type is {}",
				                       effective_tosp, HPProcessingTypeToString.at(pt.Type())));
			}

			tosp = effective_tosp;

			auto parminfo =
			    r->RadonDB().GetParameterFromGrib2(prod.Id(), discipline, category, number, message.LevelType(),
			                                       static_cast<double>(message.LevelValue()), tosp);

			if (parminfo.size())
			{
				parmName = parminfo["name"];
				parmId = std::stoi(parminfo["id"]);
			}
		}

		if (parmName.empty() && dbtype == kNoDatabase)
		{
			parmName =
			    GetParamNameFromGribShortName(options.configuration->ParamFile(), message.GetStringKey("shortName"));

			if (parmName.empty())
			{
				logr.Warning(fmt::format("Parameter mapping for shortName '{}' not found in '{}'",
				                         message.GetStringKey("shortName"), options.configuration->ParamFile()));
			}
		}

		if (parmName.empty())
		{
			if (dbtype != kNoDatabase)
			{
				logr.Warning(
				    fmt::format("Parameter name not found from database for producer: {} discipline: {}, category: {}, "
				                "number: {}, statistical processing: {}",
				                prod.Id(), discipline, category, number, tosp));

				if (options.configuration->ValidateMetadata())
				{
					throw kFileMetaDataNotFound;
				}
			}
		}
		else
		{
			p.Name(parmName);
			p.Id(parmId);
		}

		p.GribParameter(number);
		p.GribDiscipline(discipline);
		p.GribCategory(category);

		if (a.TimeDuration().Empty() == false)
		{
			p.Aggregation(a);
		}
		if (pt.Type() != kUnknownProcessingType)
		{
			const int numMemb = static_cast<int>(message.GetLongKey("numberOfForecastsInEnsemble"));
			pt.NumberOfEnsembleMembers(numMemb == INVALID_INT_VALUE ? kHPMissingInt : numMemb);
			p.ProcessingType(pt);
		}
	}

	string unit = message.ParameterUnit();

	if (unit == "K")
	{
		p.Unit(kK);
	}
	else if (unit == "Pa s-1" || unit == "Pa s**-1")
	{
		p.Unit(kPas);
	}
	else if (unit == "%")
	{
		p.Unit(kPrcnt);
	}
	else if (unit == "m s**-1" || unit == "m s-1")
	{
		p.Unit(kMs);
	}
	else if (unit == "m" || unit == "m of water equivalent")
	{
		p.Unit(kM);
	}
	else if (unit == "mm")
	{
		p.Unit(kMm);
	}
	else if (unit == "Pa")
	{
		p.Unit(kPa);
	}
	else if (unit == "m**2 s**-2")
	{
		p.Unit(kGph);
	}
	else if (unit == "kg kg**-1")
	{
		p.Unit(kKgkg);
	}
	else if (unit == "J m**-2")
	{
		p.Unit(kJm2);
	}
	else if (unit == "kg m**-2")
	{
		p.Unit(kKgm2);
	}
	else if (unit == "hPa")
	{
		p.Unit(kHPa);
	}
	else
	{
		logr.Trace("Unable to determine himan parameter unit for grib unit " + message.ParameterUnit());
	}

	p.InterpolationMethod(options.param.InterpolationMethod());

	return p;
}

himan::forecast_time ReadTime(const NFmiGribMessage& message)
{
	string dataDate = to_string(message.DataDate());

	/*
	 * dataTime is HH24MM in long datatype.
	 * So, for example analysistime 00 is 0, and 06 is 600.
	 */

	long dt = message.DataTime();
	char fmt[5];
	snprintf(fmt, 5, "%04ld", dt);

	long step = message.NormalizedStep(true, true);

	string originDateTimeStr = dataDate + string(fmt);
	raw_time originDateTime(originDateTimeStr, "%Y%m%d%H%M");

	forecast_time t(originDateTime, originDateTime);

	long unitOfTimeRange = message.NormalizedUnitOfTimeRange();

	HPTimeResolution timeResolution = kUnknownTimeResolution;

	switch (unitOfTimeRange)
	{
		case 1:
		case 10:
		case 11:
		case 12:
			timeResolution = kHourResolution;
			break;

		case 0:
		case 13:
		case 14:
			timeResolution = kMinuteResolution;
			break;

		case 254:
			timeResolution = kSecondResolution;
			break;

		default:
			logger logr("grib");
			logr.Warning("Unsupported unit of time range: " + to_string(unitOfTimeRange));
			break;
	}

	t.ValidDateTime().Adjust(timeResolution, static_cast<int>(step));

	return t;
}

himan::level ReadLevel(const search_options& opts, const producer& prod, const NFmiGribMessage& message)
{
	himan::HPLevelType levelType = kUnknownLevel;
	logger logr("grib");

	if (opts.configuration->DatabaseType() == kNoDatabase)
	{
		// Minimal set of levels for those who might try to run himan
		// without a database connection
		const long gribLevel = message.NormalizedLevelType();

		switch (gribLevel)
		{
			case 1:
				levelType = himan::kGround;
				break;
			case 8:
				levelType = himan::kTopOfAtmosphere;
				break;
			case 100:
				levelType = himan::kPressure;
				break;
			case 105:
				levelType = himan::kHeight;
				break;
			case 109:
				levelType = himan::kHybrid;
				break;
			default:
				logr.Fatal("Unsupported level type for no database mode: " + to_string(gribLevel));
				himan::Abort();
		}
	}
	else
	{
		long gribLevelType = message.LevelType();
		const long edition = message.Edition();

		if (edition == 2)
		{
			// Special cases checked *before* checking database, because we possibly change
			// level numbers here.

			// 1. In grib2 also typeOfSecondFixedSurface is set. Radon database does
			// not support this currently, these files seem to be very rare.

			const long gribLevelType2 = message.GetLongKey("typeOfSecondFixedSurface");

			if (gribLevelType == 1 && gribLevelType2 == 8)
			{
				// In this particular case levels GROUND and TOP are defined
				// Change the level to ENTATM. Note: metadata is only changed
				// in database, file metadata is left the same. This means
				// that if reading program validates metadata, it will notice
				// the difference.
				// This behavior was inherited from grid_to_radon program.

				gribLevelType = 10;
			}
		}

		auto r = GET_PLUGIN(radon);

		auto levelInfo = r->RadonDB().GetLevelFromGrib(prod.Id(), gribLevelType, message.Edition());

		if (levelInfo.empty())
		{
			logr.Error("Unsupported level type for producer " + to_string(prod.Id()) + ": " + to_string(gribLevelType) +
			           ", grib edition " + to_string(message.Edition()));
			throw kFileMetaDataNotFound;
		}

		string levelName = levelInfo["name"];
		boost::algorithm::to_lower(levelName);

		if (edition == 2)
		{
			// Special cases checked *after* checking database.

			// 1. Check if we have a height_layer, which in grib2 is first and second leveltype 103.

			const long gribLevelType2 = message.GetLongKey("typeOfSecondFixedSurface");

			if (gribLevelType == 103 && gribLevelType2 == 103)
			{
				const long levelValue2 = message.LevelValue2();

				if (levelValue2 != -999 && levelValue2 != 214748364700)
				{
					levelName = "height_layer";
				}
			}
		}

		try
		{
			levelType = HPStringToLevelType.at(levelName);
		}
		catch (const std::out_of_range& e)
		{
			logr.Error(fmt::format("Failed to match database level name '{}' to enum", levelName));
			throw e;
		}
	}

	himan::level l;

	switch (levelType)
	{
		case himan::kHeightLayer:
		{
			// backward compatibility; remove when height_layer is written to radon in grib2
			if (message.Edition() == 1)
			{
				l = level(levelType, 100 * static_cast<double>(message.LevelValue()),
				          100 * static_cast<double>(message.LevelValue2()));
			}
			else
			{
				const double v1 = static_cast<double>(message.LevelValue());
				const double s1 = static_cast<double>(message.GetLongKey("scaleFactorOfFirstFixedSurface"));
				const double v2 = static_cast<double>(message.LevelValue2());
				const double s2 = static_cast<double>(message.GetLongKey("scaleFactorOfSecondFixedSurface"));
				l = level(levelType, v1 * pow(10, -s1), v2 * pow(10, -s2));
			}
		}
		break;
		case himan::kGroundDepth:
		case himan::kPressureDelta:
		case kGeneralizedVerticalLayer:
		{
			long gribLevelValue2 = message.LevelValue2();
			// Missing in grib is all bits set
			if (gribLevelValue2 == 2147483647)
			{
				gribLevelValue2 = -1;
			}

			l = level(levelType, static_cast<float>(message.LevelValue()), static_cast<float>(gribLevelValue2));
		}
		break;

		default:
			l = level(levelType, static_cast<float>(message.LevelValue()));
			break;
	}

	return l;
}

himan::producer ReadProducer(const search_options& options, const NFmiGribMessage& message)
{
	long centre = message.Centre();
	long process = message.Process();

	producer prod(centre, process);

	logger logr("grib");

	if (options.configuration->DatabaseType() == kRadon)
	{
		// Do a double check and fetch the fmi producer id from database.

		auto r = GET_PLUGIN(radon);

		if (centre == 98)
		{
			// legacy: for ECMWF must still separate between different produces
			// based on forecast type
			// future goal: forecast type is not a producer property
			long typeId = 1;  // deterministic forecast, default
			long msgType = message.ForecastType();
			long pdtn = message.ProductDefinitionTemplateNumber();  // returns -999 for grib1

			if ((pdtn >= 2 && pdtn <= 4) || (pdtn >= 12 && pdtn <= 14))
			{
				// "Derived forecasts based on all ensemble members ..."
				// We store these to ENS producer
				msgType = 3;
			}

			if (msgType == 2)
			{
				typeId = 2;  // ANALYSIS
			}
			else if (msgType == 3 || msgType == 4)
			{
				typeId = 3;  // ENSEMBLE
			}

			auto prodInfo = r->RadonDB().GetProducerFromGrib(centre, process, typeId);

			if (!prodInfo.empty())
			{
				prod.Id(stoi(prodInfo["id"]));
				return prod;
			}

			if (process <= 160 && process >= 142)
			{
				if (message.ForecastType() <= 2)
				{
					prod.Id(131);
				}
				else if (message.ForecastType() >= 3)
				{
					prod.Id(134);
				}
			}
			else
			{
				logr.Warning("Producer information not found from database for centre " + to_string(centre) +
				             ", process " + to_string(process));
			}
		}
		else
		{
			auto prodInfo = r->RadonDB().GetProducerFromGrib(centre, process);
			if (prodInfo.empty())
			{
				logr.Warning("Producer information not found from database for centre " + to_string(centre) +
				             ", process " + to_string(process));
			}
			else if (prodInfo.size() >= 1)
			{
				prod.Id(stoi(prodInfo[0]["id"]));
				if (prodInfo.size() > 1)
				{
					logr.Warning("More than producer definition found from radon for centre " + to_string(centre) +
					             ", process " + to_string(process) + ", selecting first one=" + prodInfo[0]["Id"]);
				}
			}
		}
	}

	return prod;
}

template <typename T>
void ReadDataValues(vector<T>& values, const NFmiGribMessage& msg)
{
	double* arr = new double[values.size()];
	size_t len = msg.ValuesLength();
	msg.GetValues(arr, &len, himan::MissingDouble());

	replace_copy_if(
	    arr, arr + values.size(), values.begin(), [](const double& val) { return himan::IsMissing(val); },
	    himan::MissingValue<T>());

	delete[] arr;
}

template <>
void ReadDataValues(vector<double>& values, const NFmiGribMessage& msg)
{
	size_t len = msg.ValuesLength();
	msg.GetValues(values.data(), &len, himan::MissingDouble());
}

template <typename T>
void ReadData(shared_ptr<info<T>> newInfo, bool readPackedData, const NFmiGribMessage& message)
{
	auto& dm = newInfo->Data();

	bool decodePrecipitationForm = false;

	logger logr("grib");

	const auto paramName = newInfo->Param().Name();

	// Decode GRIB2 precipitation type to match ours, except if producer is Metcoop: they use the
	// same number but do not use the numbers defined by WMO.
	//
	// Metcoop numbering matches ours with two additional numbers:
	// * graupel = 6
	// * hail    = 7

	if (message.Edition() == 2 && message.Centre() != 251 && IsPrecipitationForm(paramName))
	{
		decodePrecipitationForm = true;
	}

#if defined GRIB_READ_PACKED_DATA && defined HAVE_CUDA

	if (readPackedData && decodePrecipitationForm == false && message.PackingType() == "grid_simple")
	{
		// Get coefficient information

		double bsf = static_cast<double>(message.BinaryScaleFactor());
		double dsf = static_cast<double>(message.DecimalScaleFactor());
		double rv = message.ReferenceValue();
		int bpv = static_cast<int>(message.BitsPerValue());

		auto packed = make_shared<simple_packed>(bpv, util::ToPower(bsf, 2), util::ToPower(-dsf, 10), rv);

		// Get packed values from grib

		size_t len = message.PackedValuesLength();
		int* unpackedBitmap = 0;

		packed->unpackedLength = message.SizeX() * message.SizeY();

		if (len > 0)
		{
			ASSERT(packed->data == 0);
			CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&packed->data), len * sizeof(unsigned char)));

			message.PackedValues(packed->data);
			packed->packedLength = len;

			logr.Trace("Retrieved " + to_string(len) + " bytes of packed data from grib");
		}
		else
		{
			logr.Trace("Grid is constant or empty");
		}

		if (message.Bitmap())
		{
			size_t bitmap_len = message.BytesLength("bitmap");
			size_t bitmap_size = static_cast<size_t>(ceil(static_cast<double>(bitmap_len) / 8));

			logr.Trace("Grib has bitmap, length " + to_string(bitmap_len) + " size " + to_string(bitmap_size) +
			           " bytes");

			CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&unpackedBitmap), bitmap_len * sizeof(int)));

			unsigned char* bitmap = new unsigned char[bitmap_size];

			message.Bytes("bitmap", bitmap);

			UnpackBitmap(bitmap, unpackedBitmap, bitmap_size, bitmap_len);

			packed->bitmap = unpackedBitmap;
			packed->bitmapLength = bitmap_len;

			delete[] bitmap;
		}
		auto b = newInfo->Base();
		b->pdata = move(packed);
	}
	else
#endif
	{
		ReadDataValues<T>(dm.Values(), message);

		if (decodePrecipitationForm)
		{
			logr.Trace("Decoding precipitation form grib2 values");
			DecodePrecipitationFormFromGrib2(dm.Values());
		}

		logr.Trace("Retrieved " + std::to_string(dm.Size() * sizeof(T)) + " bytes of unpacked data from grib");
	}
}

template <typename T>
bool grib::CreateInfoFromGrib(const search_options& options, bool readPackedData, message_selection selection,
                              shared_ptr<info<T>> newInfo, const NFmiGribMessage& message, bool readData) const
{
	bool dataIsValid = true;
	const bool validate = options.configuration->ValidateMetadata();
	const bool forceCaching = (selection == message_selection::kAllMessages);

	// The location of the message was known beforehand, so if the user has disabled metadata
	// validation, we can trust that the message contains the data that was requested.

	const bool trustMetadata = (selection == message_selection::kExactMessage && validate == false);

	auto prod = ReadProducer(options, message);

	if (options.prod.Process() != prod.Process() || options.prod.Centre() != prod.Centre())
	{
		if (!forceCaching)
		{
			itsLogger.Trace("centre/process do not match: " + to_string(options.prod.Process()) + " vs " +
			                to_string(prod.Process()));
			itsLogger.Trace("centre/process do not match: " + to_string(options.prod.Centre()) + " vs " +
			                to_string(prod.Centre()));
		}
	}

	auto p = ReadParam(options, prod, message, trustMetadata);

	if (p.Name() == param().Name())
	{
		// Parameter of this message could not be identified. The message cannot be used:
		// it can't be matched against the request, and if it was written to cache, all
		// unidentified messages of the file would share the same cache key.

		itsLogger.Trace("Parameter of the message could not be determined, skipping message");
		return false;
	}

	if (p != options.param)
	{
		if (forceCaching)
		{
			dataIsValid = false;
		}
		else if (validate)
		{
			itsLogger.Warning(
			    fmt::format("Parameter does not match, requested: {} found: {}", options.param.Name(), p.Name()));
			itsLogger.Warning(fmt::format("Aggregation requested: {} found: {}",
			                              static_cast<string>(options.param.Aggregation()),
			                              static_cast<string>(p.Aggregation())));
			itsLogger.Warning(fmt::format("Processing type requested: {} found: {}",
			                              static_cast<string>(options.param.ProcessingType()),
			                              static_cast<string>(p.ProcessingType())));
			return false;
		}
	}

	auto t = ReadTime(message);

	if (t != options.time)
	{
		if (forceCaching)
		{
			dataIsValid = false;
		}
		else if (validate)
		{
			forecast_time optsTime(options.time);

			itsLogger.Warning("Times do not match");

			if (optsTime.OriginDateTime() != t.OriginDateTime())
			{
				itsLogger.Warning(fmt::format("Requested OriginDateTime: {} found: {}",
				                              optsTime.OriginDateTime().String(), t.OriginDateTime().String()));
			}

			if (optsTime.ValidDateTime() != t.ValidDateTime())
			{
				itsLogger.Warning(fmt::format("Requested ValidDateTime: {} found: {}",
				                              optsTime.ValidDateTime().String(), t.ValidDateTime().String()));
			}

			return false;
		}
	}

	auto l = ReadLevel(options, prod, message);

	if (l != options.level)
	{
		if (forceCaching)
		{
			dataIsValid = false;
		}
		else if (validate)
		{
			itsLogger.Warning(fmt::format("Level does not match, requested: {} found: {}",
			                              static_cast<string>(options.level), static_cast<string>(l)));

			return false;
		}
	}

	forecast_type ty(static_cast<HPForecastType>(message.ForecastType()),
	                 static_cast<double>(message.ForecastTypeValue()));

	if (options.ftype.Type() != ty.Type() || options.ftype.Value() != ty.Value())
	{
		if (forceCaching)
		{
			dataIsValid = false;
		}
		else if (validate)
		{
			itsLogger.Warning(fmt::format("Forecast type does not match, requested: {} found: {}",
			                              static_cast<string>(options.ftype), static_cast<string>(ty)));
			return false;
		}
	}

	// END VALIDATION OF SEARCH PARAMETERS

	newInfo->Producer(prod);

	if (l.Type() == himan::kHybrid)
	{
		const long pvPresent = message.GetLongKey("PVPresent");

		if (pvPresent)
		{
			std::vector<double> ab = message.PV();
			l.AB(ab);
		}
	}

	newInfo->template Iterator<param>().Add({p});
	newInfo->template Iterator<forecast_time>().Add({t});
	newInfo->template Iterator<level>().Add({l});
	newInfo->template Iterator<forecast_type>().Add({ty});

	unique_ptr<grid> newGrid = ReadAreaAndGrid(message, prod);

	ASSERT(newGrid);

	if (readData)
	{
		auto b = make_shared<base<T>>();
		b->grid = shared_ptr<grid>(newGrid->Clone());
		newInfo->Create(b, readData);
	}
	else
	{
		newInfo->Create(move(newGrid), readData);
	}

	// Set descriptors

	newInfo->template Find<param>(p);
	newInfo->template Find<forecast_time>(t);
	newInfo->template Find<level>(l);
	newInfo->template Find<forecast_type>(ty);

	if (readData == false)
	{
		return true;
	}

	/*
	 * Read data from grib. If interpolation is required, it's better to do the unpacking
	 * at host to avoid unnecessary copying between CPU and GPU.
	 */

	ReadData(newInfo, readPackedData && (*options.configuration->BaseGrid() == *newInfo->Grid()), message);

	if (!dataIsValid)
	{
		return false;
	}

	newInfo->First();
	return true;
}

template bool grib::CreateInfoFromGrib<double>(const search_options&, bool, message_selection, shared_ptr<info<double>>,
                                               const NFmiGribMessage&, bool) const;

template <typename T>
bool grib::CreateInfoFromGrib(const search_options& options, bool readPackedData, bool forceCaching,
                              shared_ptr<info<T>> newInfo, const NFmiGribMessage& message, bool readData) const
{
	// The location of the message is not known, so all metadata has to be read from the
	// message itself.

	return CreateInfoFromGrib<T>(options, readPackedData,
	                             forceCaching ? message_selection::kAllMessages : message_selection::kSearchFile,
	                             newInfo, message, readData);
}

template bool grib::CreateInfoFromGrib<double>(const search_options&, bool, bool, shared_ptr<info<double>>,
                                               const NFmiGribMessage&, bool) const;

vector<shared_ptr<himan::info<double>>> grib::FromFile(const file_information& theInputFile,
                                                       const search_options& options, bool readPackedData,
                                                       bool forceCaching) const
{
	return FromFile<double>(theInputFile, options, readPackedData, forceCaching);
}

template <typename T>
vector<shared_ptr<himan::info<T>>> grib::FromFile(const file_information& theInputFile, const search_options& options,
                                                  bool readPackedData, bool forceCaching) const
{
	vector<shared_ptr<himan::info<T>>> infos;

	timer aTimer(true);
	NFmiGrib reader;

	if (forceCaching || !theInputFile.offset)
	{
		// read all messages from local 'auxiliary' file
		if (!reader.Open(theInputFile.file_location))
		{
			itsLogger.Error("Opening file '" + theInputFile.file_location + "' failed");
			return infos;
		}

		// The metadata of each message has to be read from the message itself: it is the metadata
		// that separates the requested message from the other messages of the file, and when
		// reading auxiliary files to cache, each message is stored with its own metadata.

		const message_selection selection =
		    forceCaching ? message_selection::kAllMessages : message_selection::kSearchFile;

		while (reader.NextMessage())
		{
			auto newInfo = make_shared<info<T>>();

			const bool match = CreateInfoFromGrib(options, readPackedData, selection, newInfo, reader.Message());

			// When caching is forced, also the messages that do not match the request are
			// returned -- but only if their metadata was successfully read (an info that was
			// discarded has no dimensions).

			if (match || (forceCaching && newInfo->DimensionSize() > 0))
			{
				infos.push_back(newInfo);
				newInfo->First();
			}
		}
	}
	else
	{
		file_accessor fa;
		const buffer buf = fa.Read(theInputFile);

		if (!reader.ReadMessage(buf.data, buf.length))
		{
			itsLogger.Error("Creating GRIB message from memory failed");
			return infos;
		}

		auto newInfo = make_shared<info<T>>();

		if (CreateInfoFromGrib(options, readPackedData, message_selection::kExactMessage, newInfo, reader.Message()))
		{
			infos.push_back(newInfo);
			newInfo->First();
		}
	}

	if (infos.empty())
	{
		itsLogger.Warning(fmt::format("No matching messages found from file '{}'", theInputFile.file_location));
		return infos;
	}

	aTimer.Stop();

	const long duration = aTimer.GetTime();
	const auto bytes =
	    (theInputFile.length) ? theInputFile.length.value() : filesystem::file_size(theInputFile.file_location);
	const float speed = (static_cast<float>(bytes) / 1024.f / 1024.f) / (static_cast<float>(duration) / 1000.f);

	stringstream ss;
	ss.precision((speed < 1.) ? 1 : 0);

	for (const auto& info : infos)
	{
		ss << "Read '" << info->Param().Name() << "' from file '" << theInputFile.file_location << "' ";

		if (theInputFile.offset)
		{
			ss << "position " << theInputFile.offset.value() << ":" << bytes << " msg# "
			   << theInputFile.message_no.value();
		}

		ss << " (" << fixed << speed << " MB/s)";

		itsLogger.Debug(ss.str());
		ss.str("");
	}

	return infos;
}

template vector<shared_ptr<himan::info<double>>> grib::FromFile<double>(const file_information&, const search_options&,
                                                                        bool, bool) const;
template vector<shared_ptr<himan::info<float>>> grib::FromFile<float>(const file_information&, const search_options&,
                                                                      bool, bool) const;
template vector<shared_ptr<himan::info<short>>> grib::FromFile<short>(const file_information&, const search_options&,
                                                                      bool, bool) const;
template vector<shared_ptr<himan::info<unsigned char>>> grib::FromFile<unsigned char>(const file_information&,
                                                                                      const search_options&, bool,
                                                                                      bool) const;

/**
 * @brief UnpackBitmap
 *
 * Transform regular bitmap (unsigned char) to a int-based bitmap where each array key represents
 * an actual data value. If bitmap is zero for that key, zero is also put to the int array. If bitmap
 * is set for that key, the value is one.
 *
 * TODO: Change int-array to unpacked unsigned char array (reducing size 75%) or even not unpack bitmap beforehand
 * but do it
 * while computing stuff with the data array.
 *
 * @param bitmap Original bitmap read from grib
 * @param unpacked Unpacked bitmap where number of keys is the same as in the data array
 * @param len Length of original bitmap
 */

void UnpackBitmap(const unsigned char* __restrict__ bitmap, int* __restrict__ unpacked, size_t len, size_t unpackedLen)
{
	size_t i, idx = 0;
	int v = 1;

	for (i = 0; i < len; i++)
	{
		for (short j = 7; j >= 0; j--)
		{
			if (BitTest(bitmap[i], j))
			{
				unpacked[idx] = v++;
			}
			else
			{
				unpacked[idx] = 0;
			}

			if (++idx >= unpackedLen)
			{
				// packed data might not be aligned nicely along byte boundaries --
				// need to break from loop after final element has been processed
				break;
			}
		}
	}
}

std::string GetParamNameFromGribShortName(const std::string& paramFileName, const std::string& shortName)
{
	ifstream paramFile;
	paramFile.open(paramFileName, ios::in);

	if (!paramFile.is_open())
	{
		throw runtime_error("Unable to open file '" + paramFileName + "'");
	}

	string line, ret;

	while (getline(paramFile, line))
	{
		auto elems = himan::util::Split(line, ",");

		if (elems.size() == 2)
		{
			if (elems[0] == shortName)
			{
				ret = elems[1];
				break;
			}
		}
#ifdef DEBUG
		else
		{
			cout << "paramFile invalid line: '" << line << "'\n";
		}
#endif
	}

	paramFile.close();

	return ret;
}
