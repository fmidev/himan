#include "geotiff.h"
#include "cpl_conv.h"  // for CPLMalloc()
#include "file_accessor.h"
#include "filename.h"
#include "gdal_frmts.h"
#include "geostationary_grid.h"
#include "grid.h"
#include "lambert_conformal_grid.h"
#include "lambert_equal_area_grid.h"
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
#include <thread>

#include "plugin_factory.h"
#include "radon.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
#include "gdal_priv.h"

#pragma GCC diagnostic pop

using namespace himan;
using namespace himan::plugin;

namespace
{
// from s3.cpp
std::string StripProtocol(const std::string& str)
{
	const static std::regex r("^(https)|(http)|(s3)*://");

	return regex_replace(str, r, "");
}

// Files listed in radon carry their own server, which may differ from S3_HOSTNAME (the write host),
// and configuration option 's3_read' may require anonymous reads.
// Pass both to GDAL as options specific to the path of this file.

void SetS3ReadOptions(const file_information& finfo)
{
	const std::string path = fmt::format("/vsis3/{}", StripProtocol(finfo.file_location));

	if (s3::GetReadMode() == s3::read_mode::kUnsigned)
	{
		VSISetPathSpecificOption(path.c_str(), "AWS_NO_SIGN_REQUEST", "YES");
	}

	if (finfo.file_server.empty())
	{
		return;
	}

	const std::string host = StripProtocol(finfo.file_server);

	VSISetPathSpecificOption(path.c_str(), "AWS_S3_ENDPOINT", host.c_str());

	// Same rules as in s3.cpp: explicit http:// in server name or S3_PROTOCOL=http means http,
	// otherwise https

	const char* envproto = getenv("S3_PROTOCOL");
	const bool http = finfo.file_server.rfind("http://", 0) == 0 || (envproto && std::string(envproto) == "http");

	VSISetPathSpecificOption(path.c_str(), "AWS_HTTPS", http ? "NO" : "YES");

	// libs3 uses path style addressing; do the same unless user has chosen otherwise

	if (CPLGetConfigOption("AWS_VIRTUAL_HOSTING", nullptr) == nullptr)
	{
		VSISetPathSpecificOption(path.c_str(), "AWS_VIRTUAL_HOSTING", "FALSE");
	}

	// Region of AWS hosts is in the host name: s3.<region>.amazonaws.com

	if (host.find("amazonaws.com") != std::string::npos)
	{
		const auto tokens = util::Split(host, ".");

		if (tokens.size() == 4)
		{
			VSISetPathSpecificOption(path.c_str(), "AWS_REGION", tokens[1].c_str());
		}
	}
}
}  // namespace

struct GDALDatasetCloser
{
	void operator()(GDALDataset* ds) const
	{
		GDALClose(ds);
	}
};

typedef std::unique_ptr<GDALDataset, GDALDatasetCloser> GDALDatasetPtr;

void CheckGDALError(OGRErr errarg, const char* file, const int line);

#define GDAL_CHECK(errarg) CheckGDALError(errarg, __FILE__, __LINE__)

inline void CheckGDALError(OGRErr errarg, const char* file, const int line)
{
	if (errarg != OGRERR_NONE)
	{
		std::cerr << "Error at " << file << "(" << line << "): " << CPLGetLastErrorMsg() << std::endl;
		himan::Abort();
	}
}

template <typename T>
GDALDataType TypeToGDALType();

template <>
GDALDataType TypeToGDALType<unsigned char>()
{
	return GDT_Byte;
}

template <>
GDALDataType TypeToGDALType<short>()
{
	return GDT_Int16;
}

template <>
GDALDataType TypeToGDALType<float>()
{
	return GDT_Float32;
}

template <>
GDALDataType TypeToGDALType<double>()
{
	return GDT_Float64;
}

template <typename T>
T ConvertTo(const std::string& str)
{
	std::istringstream ss(str);
	T num;
	ss >> num;
	return num;
}

static std::once_flag oflag;

void CreateDirectory(const std::string& filename)
{
	namespace fs = std::filesystem;
	fs::path pathname(filename);

	if (!pathname.parent_path().empty() && !fs::is_directory(pathname.parent_path()))
	{
		fs::create_directories(pathname.parent_path());
	}
}

geotiff::geotiff()
{
	call_once(oflag,
	          [&]()
	          {
		          GDALRegister_GTiff();
		          GDALRegister_COG();

		          // Check environment for AWS variables
		          // GDAL requires           Himan uses
		          // * AWS_S3_ENDPOINT       S3_HOSTNAME
		          // * AWS_ACCESS_KEY_ID     S3_ACCESS_KEY_ID
		          // * AWS_SECRET_ACCESS_KEY S3_SECRET_ACCESS_KEY
		          // * AWS_SESSION_TOKEN     S3_SESSION_TOKEN
		          //
		          // if latter is found, copy it to former
		          //
		          // also remove any protocol (https:// or s3://) from S3_HOSTNAME

		          const std::vector<std::pair<std::string, std::string>> keys{
		              {"S3_HOSTNAME", "AWS_S3_ENDPOINT"},
		              {"S3_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"},
		              {"S3_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"},
		              {"S3_SESSION_TOKEN", "AWS_SESSION_TOKEN"}};

		          for (const auto& key : keys)
		          {
			          try
			          {
				          const std::string val = StripProtocol(util::GetEnv(key.first));
				          setenv(key.second.c_str(), val.c_str(), 0);
			          }
			          catch (...)
			          {
			          }
		          }
	          });

	itsLogger = logger("geotiff");
}

std::pair<HPWriteStatus, file_information> geotiff::ToFile(info<double>& anInfo)
{
	return ToFile<double>(anInfo);
}

// GDAL geotransform origin is the outer corner of the top left pixel. Himan has traditionally
// written (and read) the center of the pixel instead. Files written with the corner origin are
// marked with kOriginMarkerKey.
//
// Correct (corner) handling is enabled with env variable HIMAN_GEOTIFF_ORIGIN_IS_CORNER=1: it
// changes the first point of grids read from external geotiff files, so radon geometries
// of such data need to be updated at the same time.
const char* kOriginMarkerKey = "himan_geotransform_origin";
const char* kOriginMarkerValue = "pixel_corner";

bool OriginIsCorner()
{
	static const bool corner = []()
	{
		const char* env = getenv("HIMAN_GEOTIFF_ORIGIN_IS_CORNER");
		return env != nullptr && std::string(env) == "1";
	}();

	return corner;
}

void WriteAreaAndGrid(GDALDataset& ds, const himan::regular_grid& g, const producer& prod, const configuration& conf)
{
	OGRSpatialReference sp;

	GDAL_CHECK(sp.importFromProj4(g.Proj4String().c_str()));

	// Center of the top left pixel; data is always written top to bottom
	point fp;
	bool corner = OriginIsCorner();

	if (g.Type() == kGeostationary)
	{
		// The top left corner of a full disk is not on earth, so it has no latlon.
		// Write the grid in "true" geos coordinates (origin at sub-satellite point,
		// no false easting/northing), as other software does. There are no old Himan
		// geostationary geotiff files, so always use the correct (corner) origin.

		fp = dynamic_cast<const geostationary_grid&>(g).ProjectedFirstPoint();
		GDAL_CHECK(sp.SetProjParm(SRS_PP_FALSE_EASTING, 0.));
		GDAL_CHECK(sp.SetProjParm(SRS_PP_FALSE_NORTHING, 0.));
		corner = true;
	}
	else
	{
		fp = g.Projected(g.TopLeft());
	}

	const double shift = corner ? 0.5 : 0.;

	double adfGeoTransform[6] = {fp.X() - shift * g.Di(), g.Di(), 0, fp.Y() + shift * g.Dj(), 0, -1 * g.Dj()};

	GDAL_CHECK(ds.SetGeoTransform(adfGeoTransform));

	if (corner)
	{
		GDAL_CHECK(ds.SetMetadataItem(kOriginMarkerKey, kOriginMarkerValue, nullptr));
	}

	// If earth shape is WGS84, set datum also to WGS84, since AFAIK
	// no other datum uses it as ellipsoid.

	if (g.EarthShape().Name() == "WGS84")
	{
		sp.SetWellKnownGeogCS("WGS84");
	}

	// Name the projected coordinate system after the geometry. Not done for latlon:
	// SetProjCS would turn a geographic coordinate system into a projected one
	// without a projection, which cannot be read back.
	if (sp.IsProjected())
	{
		const std::string geom = conf.TargetGeomName().empty() ? prod.Name() : conf.TargetGeomName();
		GDAL_CHECK(sp.SetProjCS(geom.c_str()));
	}
	GDAL_CHECK(ds.SetSpatialRef(&sp));
}

template <typename T>
void WriteData(GDALDataset& ds, const info<T>& anInfo, int bandNo)
{
	const int ni = static_cast<int>(anInfo.Data().SizeX());
	const int nj = static_cast<int>(anInfo.Data().SizeY());
	const GDALDataType dtype = TypeToGDALType<T>();

	GDALRasterBand* poBand = ds.GetRasterBand(bandNo);

	if (bandNo == 1)
	{
		// Only for first band, because otherwise:
		// band 2: Setting nodata to nan on band 2, but band 1 has nodata at nan. The TIFFTAG_GDAL_NODATA only support
		// one value per dataset. This value of nan will be used for all bands on re-opening
		GDAL_CHECK(poBand->SetNoDataValue(anInfo.Data().MissingValue()));
	}

	matrix<T> values = anInfo.Data();

	const auto* rg = dynamic_cast<regular_grid*>(anInfo.Grid().get());
	if (rg && rg->ScanningMode() != kTopLeft)
	{
		util::Flip<T>(values);
	}

	if (poBand->RasterIO(GF_Write, 0, 0, ni, nj, values.ValuesAsPOD(), ni, nj, dtype, 0, 0) != OGRERR_NONE)
	{
		logger logr("geotiff");
		logr.Error("File write failed");
		himan::Abort();
	}
}

void WriteBandMetadata(GDALRasterBand* b, const forecast_type& ftype, const forecast_time& ftime, const level& lvl,
                       const param& par)
{
	GDAL_CHECK(b->SetMetadataItem("forecast_type", static_cast<std::string>(ftype).c_str(), nullptr));
	GDAL_CHECK(
	    b->SetMetadataItem("origin_time", ftime.OriginDateTime().String("%Y-%m-%dT%H:%M:%S+00:00").c_str(), nullptr));
	GDAL_CHECK(
	    b->SetMetadataItem("valid_time", ftime.ValidDateTime().String("%Y-%m-%dT%H:%M:%S+00:00").c_str(), nullptr));
	GDAL_CHECK(b->SetMetadataItem("step", ftime.Step().String("%02h:%02M:%02S").c_str(), nullptr));
	GDAL_CHECK(b->SetMetadataItem("level", static_cast<std::string>(lvl).c_str(), nullptr));
	GDAL_CHECK(b->SetMetadataItem("param_name", par.Name().c_str(), nullptr));
	if (par.Aggregation().Type() != kUnknownAggregationType)
	{
		GDAL_CHECK(b->SetMetadataItem("aggregation", static_cast<std::string>(par.Aggregation()).c_str(), nullptr));
	}
	if (par.ProcessingType().Type() != kUnknownProcessingType)
	{
		GDAL_CHECK(
		    b->SetMetadataItem("processing_type", static_cast<std::string>(par.ProcessingType()).c_str(), nullptr));
	}
}

template <typename T>
std::pair<HPWriteStatus, file_information> geotiff::ToFile(info<T>& anInfo)
{
	if (anInfo.Grid()->Class() == kIrregularGrid && anInfo.Grid()->Type() != kReducedGaussian)
	{
		itsLogger.Error(fmt::format("Unable to write irregular grid of type {} to geotiff",
		                            HPGridTypeToString.at(anInfo.Grid()->Type())));
		throw kInvalidWriteOptions;
	}

	if (itsWriteOptions.configuration->WriteStorageType() == kS3ObjectStorageSystem ||
	    itsWriteOptions.configuration->WriteMode() != kSingleGridToAFile)
	{
		return std::make_pair(HPWriteStatus::kPending, file_information());
	}

	GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");

	file_information finfo;
	finfo.file_location = util::filename::MakeFileName(anInfo, *itsWriteOptions.configuration);
	finfo.file_type = kGeoTIFF;
	finfo.storage_type = itsWriteOptions.configuration->WriteStorageType();

	// We use Create() method as there is nothing to copy from
	// (CreateCopy() being the alternative)

	const regular_grid* g = dynamic_cast<regular_grid*>(anInfo.Grid().get());

	if (!g)
	{
		itsLogger.Error(fmt::format("Grid type {} cannot be written to GeoTIFF as a single file",
		                            HPGridTypeToString.at(anInfo.Grid()->Type())));
		throw kInvalidWriteOptions;
	}

	// Enable compression
	char** opts = NULL;
	opts = CSLSetNameValue(opts, "COMPRESS", "DEFLATE");
	const GDALDataType dtype = TypeToGDALType<T>();

	CreateDirectory(finfo.file_location);
	auto ds = GDALDatasetPtr(driver->Create(finfo.file_location.c_str(), static_cast<int>(anInfo.Data().SizeX()),
	                                        static_cast<int>(anInfo.Data().SizeY()), 1, dtype, opts));

	WriteAreaAndGrid(*ds, *g, anInfo.Producer(), *itsWriteOptions.configuration);
	GDAL_CHECK(ds->SetMetadataItem("producer_id", fmt::format("{}", anInfo.Producer().Id()).c_str(), nullptr));
	WriteBandMetadata(ds->GetRasterBand(1), anInfo.ForecastType(), anInfo.Time(), anInfo.Level(), anInfo.Param());
	WriteData(*ds, anInfo, 1);

	itsLogger.Info(fmt::format("Wrote file '{}'", finfo.file_location));

	return std::make_pair(HPWriteStatus::kFinished, finfo);
}

template std::pair<HPWriteStatus, file_information> geotiff::ToFile<double>(info<double>&);
template std::pair<HPWriteStatus, file_information> geotiff::ToFile<float>(info<float>&);
template std::pair<HPWriteStatus, file_information> geotiff::ToFile<short>(info<short>&);
template std::pair<HPWriteStatus, file_information> geotiff::ToFile<unsigned char>(info<unsigned char>&);

template <typename T>
std::vector<std::pair<HPWriteStatus, file_information>> geotiff::ToFile(const std::vector<info<T>>& infos)
{
	// No "pending" checking here

	GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");

	std::map<std::string, std::vector<size_t>> list;

	for (size_t i = 0; i < infos.size(); i++)
	{
		const auto& info = infos[i];
		const std::string fname = util::filename::MakeFileName<T>(info, *itsWriteOptions.configuration);
		auto& elem = list[fname];
		elem.push_back(i);
	}

	std::vector<std::pair<HPWriteStatus, file_information>> ret(infos.size());

	// If writing to s3, first write all data to a memory location
	// where it can be picked up. Use gdal's /vsimem feature for this.

	const std::string vrt =
	    (itsWriteOptions.configuration->WriteStorageType() == kS3ObjectStorageSystem) ? "/vsimem/" : "";

	for (const auto& m : list)
	{
		const auto& first = infos[m.second[0]];

		file_information finfo;
		finfo.file_location = m.first;
		finfo.file_type = kGeoTIFF;
		finfo.storage_type = itsWriteOptions.configuration->WriteStorageType();

		const regular_grid* g = dynamic_cast<regular_grid*>(first.Grid().get());

		if (!g)
		{
			itsLogger.Error(
			    fmt::format("Grid type {} cannot be written to GeoTIFF", HPGridTypeToString.at(first.Grid()->Type())));
			throw kInvalidWriteOptions;
		}

		// Enable compression
		char** opts = NULL;
		opts = CSLSetNameValue(opts, "COMPRESS", "DEFLATE");
		const GDALDataType dtype = TypeToGDALType<T>();

		if (itsWriteOptions.configuration->WriteStorageType() != kS3ObjectStorageSystem)
		{
			CreateDirectory(finfo.file_location);
		}

		auto ds = GDALDatasetPtr(driver->Create(
		    fmt::format("{}{}", vrt, finfo.file_location).c_str(), static_cast<int>(first.Data().SizeX()),
		    static_cast<int>(first.Data().SizeY()), static_cast<int>(m.second.size()), dtype, opts));
		if (!ds)
		{
			himan::Abort();
		}

		GDAL_CHECK(ds->SetMetadataItem("producer_id", fmt::format("{}", first.Producer().Id()).c_str(), nullptr));
		WriteAreaAndGrid(*ds, *g, first.Producer(), *itsWriteOptions.configuration);

		int j = 1;
		for (const size_t i : m.second)
		{
			WriteBandMetadata(ds->GetRasterBand(j), infos[i].ForecastType(), infos[i].Time(), infos[i].Level(),
			                  infos[i].Param());
			WriteData(*ds, infos[i], j);
			finfo.message_no = j++;
			ret[i] = std::make_pair(HPWriteStatus::kFinished, finfo);
		}

		if (itsWriteOptions.configuration->WriteStorageType() == kS3ObjectStorageSystem)
		{
			ds->FlushCache();

			// Earlier data was written to memory, now get a pointer to that memory block
			// and pass it to himan::s3

			VSILFILE* inmem = VSIFOpenL(fmt::format("{}/{}", vrt, finfo.file_location).c_str(), "rb");

			himan::buffer buff;

			// Get file size
			VSIFSeekL(inmem, 0, SEEK_END);
			buff.length = VSIFTellL(inmem);
			VSIFSeekL(inmem, 0, SEEK_SET);

			itsLogger.Trace(fmt::format("In-mem file size is {} bytes", buff.length));

			buff.data = static_cast<unsigned char*>(malloc(buff.length));

			if (!buff.data)
			{
				VSIFCloseL(inmem);
				throw std::runtime_error("Memory allocation failed reading in-memory GeoTIFF");
			}

			// Read contents
			VSIFReadL(buff.data, buff.length, 1, inmem);

			s3::WriteObject(finfo.file_location, buff);
			itsLogger.Info(fmt::format("Wrote file 's3://{}'", finfo.file_location));
		}
		else
		{
			itsLogger.Info(fmt::format("Wrote file '{}'", finfo.file_location));
		}
	}

	return ret;
}

template std::vector<std::pair<HPWriteStatus, file_information>> geotiff::ToFile<double>(
    const std::vector<info<double>>&);
template std::vector<std::pair<HPWriteStatus, file_information>> geotiff::ToFile<float>(
    const std::vector<info<float>>&);
template std::vector<std::pair<HPWriteStatus, file_information>> geotiff::ToFile<short>(
    const std::vector<info<short>>&);
template std::vector<std::pair<HPWriteStatus, file_information>> geotiff::ToFile<unsigned char>(
    const std::vector<info<unsigned char>>&);

std::unique_ptr<grid> ReadGeostationaryGrid(const OGRSpatialReference& spRef, HPScanningMode sm, const point& fp,
                                            int ni, int nj, double di, double dj)
{
	// geostationary_grid is defined with GRIB2 template 3.90 integer values;
	// derive them from the geotransform and projection parameters. This is
	// exact for files written by Himan, for other files the grid may move
	// slightly due to rounding to integers.

	logger log("geotiff");

	if (sm != kTopLeft)
	{
		log.Error("Geostationary grid is supported only with scanning mode +x-y");
		throw kFileMetaDataNotFound;
	}

	OGRErr erra = OGRERR_NONE, errb = OGRERR_NONE;
	const double a = spRef.GetSemiMajor(&erra);
	const double b = spRef.GetSemiMinor(&errb);

	if (erra != OGRERR_NONE || errb != OGRERR_NONE)
	{
		log.Error("Unable to extract earth shape from file");
		throw kFileMetaDataNotFound;
	}

	const double h = spRef.GetProjParm(SRS_PP_SATELLITE_HEIGHT, 0.);
	const double lon0 = spRef.GetProjParm(SRS_PP_CENTRAL_MERIDIAN, 0.);

	// First point in geos coordinates (origin at sub-satellite point)
	const double x0 = fp.X() - spRef.GetProjParm(SRS_PP_FALSE_EASTING, 0.);
	const double y0 = fp.Y() - spRef.GetProjParm(SRS_PP_FALSE_NORTHING, 0.);

	// Sweep axis is not a WKT1 parameter, but it is preserved in the proj string
	char sweep = 'y';
	char* proj4 = nullptr;

	if (spRef.exportToProj4(&proj4) == OGRERR_NONE && std::string(proj4).find("+sweep=x") != std::string::npos)
	{
		sweep = 'x';
	}

	CPLFree(proj4);

	// Same formulas as in geostationary_grid, inverted

	const long nr = std::lround((h + a) / a * 1e6);
	const double hr = (static_cast<double>(nr) * 1e-6 - 1.) * a;
	const double angularSize = 2. * asin(1. / (static_cast<double>(nr) * 1e-6));

	const long dx = std::lround(angularSize * hr / di);
	const long dy = std::lround((b / a) * angularSize * hr / dj);
	const double rdi = angularSize / static_cast<double>(dx) * hr;
	const double rdj = (b / a) * angularSize / static_cast<double>(dy) * hr;

	const long xp = std::lround(-x0 / rdi * 1e3);
	const long yp = std::lround(y0 / rdj * 1e3);

	// Largest difference of a grid point location due to rounding, in grid lengths
	const double err = std::max(fabs(rdi - di) / di * ni + fabs(static_cast<double>(xp) * 1e-3 * rdi + x0) / di,
	                            fabs(rdj - dj) / dj * nj + fabs(static_cast<double>(yp) * 1e-3 * rdj - y0) / dj);

	const std::string msg = fmt::format(
	    "Geostationary grid from geotiff: nr={} dx={} dy={} xp={} yp={} sweep={}, max location difference {:.4f} grid "
	    "lengths",
	    nr, dx, dy, xp, yp, sweep, err);

	if (err > 0.01)
	{
		log.Warning(msg);
	}
	else
	{
		log.Debug(msg);
	}

	return std::make_unique<geostationary_grid>(sm, static_cast<size_t>(ni), static_cast<size_t>(nj), nr, dx, dy, xp,
	                                            yp, std::lround(lon0 * 1e6), 0, earth_shape<double>(a, b), sweep);
}

std::unique_ptr<grid> ReadAreaAndGrid(GDALDataset* ds)
{
	logger log("geotiff");
	const int ni = ds->GetRasterXSize(), nj = ds->GetRasterYSize();
	double adfGeoTransform[6];
	if (ds->GetGeoTransform(adfGeoTransform) != CE_None)
	{
		log.Error("File does not contain geo transformation coefficients");
		throw kFileMetaDataNotFound;
	}

	const double di = adfGeoTransform[1];
	const double dj = fabs(adfGeoTransform[5]);

	// Geotransform origin is the outer corner of the first pixel; Himan grids are defined
	// by the center of the first pixel. Files with the origin marker are always read as such.
	// Himan files without the marker have the pixel center as origin. External files are
	// read correctly only if corner handling is enabled (see OriginIsCorner()).

	const bool hasMarker = ds->GetMetadataItem(kOriginMarkerKey) != nullptr;
	const bool writtenByHiman =
	    ds->GetMetadataItem("producer_id") != nullptr ||
	    (ds->GetRasterCount() > 0 && ds->GetRasterBand(1)->GetMetadataItem("param_name") != nullptr);
	const bool originIsCorner = hasMarker || (!writtenByHiman && OriginIsCorner());

	log.Trace(fmt::format("Geotransform origin is pixel {}", originIsCorner ? "corner" : "center"));

	const point fp = originIsCorner ? point(adfGeoTransform[0] + 0.5 * adfGeoTransform[1],
	                                        adfGeoTransform[3] + 0.5 * adfGeoTransform[5])
	                                : point(adfGeoTransform[0], adfGeoTransform[3]);
	const HPScanningMode sm = (adfGeoTransform[5] < 0) ? kTopLeft : kBottomLeft;
	ASSERT(di > 0);

	std::string proj = ds->GetProjectionRef();

	if (proj.empty())
	{
		log.Fatal("File does not contain spatial metadata");
		throw kFileMetaDataNotFound;
	}

	OGRSpatialReference spRef(proj.c_str());
	const char* projptr = spRef.GetAttrValue("PROJECTION");

	if (projptr != nullptr)
	{
		const std::string projection = spRef.GetAttrValue("PROJECTION");

		if (projection == SRS_PT_LAMBERT_AZIMUTHAL_EQUAL_AREA)
		{
			return std::unique_ptr<lambert_equal_area_grid>(new lambert_equal_area_grid(
			    sm, fp, ni, nj, di, dj, std::unique_ptr<OGRSpatialReference>(spRef.Clone()), true));
		}
		else if (projection == SRS_PT_TRANSVERSE_MERCATOR)
		{
			return std::unique_ptr<transverse_mercator_grid>(new transverse_mercator_grid(
			    sm, fp, ni, nj, di, dj, std::unique_ptr<OGRSpatialReference>(spRef.Clone()), true));
		}
		else if (projection == SRS_PT_LAMBERT_CONFORMAL_CONIC_1SP || projection == SRS_PT_LAMBERT_CONFORMAL_CONIC_2SP)
		{
			return std::unique_ptr<lambert_conformal_grid>(new lambert_conformal_grid(
			    sm, fp, ni, nj, di, dj, std::unique_ptr<OGRSpatialReference>(spRef.Clone()), true));
		}
		else if (projection == SRS_PT_POLAR_STEREOGRAPHIC)
		{
			return std::make_unique<stereographic_grid>(sm, fp, ni, nj, di, dj,
			                                            std::unique_ptr<OGRSpatialReference>(spRef.Clone()), true);
		}
		else if (projection == SRS_PT_GEOSTATIONARY_SATELLITE)
		{
			// There are no old Himan geostationary geotiff files or radon geometries
			// based on them: always treat the origin as the pixel corner
			const point cfp(adfGeoTransform[0] + 0.5 * adfGeoTransform[1],
			                adfGeoTransform[3] + 0.5 * adfGeoTransform[5]);
			return ReadGeostationaryGrid(spRef, sm, cfp, ni, nj, di, dj);
		}

		log.Error(fmt::format("Unsupported projection: {}", projection));
	}
	else if (spRef.IsGeographic())
	{
		// No projection -- latlon with some datum
		// spRef.GetAttrValue("DATUM|SPHEROID|AUTHORITY")

		OGRErr erra = 0, errb = 0;
		const double A = spRef.GetSemiMajor(&erra);
		const double B = spRef.GetSemiMinor(&errb);

		earth_shape<double> es;

		if (erra != OGRERR_NONE || errb != OGRERR_NONE)
		{
			log.Error("Unable to extract datum information from file");
		}
		else
		{
			es = earth_shape<double>(A, B);
		}

		return std::unique_ptr<latitude_longitude_grid>(new latitude_longitude_grid(sm, fp, ni, nj, di, dj, es));
	}
	throw kFileMetaDataNotFound;
}

param ReadParam(const std::map<std::string, std::string>& meta, const producer& prod, const param& par,
                bool useDatabase)
{
	logger logr("geotiff");

	std::string param_value;

	for (const auto& m : meta)
	{
		if (m.first == "param_name")
		{
			param_value = m.second;
			break;
		}
	}

	if (param_value.empty())
	{
		return par;
	}

	param p;

	if (useDatabase)
	{
		auto r = GET_PLUGIN(radon);
		auto parameter = r->RadonDB().GetParameterFromGeoTIFF(prod.Id(), param_value);

		if (parameter.empty() || parameter["name"].empty())
		{
			logr.Warning(
			    fmt::format("Parameter information matching '{}' not found from table 'param_geotiff'", param_value));
			return par;
		}

		p = param(parameter["name"]);
		p.Id(std::stoi(parameter["id"]));
	}
	else
	{
		// Without database the name is used as-is: files written by Himan
		// have the Himan parameter name in metadata
		p = param(param_value);
	}

	p.InterpolationMethod(par.InterpolationMethod());

	// Aggregation
	if (meta.find("aggregation") != meta.end())
	{
		p.Aggregation(aggregation(meta.at("aggregation")));
	}
	else if (meta.find("aggregation_type") != meta.end())
	{
		const auto& type = meta.at("aggregation_type");
		const auto& period = meta.at("aggregation_period");
		p.Aggregation(aggregation(HPStringToAggregationType.at(type), time_duration(period)));
	}

	// Processing type
	if (meta.find("processing_type") != meta.end())
	{
		p.ProcessingType(processing_type(meta.at("processing_type")));
	}

	return p;
}

level ReadLevel(const std::map<std::string, std::string>& meta, const level& lvl)
{
	HPLevelType type = HPLevelType::kUnknownLevel;
	double value = kHPMissingValue, value2 = kHPMissingValue;
	for (const auto& m : meta)
	{
		if (m.first == "level")
		{
			const auto tokens = util::Split(m.second, "/");
			type = HPStringToLevelType.at(tokens[0]);
			value = stod(tokens[1]);
			if (tokens.size() == 3)
			{
				value2 = stod(tokens[2]);
			}
			break;
		}
	}

	if (type != kUnknownLevel)
	{
		return level(type, value, value2);
	}

	return lvl;
}

forecast_type ReadForecastType(const std::map<std::string, std::string>& meta, const forecast_type& ftype)
{
	HPForecastType type = HPForecastType::kUnknownType;
	double value = kHPMissingValue;
	for (const auto& m : meta)
	{
		if (m.first == "forecast_type")
		{
			const auto tokens = util::Split(m.second, "/");
			type = HPStringToForecastType.at(tokens[0]);

			if (tokens.size() == 2)
			{
				value = stod(tokens[1]);
			}
			break;
		}
	}

	if (type != kUnknownType)
	{
		return forecast_type(type, value);
	}

	return ftype;
}

void SQLTimeMaskToCTimeMask(std::string& sqlTimeMask)
{
	boost::replace_all(sqlTimeMask, "YYYY", "%Y");
	boost::replace_all(sqlTimeMask, "MM", "%m");
	boost::replace_all(sqlTimeMask, "DD", "%d");
	boost::replace_all(sqlTimeMask, "HH24", "%H");
	boost::replace_all(sqlTimeMask, "MI", "%M");
	boost::replace_all(sqlTimeMask, "SS", "%S");
}

forecast_time ReadTime(const std::map<std::string, std::string>& meta, const forecast_time& ftime)
{
	raw_time origintime = ftime.OriginDateTime();
	raw_time validtime = ftime.ValidDateTime();

	std::string origintimestr, validtimestr, mask = "%Y%m%d%H%M";

	for (const auto& m : meta)
	{
		if (m.first == "analysis_time")
		{
			origintimestr = m.second;
		}
		else if (m.first == "valid_time")
		{
			validtimestr = m.second;
		}
		else if (m.first == "time_mask")
		{
			mask = m.second;
		}
	}

	if (boost::to_lower_copy(mask) == "yyyymmddhhmm")
	{
		mask = "%Y%m%d%H%M";
	}
	else if (mask.find("YYYY") != std::string::npos)
	{
		SQLTimeMaskToCTimeMask(mask);
	}

	try
	{
		if (!origintimestr.empty() && !mask.empty())
		{
			origintime = raw_time(origintimestr, mask);
		}

		if (!validtimestr.empty() && !mask.empty())
		{
			validtime = raw_time(validtimestr, mask);
		}
	}
	catch (...)
	{
		// Just continue if default mask does not match
	}
	return forecast_time(origintime, validtime);
}

std::map<std::string, std::string> ParseMetadata(char** mdata, const producer& prod, bool useDatabase)
{
	std::map<std::string, std::string> ret;

	if (mdata == nullptr)
	{
		return ret;
	}

	// First check keys with Himan-known 'standard' names
	const std::vector<std::string> standardNames{"forecast_type", "level",       "param_name",   "origin_time",
	                                             "valid_time",    "aggregation", "forecast_type"};

	for (const auto& keyName : standardNames)
	{
		const char* m = CSLFetchNameValue(mdata, keyName.c_str());
		if (m != nullptr)
		{
			ret[keyName] = std::string(m);
		}
	}

	if (!useDatabase)
	{
		return ret;
	}

	// Producer specific metadata keys are defined in database

	std::string query =
	    fmt::format("SELECT attribute, key, mask FROM geotiff_metadata WHERE producer_id = {}", prod.Id());

	auto r = GET_PLUGIN(radon);

	r->RadonDB().Query(query);

	logger log("geotiff");

	while (true)
	{
		const auto row = r->RadonDB().FetchRow();
		if (row.empty())
		{
			break;
		}

		const auto attribute = row[0];
		const auto keyName = row[1];
		const auto keyMask = row[2];

		std::string metadata;
		if (keyName.empty() == false)
		{
			// metadata consists of key=value pairs
			const char* m = CSLFetchNameValue(mdata, keyName.c_str());

			if (m == nullptr)
			{
				log.Trace("Did not find expected key '" + keyName + "' from metadata");
				continue;
			}

			metadata = std::string(m);
		}
		else if (mdata != nullptr)
		{
			// no defined keys for metadata elements
			// in database this means that 'key' column is empty string
			metadata = std::string(*mdata);
		}
		else
		{
			continue;
		}

		// Try to extract information from free-form text fields
		// attribute: a metadata attribute name that Himan understands, like 'analysis_time'
		// keyName: name of the metadata element in geotiff file
		// keyMask: optional mask for the value of the key, if only specific value needs
		//          to be extraced, regular expressions are used

		if (keyMask.empty())
		{
			ret[attribute] = metadata;
		}
		else
		{
			const std::regex re(keyMask);
			std::smatch what;
			if (std::regex_search(metadata, what, re) == false || what.size() == 0)
			{
				log.Warning(fmt::format("Regex did not match for attribute {}", attribute));
				log.Warning(fmt::format("Regex: '{}' Metadata: '{}'", keyMask, metadata));
				continue;
			}

			std::string value;
			if (what.size() == 1)
			{
				value = what[0];
			}
			else if (what.size() == 2)
			{
				value = what[1];
			}
			else
			{
				log.Fatal(fmt::format("Regex matched too many times: {}", what.size()));
				himan::Abort();
			}

			log.Debug(fmt::format("Regex match for {}: {}", attribute, value));
			ret[attribute] = value;
		}
	}

	return ret;
}

template <typename T>
void ReadData(GDALRasterBand* poBand, matrix<T>& mat, const std::map<std::string, std::string>& meta)
{
	if (meta.find("missing_value") != meta.end())
	{
		mat.MissingValue(ConvertTo<T>(meta.at("missing_value")));
	}
	else
	{
		int ret = 0;
		const T miss = static_cast<T>(poBand->GetNoDataValue(&ret));

		if (ret == 1)
		{
			mat.MissingValue(miss);
		}
	}

	ASSERT(poBand->GetXSize() == static_cast<int>(mat.SizeX()));
	ASSERT(poBand->GetYSize() == static_cast<int>(mat.SizeY()));

	int nXSize = poBand->GetXSize();
	int nYSize = poBand->GetYSize();

	if (poBand->RasterIO(GF_Read, 0, 0, nXSize, nYSize, mat.ValuesAsPOD(), nXSize, nYSize, TypeToGDALType<T>(), 0, 0) !=
	    CE_None)
	{
		throw std::runtime_error("Read failed");
	}

	const T offset = static_cast<T>(poBand->GetOffset(nullptr));
	const T scale = static_cast<T>(poBand->GetScale(nullptr));

	// Change missingvalue to our own
	mat.MissingValue(MissingValue<T>());

	// Apply scale and base
	if (offset != 0 || scale != 1)
	{
		auto& data = mat.Values();
		for_each(data.begin(), data.end(), [=](T& val) { val = static_cast<T>(val * scale + offset); });
	}
}

std::vector<std::shared_ptr<info<double>>> geotiff::FromFile(const file_information& theInputFile,
                                                             const search_options& options, bool readData) const
{
	return FromFile<double>(theInputFile, options, readData);
}

template <typename T>
std::vector<std::shared_ptr<info<T>>> geotiff::FromFile(const file_information& theInputFile,
                                                        const search_options& options, bool readData) const
{
	const bool validate = options.configuration->ValidateMetadata();
	const bool useDatabase = options.configuration->DatabaseType() != kNoDatabase;

	std::vector<std::shared_ptr<himan::info<T>>> infos;

	auto ParseFileName = [](const file_information& finfo)
	{
		std::string ret = finfo.file_location;

		if (finfo.storage_type == kS3ObjectStorageSystem)
		{
			ret = fmt::format("/vsis3_streaming/{}", StripProtocol(ret));
			SetS3ReadOptions(finfo);
		}
		return ret;
	};

	auto ds =
	    GDALDatasetPtr(reinterpret_cast<GDALDataset*>(GDALOpen(ParseFileName(theInputFile).c_str(), GA_ReadOnly)));

	if (ds == nullptr)
	{
		itsLogger.Error("Failed to open dataset from " + theInputFile.file_location);
		return infos;
	}

	auto meta = ParseMetadata(ds->GetMetadata(), options.prod, useDatabase);  // Get full dataset metadata

	if (meta.size() == 0)
	{
		itsLogger.Trace(
		    fmt::format("No elements recognized from global metadata from '{}'", theInputFile.file_location));
	}

	auto area = ReadAreaAndGrid(ds.get());

	if (area == nullptr)
	{
		return infos;
	}

	// "first guess" metadata from file metadata

	auto par = ReadParam(meta, options.prod, options.param, useDatabase);
	auto lvl = ReadLevel(meta, options.level);
	auto ftype = ReadForecastType(meta, options.ftype);
	auto ftime = ReadTime(meta, options.time);

	auto MakeInfoFromGeoTIFFBand = [&](GDALRasterBand* poBand) -> std::shared_ptr<info<T>>
	{
		// Read possible metadata from band
		auto bmeta = ParseMetadata(poBand->GetMetadata(), options.prod, useDatabase);

		auto bpar = ReadParam(bmeta, options.prod, par, useDatabase);
		auto blvl = ReadLevel(bmeta, lvl);
		auto bftype = ReadForecastType(bmeta, ftype);
		auto bftime = ReadTime(bmeta, ftime);

		if (bpar == param() || blvl == level() || bftype == forecast_type() || bftime == forecast_time() ||
		    bftime.Step().Empty())
		{
			itsLogger.Warning("Failed to gather all required metadata");
			itsLogger.Warning("Param: " + bpar.Name());
			itsLogger.Warning("Level: " + static_cast<std::string>(blvl));
			itsLogger.Warning("Time: " + bftime.OriginDateTime().String() + " step: " + bftime.Step().String("%H:%M"));
			itsLogger.Warning("Forecast type: " + static_cast<std::string>(bftype));
			throw kFileDataNotFound;
		}

		if (validate && options.time != bftime)
		{
			itsLogger.Warning("Time does not match: " + options.time.OriginDateTime().String() + " step " +
			                  options.time.Step().String("%02H:%02M:%02S") + " vs " + bftime.OriginDateTime().String() +
			                  " step " + bftime.Step().String("%02H:%02M:%02S"));
		}
		if (validate && options.level != blvl)
		{
			itsLogger.Warning("Level does not match");
		}
		if (validate && options.ftype != bftype)
		{
			itsLogger.Warning("Forecast type does not match");
		}
		if (validate && options.param != bpar)
		{
			itsLogger.Warning("param does not match: " + options.param.Name() + " vs " + bpar.Name());
		}

		auto anInfo = std::make_shared<info<T>>(bftype, bftime, blvl, bpar);
		auto b = std::make_shared<base<T>>();
		b->grid = std::shared_ptr<grid>(area->Clone());

		anInfo->Create(b, true);
		anInfo->Producer(options.prod);

		if (readData)
		{
			ReadData<T>(poBand, anInfo->Data(), meta);
		}
		return anInfo;
	};

	if (theInputFile.message_no == std::nullopt)
	{
		for (int bandNo = 1; bandNo <= ds->GetRasterCount(); bandNo++)
		{
			itsLogger.Info("Read from file '" + theInputFile.file_location + "' band# " + std::to_string(bandNo));
			GDALRasterBand* poBand = ds->GetRasterBand(bandNo);
			try
			{
				infos.push_back(MakeInfoFromGeoTIFFBand(poBand));
			}
			catch (const HPExceptionType& e)
			{
			}
		}
	}
	else
	{
		itsLogger.Info("Read from file '" + theInputFile.file_location + "' band# " +
		               std::to_string(theInputFile.message_no.value()));
		GDALRasterBand* poBand = ds->GetRasterBand(static_cast<int>(theInputFile.message_no.value()));
		try
		{
			infos.push_back(MakeInfoFromGeoTIFFBand(poBand));
		}
		catch (...)
		{
		}
	}

	return infos;
}

template std::vector<std::shared_ptr<info<double>>> geotiff::FromFile<double>(const file_information&,
                                                                              const search_options&, bool) const;
template std::vector<std::shared_ptr<info<float>>> geotiff::FromFile<float>(const file_information&,
                                                                            const search_options&, bool) const;
template std::vector<std::shared_ptr<info<short>>> geotiff::FromFile<short>(const file_information&,
                                                                            const search_options&, bool) const;
template std::vector<std::shared_ptr<info<unsigned char>>> geotiff::FromFile<unsigned char>(const file_information&,
                                                                                            const search_options&,
                                                                                            bool) const;
