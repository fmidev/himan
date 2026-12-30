# Summary

luatool-plugin enables himan core functionality to be used through lua scripts. Lua is a dynamically typed scripting language, and is very useful when only very simple and computationally modest processing is needed. Luatool internally uses luabind-library to expose certain parts of the core functionality.

Basic functionality:

* luatool-plugin works like any other post processing plugin, although it's classified as an infrastructure plugin
* himan will launch as many threads as are needed and each of the threads will execute the script(s) simultaneously
* lua scripts control the writing of output files
* lua scripts can access hitool-plugin functionality
* interpolation, cache, database access etc. are all done automatically like with any other plugin
* luatool plugin does not support cuda calculation, but it can use cuda to unpack grib data (through the regular himan functionlity)
* luatool-plugin can execute one or more scripts
* in lua language, array indexing starts with one. luatool-plugin automatically converts indexes between lua and C++ when converting data from std::vector<double> to lua native table and vice versa

# Enumerators

In lua enumerators are accessed using a class prefix, like 

    local x = HPLevelType.kGround

```
HPLevelType
    kUnknownLevel = 0
    kGround = 1
    kMaximumWind = 6
    kTropopause = 7
    kTopOfAtmosphere = 8
    kIsoThermal = 20
    kLake = 21
    kPressure = 100
    kPressureDelta = 101
    kMeanSea = 102
    kAltitude = 103
    kHeight = 105
    kHeightLayer = 106
    kHybrid = 109
    kGroundDepth = 112
    kGeneralizedVerticalLayer = 150
    kDepth = 160
    kMixingLayer = 166
    kEntireAtmosphere = 200
    kEntireOcean = 201
    kMUDL = 211
    kMaximumThetaE = 246

HPParameterUnit
    kHPa = 5 // hectopascal
    kM = 8 // meters

HPTimeResolution
    kUnknownTimeResolution = 0
    kHourResolution = 1
    kMinuteResolution = 2
    kYearResolution = 3
    kMonthResulution = 4
    kDayResolution = 5
    kSecondResolution = 6

HPFileType
    kUnknownFile = 0
    kGRIB1 = 1
    kGRIB2 = 2
    kGRIB = 3
    kGribIndex = 4
    kQueryData = 5
    kNetCDF = 6
    kCSV = 7
    kGeoTIFF = 8
    kNetCDFv4 = 9

HPGridType
    kUnknownGridType = 0
    kLatitudeLongitude
    kStereographic
    kAzimuthalEquidistant 
    kRotatedLatitudeLongitude
    kLambertConformalConic
    kReducedGaussian
    kLambertEqualArea
    kTransverseMercator
    kPointList = 100

HPScanningMode
    kUnknownScanningMode = 0
    kTopLeft
    kTopRight
    kBottomLeft
    kBottomRight

HPAggregationType
    kUnknownAggregationType = 0
    kAverage
    kAccumulation
    kMaximum
    kMinimum
    kDifference

enum HPProcessingType
    kUnknownProcessingType = 0
    kProbabilityGreaterThan
    kProbabilityLessThan
    kProbabilityBetween
    kProbabilityEquals
    kProbabilityNotEquals
    kProbabilityEqualsIn
    kFractile
    kEnsembleMean
    kSpread
    kStandardDeviation
    kEFI
    kProbability

HPForecastType
    kUnknownType = 0
    kDeterministic
    kAnalysis
    kEpsControl
    kEpsPerturbation
    kStatisticalProcessing

HPGridClass
    kUnknownGridClass = 0
    kRegularGrid
    kIrregularGrid

HPDatabaseType
    kUnknownDatabaseType = 0
    kRadon
    kNoDatabase
```

# Classes

## aggregation

aggregation is a parameter component, defining for example that it is an accumulation.

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor |   |   |
|   | constructor | string |   |
|   | constructor | HPAggregationType, time_duration |   |
|   | constructor | HPAggregationType, time_duration, time_duration |   |
| string | ClassName | | Returns class name |
| HPAggregationType | GetType | | Returns aggregation type (for example: cumulative) |
|   | SetType | HPAggregationType  | Set aggregation type |
| time_duration | GetTimeDuration | | Returns the time duration of the aggregation (for example: one hour) |
|   | SetTimeDuration | time_duration | Set time duration |
| time_duration | GetTimeOffset | | Returns the time offset (beginning of aggregation period), usally a negation of time duration |
|   | SetTimeOffset | time_duration | Set time offset |

## configuration

configuration class instance is automatically assigned to a lua script. It represents the configuration created from command line options
and without any plugin specific options. See also plugin_configuration.

| Return value  | Name | Arguments | Description |
|---|---|---|---|
| string | ClassName | | Returns class name |
| string | GetOutputFileType | | Returns the type of output file (grib, querydate, ...) |
| producer | GetSourceProducer | number | Returns the configured source producer, indexing starts from 0 |
| producer | GetTargetProducer | | Returns target producer |
| time_duration | GetForecastStep | | Returns the forecast step that's configured in the configuration file (if applicable) |
| bool | GetUseCuda | | Returns true if usage of gpu functions is not disabled |
| HPDatabaseType | GetDatabaseType | | Return database type |

## forecast_time

forecast_time contains both analysis time and valid time.

    local analysis = raw_time("2015-01-02 00:00:00")
    local forecast = raw_time("2015-01-02 03:00:00")
 
    local t = forecast_time(analysis, forecast)

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | raw_time, raw_time |   |
|   | constructor | raw_time, time_duration |   |
| string | ClassName | | Returns class name |
| raw_time | GetOriginDateTime | | Returns origin date time (forecast analysis time) as full timestamp |
|   | SetOriginDateTime | raw_time  | Set origin date time |
| raw_time | GetValidDateTime | | Returns valid date time (forecast "lead time") as full timestamp |
|   | SetValidDateTime | raw_time  | Set valid date time |
| number | GetStep | | Returns time step (valid time - origin time) as time_duration |


## forecast_type

forecast_type informs the type of forecast, typically "deterministic" or an ensemble member.

    local ft = forecast_type(HPForecastType.kDeterministic)


| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | HPForecastType |   |
|   | constructor | HPForecastType, number |   |
| string | ClassName | | Returns class name |
| HPForecastType | GetType | | Returns forecast type |
|   | SetForecastType | HPForecastType  | Set forecast type |
| number | GetValue | | Returns forecast type value |
|   | SetValue | number  | Set forecast type value |


## info

info-class combines all different pieces of metadata into one. This class instance is not usually created but it's returned for example when reading data. In luatool info class is not as important as in C++ himan, since in common cases only data is returned (ie. lua table), not the info itself.

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| string | ClassName | | Returns class name |
| | First | | Sets all iterators to initial value |
| | ResetParam | | Reset parameter iterator to point value before first value |
| bool | FirstParam | | Set parameter iterator to initial value |
| bool | NextParam | | Set parameter iterator to next value |
| | ResetLevel | | Reset level iterator to point value before first value |
| bool | FirstLevel | | Set level iterator to first value |
| bool | NextLevel | | Set level iterator to next value |
| | ResetTime | | Reset time iterator to point value before first value |
| bool | FirstTime | | Set time iterator to first value |
| bool | NextTime | | Set time iterator to next value |
| | ResetForecastType | | Reset forecast type iterator to point value before first value |
| bool | FirstForecastType | | Set forecast type iterator to first value |
| bool | NextForecastType | | Set forecast type iterator to next value |
| number | SizeParams | | Returns number of parameters |
| number | SizeLevels | | Returns number of level |
| number | SizeTimes | | Returns number of times |
| number | SizeForecastTypes | | Returns number of forecast types |
| number | SizeLocations | | Returns number of locations (points) in the current grid |
| param | GetParam | | Returns current parameter |
| level | GetLevel | | Returns current level |
| forecast_time | GetTime | | Returns current time |
| forecast_type | GetForecastType | | Returns current forecast type |
| | SetParam | param | Sets (replaces) current parameter |
| | SetParam | param, bool | Sets (replaces) current parameter. Second argument controls if parameter information is already imbedded in param object (true=yes, false=no) |
| | SetLevel | level | Sets (replaces) current level |
| | SetTime | forecast_time | Sets (replaces) current time |
| | SetForecastType | forecast_type | Sets (replaces) current forecast type |
| point | GetLatLon | number | Returns latlon coordinates of given grid point |
| table | GetValues | | Returns grid data contents |
| | SetValues | table | Sets grid data contents from a lua table |
| | SetValuesFromMatrix | matrix | Sets grid data contents from a Himan matrix |
| number | GetMissingValue | | Returns missing value |
| | SetMissingValue | number | Sets missing value |

## level

level class instance consists of level type (HPLevelType), and level value (one or two).

    local l = level(HPLevelType.kHeight, 2)

Typically most levels only have a single value.

| Return value  | Name | Arguments | Description | 
|---|---|---|---
|   | constructor | HPLevelType, number |   |
|   | constructor | HPLevelType, number, number |   |
| string | ClassName | | Returns class name |
| HPLevelType | GetType | | Return level type (enum HPLevelType) |
| | SetTYpe | HPLevelType | Set level type |
| number | GetValue | | Returns first level value |
| | SetValue | number | Set first level value |
| number | GetValue2 | | Returns second level value |
| | SetValue2 | number | Set second level value |

## logger

A logger instance is automatically assigned for a lua script as a global variable. 

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| | Trace | string | Log something in trace level |
| | Debug | string | Log something in debug level |
| | Info | string | Log something in info level |
| | Warning | string | Log something in warning level |
| | Error | string | Log something in error level |
| | Fatal | string | Log something in fatal level |

## matrix

Matrix is a wrapper class for the actual container holding the data (ie. std::vector).
It provides basic 2D accessing capabilities.

| Return value  | Name | Arguments | Description |
|---|---|---|---|
|   | constructor | number, number, number, number | nx, ny, nz, missing_value |
| | SetValues | table | Set matrix values |
| table | GetValues | | Return matrix values |
| | Fill | | Fill matrix with given value |
| number | GetMissingValuesCount | | Return number of missing values in data |

## modifier

modifier class is used to process data and height. Different modifiers exist for calculating min, max, mean etc for grids with given heights. modifier is usually used through
hitool-plugin, which will feed data to it.

Available modifiers are:

| Name | Description |
|---|---|
| max | Calculate maximum value for each gridpoint |
| min | Calculate minimum value |
| maxmin | Calculate maximum and minimum value |
| count | Calculate number of parameter value occurrences |
| mean | Calculate mean value |
| findvalue | Find value for a parameter from a given height
| findheight | Find the height of given parameter value |
| findheight_lt | Find the first height where parameter value is less than given value |
| findheight_gt | Find the first height where parameter value is more than given value |

Example:

```
mean = modifier_mean()

mean:SetLowerHeightGrid(lower)
mean:SetUpperHeightGrid(upper)

mean:Process(data, heights)
```

Note! In most cases hitool-plugin should be used to automate fetching of data!

## param

A basic identifer for a param is its name. The name is always in the form of NAME-UNIT, for example T-K (temperature in Kelvins). 

    local p = param("T-K")
    local p = param("T-K", aggregation("unknown"), processing_type("unknown"))


| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | string |   |
|   | constructor | string, aggregation, processing_type |   |
| string | ClassName | | Returns class name |
| string | GetName | | Return parameter name |
| | SetName | string | Set parameter name |
| number | GetGrib2Number | | Returns grib2 parameter number (if applicable) |
| | SetGrib2Category | number | Set grib2 parameter number |
| number | GetGrib2Category | | Returns grib2 parameter category (if applicable) |
| | SetGrib2Category | number | Set grib2 parameter category |
| number | GetGrib2Discipline | | Returns grib2 parameter discipline (if applicable) |
| | SetGrib2Discipline | number | Set grib2 parameter discipline |
| number | GetGrib1Parameter | | Returns grib1 parameter number (if applicable) |
| | SetGrib1Number | number | Set grib1 parameter |
| number | GetGrib1TableVersion | | Returns grib1 table version number (if applicable) |
| | SetGrib1TableVersion | number | Set grib1 table version number |
| number | GetUnivId | | Returns universal id number (fmi internal numbering, if applicable) |
| | SetUnivId | number | Set universal id number |
| aggregation | GetAggregation | | Return aggregation of parameter (if applicable) |
| | SetAggregation | aggregation | Set aggregation for a parameter


## params

params is a container-wrapper for param. In c++ code it's simply std::vector<param>.


    local ps = params.create({param("T-K"), param("T-C")})


| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | string |   |
| params | create | table of params | static function to create a params instance |
| number | size | | Container size | 
| | push_back | param | Append a param to container |
| | clear | | Empty container |
| param | get | number | Get param from given position (1-indexed) |
| | set | number, param | Set param to given positiob (1-indexed) |


## point

point represent an xy or latlon point.

    local p = point(25, 60) -- x=25, y=60

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | number, number |   |
| string | ClassName | | Returns class name |
| number | GetX | Returns x or longitude value |
| | SetX | number | Set x value |
| number | GetY | Returns y or latitude value |
| | SetY | number | Set y value |

## plugin_configuration

plugin_configuration class instance is automatically assigned to a lua script. It represents the configuration that launched the calculation.
This class is inheriting from configuration class.

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| string | ClassName | | Returns class name |
| string | GetValue | string | Return a per-plugin configuration value, if given in the plugin configuration file |
| bool | Exists | string | Checks if some per-plugin configuration value is set in the plugin configuration file |

## processing_type

processing_type is another parameter component, defining for example that it is a derived probability.

| Return value  | Name | Arguments | Description |
|---|---|---|---|
|   | constructor |   |   |
|   | constructor | string |   |
|   | constructor | HPProcessingType  |   |
|   | constructor | HPProcessingType, number  |   |
|   | constructor | HPProcessingType, number, number  |   |
| string | ClassName | | Returns class name |
| HPProcessingType | GetType | | Returns processing type type (for example: probability greater than) |
|   | SetType | HPProcessingType  | Set processing type type |
| number | GetValue | | Returns first value related to processing type |
|   | SetValue | number  | Set first value related to processing type |
| number | GetValue2 | | Returns second value related to processing type |
|   | SetValue2 | number  | Set second value related to processing type |

## producer

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor |   |   |
|   | constructor | number |   |
|   | constructor | number, string |   |
| string | ClassName | | Returns class name |
| string | GetName | | Return producer name |
| | SetName | string | Sets producer name |
| number | GetId | | Return producer database id |
| | SetId | number | Sets producer database id |
| number | GetProcess | | Returns producer grib id |
| | SetProcess | | Sets producer grib id |
| number | GetCentre | | Returns producer grib centre |
| | SetCentre | number | Sets producer grib centre |

## raw_time

raw_time represents a timestamp and is a thin wrapper over boost::posix_time::ptime.

    local r = raw_time("2015-01-02 12:00:00")

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | string |   |
| string | ClassName | | Returns class name |
| string | String | string | Returns the time in user-given format (for format details see boost documentation) |
| | Adjust | HPTimeResolution, number | Adjust time as needed |
| bool | Empty | | Checks if time is valid |

## stereographic_grid

stereographic_grid represents an area & grid in (polar) stereographic projection.

| Return value  | Name | Arguments | Description |
|---|---|---|---|
| string | ClassName | | Returns class name |
| point | GetBottomLeft | | Return latlon coordinates of bottom left corner |
| point | GetTopRight | | Return latlon coordinates of top right corner |
| point | GetFirstPoint | | Return latlon coordinates of first point |
| point | GetLastPoint | | Return latlon coordinates of last point |
| number | GetOrientation | | Return longitude of projection center |
| number | GetLatitudeOfCenter | | Return latitude of projection center |
| number | GetLatitudeOfOrigin | | Return latitude where scale is not distorted (only applicable for polar stereographic) |

## time_duration

time_duration represents a time interval or duration, and it's a thin wrapper over boost::posix_time::time_duration.

    local td = time_duration("01:00") -- one hour
    local td = time_duration(kHourResolution, 1)

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
|   | constructor | string |   |
|   | constructor | HPTimeResolution, number |   |
| string | ClassName | | Returns class name |
| number | Hours | | Return number of hours in time interval (not normalized) |
| number | Minutes | | Return number of minutes in time interval (not normalized) |
| bool | Empty | | Checks if time is valid |

## ensemble

ensemble is a representation of an ensemble forecast as a unit. This enables processing that is done on the whole
forecast.

	local e = ensemble(param("T-K"), ensemble_size)
	local e = ensemble(param("T-K"), ensemble_size, maximum_missing_forecasts)
	local e = ensemble(param("T-K"), "ECMWF50", maximum_missing_forecasts)


| Return value | Name | Arguments | Description |
|---|---|---|---|
|   | constructor | param, number |   |
|   | constructor | param, number, number |   | 
| string | ClassName | | Returns class name |
| table | Fetch | plugin_configuration, forecast_time, forecast_level | Returns a fetched array of infos |
| number | Value | integer | Returns the value of the ensemble member at the current location |
| table | Values | | Returns an array of all the ensemble member values at the current location |
| table | SortedValues | | Returns an array of all the ensemble member values at the current location, sorted in increasing order |
| bool | ResetLocation | | Reset the location iterator to undefined state |
| bool | FirstLocation | | Set the location iterator to the first position |
| bool | NextLocation | | Advance the location iterator |
| number | Mean | | Returns the mean of the ensemble member values at the current location |
| number | Variance | | Returns the variance of the ensemble member values at the current location |
| number | CentralMoment | integer | Returns the Nth central moment of the ensemble member values at the current location |
| number | Size | | Returns the size of the currently fetched ensemble |
| number | ExpectedSize | | Returns the expected size of the ensemble, which can be different from the current size of the ensemble |
| number | GetMaximumMissingForecasts | | Get the number of allowed missing forecasts in the ensemble |
| info | GetForecast | number | Get the data of an ensemble member with given order number |

## lagged_ensemble

lagged_ensemble is an ensemble that is composed of ensembles from different analysis times.

	local e = lagged_ensemble(param("T-K"), ensemble_size, HPTimeResolution.kHourResolution, lag, steps)
	local e = lagged_ensemble(param("T-K"), ensemble_size, HPTimeResolution.kHourResolution, lag, steps, maximum_missing_forecasts)
	local e = lagged_ensemble(param("T-K"), "named_ensemble_name")
	local e = lagged_ensemble(param("T-K"), "named_ensemble_name", maximum_missing_foracsts
        local e = lagged_ensemble(param("T-K"), "cf0,pf1-2", "00:00:00,-01:00:00,-02:00:00", 0)

named_ensemble_name can be either 'MEPS_SINGLE_ENSEMBLE' or 'MEPS_LAGGED_ENSEMBLE'.

lagged_ensemble is derived from ensemble.

| Return value | Name | Arguments | Description |
|---|---|---|---|
|   | constructor | param, number, time_duration, number |   |
|   | constructor | param, number, time_duration, number, number |   |
|   | constructor | param, string |   |
|   | constructor | param, string, number |   |
| string | ClassName | | Returns class name |
| table | Fetch | plugin_configuration, forecast_time, forecast_level | Returns a fetched array of infos |
| number | Value | integer | Returns the value of the ensemble member at the current location |
| table | Values | | Returns an array of all the ensemble member values at the current location |
| table | SortedValues | | Returns an array of all the ensemble member values at the current location, sorted in increasing order |
| bool | ResetLocation | | Reset the location iterator to undefined state |
| bool | FirstLocation | | Set the location iterator to the first position |
| bool | NextLocation | | Advance the location iterator |
| time_duration | Lag | | Returns the lag of the ensemble |
| number | Mean | | Returns the mean of the ensemble member values at the current location |
| number | Variance | | Returns the variance of the ensemble member values at the current location |
| number | CentralMoment | integer | Returns the Nth central moment of the ensemble member values at the current location |
| number | Size | | Returns the size of the currently fetched ensemble |
| number | ExpectedSize | | Returns the expected size of the ensemble, which can be different from the current size of the ensemble |
| number | NumberOfSteps | | Returns the number of lagged steps |
| | SetMaximumMissingForecasts | integer | Set the number of allowed missing forecasts in the ensemble |
| number | GetMaximumMissingForecasts | | Get the number of allowed missing forecasts in the ensemble |

# Variables

Several global variables have been introduced automatically to lua scripts.

## hitool

hitool instance can be used to examine the properties of the atmosphere. See hitool documentation for more details.

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| string | ClassName | | Returns class name |
| table | VerticalMaximum | param, number, number | Returns maximum value found within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points | 
| table | VerticalMaximumGrid | param, table, table | Returns maximum value found within the height limits given (minimum height in meters, maximum in meters), individual height values for all grid points |
| table | VerticalMinimum | param, number, number | Returns minimum value found within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points | 
| table | VerticalMinimumGrid | param, table, table | Returns minimum value found within the height limits given (minimum height in meters, maximum in meters), individual height values for all grid points |
| table | VerticalSum | param, number, number | Returns the sum of all values found within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points | 
| table | VerticalSumGrid | param, table, table | Returns the sum of all values found within the height limits given (minimum height in meters, maximum in meters), individual height values for all grid points |
| table | VerticalAverage | param, number, number | Returns the average value found within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points | 
| table | VerticalAverageGrid | param, table, table | Returns the average value found within the height limits given (minimum height in meters, maximum in meters), individual height values for all grid points |
| table | VerticalCount | param, number, number, number | Returns the number of values found within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points, single value to search for all grid points | 
| table | VerticalCountGrid | param, table, table, table | Returns the number of values found within the height limits given (minimum height in meters, maximum in meters), individual height values for all grid points, individual value to search for all grid points |
| table | VerticalHeight | param, number, number, number | Returns the height (in meters) of a given parameter value within the height limits given (minimum height in meters, maximum height in meters), single height values for all grid points | 
| table | VerticalHeightGrid | param, table, table, table, number | Returns the height (in meters) value found within the height limits given (minimum height in meters, maximum in meters), individual value to search for all grid points, last parameter defines which height to return if multiple are encountered |
| table | VerticalHeightGreaterThan | param, number, number, number | Same as VerticalHeight, but also considers the case when the value is encountered when entering wanted level zone | 
| table | VerticalHeightGreaterThanGrid | param, table, table, table, number | Same as VerticalHeightGrid, but also considers the case when the value is encountered when entering wanted level zone |
| table | VerticalHeightLessThan | param, number, number, number | Same as VerticalHeight, but also considers the case when the value is encountered when entering wanted level zone | 
| table | VerticalHeightLessThanGrid | param, table, table, table, number | Same as VerticalHeightGrid, but also considers the case when the value is encountered when entering wanted level zone |
| table | VerticalValue | param, number | Returns the value of a parameter from a given height, single value for all grid points | 
| table | VerticalValueGrid | param, table | Returns the value of a parameter from a given height, individual value for all grid points |


## luatool

luatool variable represents the plugin itself. This variable is used to fetch and write data.

    local grid = luatool:Fetch(current_time, current_level, par1, current_forecast_type)

    luatool:WriteToFile(result)

Note! The argument for WriteToFile MUST be 'result'!

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| string | ClassName | | Returns class name |
| table | Fetch | forecast_time, level, param | Fetch data with given search arguments |
| info | FetchInfo | forecast_time, level, param | Fetch data with given search arguments, return info |
| info | FetchInfoWithType | forecast_time, level, param, forecast_type | Fetch data with given search arguments including forecast_type, return info |
| table | FetchWithArgs | table | Fetch data with given search arguments |
| info | FetchInfoWithArgs | table | Fetch data with given search arguments, return info |
| | WriteToFile | table | Writes given data to file |

With FetchWithArgs and FetchInfoWithArgs, the function argument is table that should have the 
following keys:

Mandatory fields are:

* forecast_time
* level
* param OR params
    
Optional fields are:

* forecast_type, default: deterministic
* return_packed_data, false
* read_previous_forecast_if_not_found, false
* geom_name, use configuration value
* producer, use configuration value
* lsm_threshold, false
* do_interpolation, true
* do_level_transform, true
* do_vector_rotation, true
* use_cache, true

## Missing

Variable Missing is used in Himan to represent a missing value. It's value is NaN.

## neons

Variable neons is used to connect to Oracle-based database. DEPRECATED.

## radon

Variable radon is used to connect to PostgreSQL-based database.

| Return value  | Name | Arguments | Description | 
|---|---|---|---|
| string | ClassName | | Returns class name |
| string | GetProducerMetaData | producer, string | Return a piece of metadata from some producer. Table in database is producer_meta |

## result

Variable result represents the metadata for the calculation result. It is an info class instance.

## write_options

Variable write_options can be used to control the process of writing file to disk. So far the only option available is to define whether or not to use a bitmap for missing values. 

    write_options.use_bitmap = false

| Option | Description | Default value |
|---|---|---|
| use_bitmap | Control whether bitmap is used for missing values (grib) | true |


# Other functions

## Es_

Calculate water vapor saturated pressure in Pa.

```
-- Es_(Temperature)
-- Temperature in Kelvin
-- If dewpoint temperature used instead of air temperature, 
-- actual water vapour pressure is calculated.
 
local T = 269.3
 
local E = Es_(T)
-- Returned value is (saturated) water vapour pressure in Pa
```

## LCL_

Find LCL (lifted condensation level) properties.

```
-- LCL_(Pressure, Temperature, Dewpoint)
-- Pressure in Pa, temperatures in Kelvin
 
local P = 100100
local T = 273.15
local TD = 270
 
local lcl = LCL_(P, T, TD)
 
-- Returned data is in Pa, K and g/kg
print("lcl pressure: " .. lcl.P .. " temperature: " .. lcl.T .. " specific humidity: " .. lcl.Q)
```

## SpecificHumidityFromRH_

Calculate specific humidity from relative humidity, temperature and pressure.

```
-- SpecificHumidityFromRH_(Relative humidity, Temperature, Pressure)
-- Relative humidity in percent, temperature in Kelvin, pressure in Pa

local Q = SpecificHumidityFromRH_(80, 293.15, 100000)
-- Returned value is specific humidity in kg/kg
```

## VirtualTemperatureFromQ_

Calculate virtual temperature from temperature and specific humidity.

```
-- VirtualTemperatureFromQ_(Temperature, Specific humidity)
-- Temperature in Kelvin, specific humidity in kg/kg

local Tv = VirtualTemperatureFromQ_(293.15, 0.01)
-- Returned value is virtual temperature in Kelvin
```

## ElevationAngle_

Calculate sun elevation angle.

```
-- ElevationAngle_(point, time)

local point = result:GetLatLon(1)
local time = current_time:GetValidDateTime()

print(ElevationAngle_(point, time))
```

## ParseBoolean

Parse a string to boolean.

```
local value = ParseBoolean("true")
```

# Utility scripts

Utility scripts are shared Lua modules available to all scripts. They must be loaded explicitly with `require`.

```lua
local utils = require("utils")
```

| Function | Arguments | Return value | Description |
|---|---|---|---|
| round | number | number | Rounds n to the nearest integer |
| grid_resolution_km | grid | number | Returns the approximate grid resolution in kilometres, converting from the grid's native units. Use this instead of reading GetDi() directly |
| create_mask | resolution_km, radius_km, shape, normalize | matrixf | Returns a mask as a matrixf to be used with filtering or local maximum or minimum. shape: "square", "circle", or a custom function(i, j, center, grid_radius) returning a weight. normalize: if true, weights are divided by their sum so the kernel sums to 1. Returns nil on invalid arguments, so check the return value |

## Grid resolution

`create_mask` needs the grid resolution in kilometres, but grids do not all store
their spacing in the same unit:

* projected grids (lambert, stereographic, ...) store `Di`/`Dj` in **metres**
* geographic grids (`kLatitudeLongitude`, `kRotatedLatitudeLongitude`) store them in **degrees**

So `GetDi()/1000` is correct only for projected grids. On a 0.1 degree latlon grid it
yields 0.0001 km instead of ~11 km, and a mask built from that is large enough to
exhaust memory. Use `grid_resolution_km` instead, which branches on `GetGridType()`:

```lua
local res = utils.grid_resolution_km(result:GetGrid())
```

For latlon grids the value is derived from `Dj`, because a degree of latitude has a
constant length while a degree of longitude shrinks by cos(latitude). The returned
figure is therefore approximate for east-west distances, increasingly so towards the
poles.

Note that a smoothing radius smaller than one grid cell gives a 1x1 kernel, which is a
no-op rather than an error. Pick a radius that makes sense for the resolution of the
data being processed.

## Masking

Use `normalize = true` with `Filter2D` for smoothing — weights sum to 1 so values stay in range:

```lua
-- Smooth a field over a 10 km radius
local avg_mask = utils.create_mask(utils.grid_resolution_km(result:GetGrid()), 10, "circle", true)
local smoothed = Filter2D(datamat, avg_mask, configuration:GetUseCuda()):GetValues()
```

Use `normalize = false` with `Max2D`/`Min2D` for neighbourhood statistics — weights are just 1s acting as a mask:

```lua
-- Find the maximum value within a 50 km square neighbourhood
local mask = utils.create_mask(utils.grid_resolution_km(result:GetGrid()), 50, "square", false)
local neighbourhood_max = Max2D(datamat, mask, configuration:GetUseCuda()):GetValues()
```

Custom shape functions enable kernels like Gaussian:

```lua
local sigma = 3  -- standard deviation in grid cells
local gauss = utils.create_mask(utils.grid_resolution_km(result:GetGrid()), 10, function(i, j, center, grid_radius)
  local dx, dy = i - center, j - center
  return math.exp(-(dx*dx + dy*dy) / (2 * sigma * sigma))
end, true)
```

# Examples

To launch a lua script, we'll need the lua script itself and a himan configuration in json format.

The following json file can be used to launch a lua script.

## json

```
{
    "source_geom_name" : "RCR068",
    "target_geom_name" : "RCR068",
    "source_producer" : "1,230",
    "target_producer" : "230",
    "start_hour" : "1",
    "stop_hour" : "1",
    "step" : "1",
    "file_write" : "multiple",
    "origintime" : "latest",
 
    "processqueue" : [
    {
        "leveltype" : "height",
        "levels" : "2",
        "plugins" : [ {
            "name" : "luatool",
            "luafile" : [ "dewpoint-deficit.lua" ]
        } ]
    }
    ]
}
```

## ws5000m

Interpolates wind speed to 5000 meters

```
--[[
ws5000m.lua
 
Example lua script to calculate wind speed at 5000 meters.
]]
 
logger:Info("Calculating wind speed at 5000 meters")
 
wsparam = param("FF-MS")
 
-- "hitool" is a global variable which corresponds to hitool-plugin
-- returned variable data is a lua table
 
data = hitool:VerticalValue(wsparam, 5000)
 
result:SetParam(param("WS5000M-MS"))
 
-- SetValues() sets the table to the result-class which holds all the needed metadata
 
result:SetValues(data)
 
logger:Info("Writing results")
 
luatool:WriteToFile(result)
```

## Cloud base

Calculates cloud base height in feet.

```
-- Max height to check for cloud base [m]
local maxH = 14000
 
-- Threshold for N (cloud amount) to calculate base [%]
local Nthreshold = 0.55
 
local N = param("N-0TO1")
 
-- findh: 1 = first value (of threshold) from sfc upwards
local Nheight = hitool:VerticalHeight(N, 0, maxH, Nthreshold, 1)
 
if not Nheight then
    N = param("N-PRCNT")
     
    Nthreshold = 100 * Nthreshold
 
    Nheight = hitool:VerticalHeight(N, 0, maxH, Nthreshold, 1)
end
 
if not Nheight then
    logger:Error("No data found")
    return
end
 
-- N max value near the surface (15m ~ 50ft)
local lowNmax = hitool:VerticalMaximum(N, 0, 15)
 
if not lowNmax then
    logger:Error("No data found")
    return
end
 
local ceiling = {}
 
for i = 1, #lowNmax do
    local nh = Nheight[i]
    local nmax = lowNmax[i]
 
    local ceil = kFloatMissing
 
    -- Nthreshold is not always found for low clouds starting from ~sfc
 
    if nmax > Nthreshold then
        nh = 14
    end
 
    -- Result converted to feet:
    -- below 100ft at 50ft resolution  (15m ~ 50ft)
    -- below 10000ft at 100ft resolution  (10000ft = 3048m)
    -- above 10000ft at 500ft resolution
 
    if nh < 15 then
        ceil = math.floor(0.5 + nh/30.48*2) * 50
    elseif nh < 3048 then
        ceil = math.floor(0.5 + nh/30.48) * 100
    else
        ceil = math.floor(0.5 + nh/304.8*2) * 500
    end
 
    ceiling[i] = ceil
end
 
result:SetParam(param("CL-FT"))
result:SetValues(ceiling)
 
luatool:WriteToFile(result)
```
