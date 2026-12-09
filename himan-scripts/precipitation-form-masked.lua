-- Mask precipitation form with form-dependent precipitation rate thresholds.
--
-- Reads PRECFORM2-N and one hour precipitation (RRR-KGM2, mm/h) and writes
-- PRECFORM5-N, where rain, sleet and snow are kept only if the precipitation
-- rate exceeds the form's threshold. Other forms are passed through as is,
-- i.e. they keep the PRECFORM2-N condition rr > 0.
--
-- PRECFORM5-N is meant as input for ensemble probabilities of precipitation
-- form (PROB-RAIN, PROB-SLEET, PROB-SNOW, ...). The parameter is defined by
-- the thresholds below, so they are intentionally not configurable.
--
-- Reason: models often produce a few hundredths of mm/h from thin cloud that
-- doesn't actually precipitate. When most ensemble members do this, the
-- probabilities of e.g. rain or snow become far too high, up to 100 %.

-- Minimum precipitation rate (mm/h, exclusive) per precipitation form code
local thresholds = {
  [1] = 0.04, -- rain
  [2] = 0.04, -- sleet
  [3] = 0.04, -- snow
}

local l0 = level(HPLevelType.kHeight, 0)

local par_form = param("PRECFORM2-N")
local par_rr = param("RRR-KGM2", aggregation(HPAggregationType.kAccumulation, time_duration("01:00")), processing_type())

local form = luatool:Fetch(current_time, l0, par_form, current_forecast_type)

if not form then
  logger:Error("PRECFORM2-N data not found")
  return
end

local rr = luatool:Fetch(current_time, l0, par_rr, current_forecast_type)

if not rr then
  logger:Error("RRR-KGM2 data not found")
  return
end

local masked = {}

for i = 1, #form do
  local f = form[i]
  local limit = thresholds[f]

  -- NaN comparison is false, so missing precipitation also masks the value
  if limit and not (rr[i] > limit) then
    f = missing
  end

  masked[i] = f
end

result:SetParam(param("PRECFORM5-N"))
result:SetValues(masked)
luatool:WriteToFile(result)
