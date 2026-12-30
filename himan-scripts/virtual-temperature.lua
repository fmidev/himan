-- Calculate virtual temperature from temperature and humidity.
--
-- Reads T-K and Q-KGKG from the level being calculated and writes TVIRT-K.
--
-- If Q-KGKG is not available, specific humidity can be calculated from RH-PRCNT
-- on pressure levels by setting plugin option
--
--   "compute_q" : true

local t = luatool:Fetch(current_time, current_level, param("T-K"), current_forecast_type)

if not t then
  logger:Error("T-K data not found")
  return
end

local compute_q = configuration:Exists("compute_q") and ParseBoolean(configuration:GetValue("compute_q"))
local q = nil

if compute_q then
  -- Pressure is needed with RH, and it is known only for pressure levels
  if current_level:GetType() ~= HPLevelType.kPressure then
    logger:Error("compute_q works only on pressure levels")
    return
  end

  local rh = luatool:Fetch(current_time, current_level, param("RH-PRCNT"), current_forecast_type)

  if not rh then
    logger:Error("RH-PRCNT data not found")
    return
  end

  local p = current_level:GetValue() * 100 -- hPa to Pa
  q = {}

  for i = 1, #t do
    q[i] = SpecificHumidityFromRH_(rh[i], t[i], p)
  end
else
  q = luatool:Fetch(current_time, current_level, param("Q-KGKG"), current_forecast_type)

  if not q then
    logger:Error("Q-KGKG data not found")
    return
  end
end

local tv = {}

-- Missing values are NaN and propagate to the result
for i = 1, #t do
  tv[i] = VirtualTemperatureFromQ_(t[i], q[i])
end

result:SetParam(param("TVIRT-K"))
result:SetValues(tv)
luatool:WriteToFile(result)
