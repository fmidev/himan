-- Calculate virtual temperature from temperature and specific humidity:
--
--   Tv = T * (1 + 0.61 * q)
--
-- Reads T-K and Q-KGKG from the level being calculated and writes TVIRT-K.
-- Pressure is not needed, so the script works for any level type where both
-- parameters exist.

local t = luatool:Fetch(current_time, current_level, param("T-K"), current_forecast_type)

if not t then
  logger:Error("T-K data not found")
  return
end

local q = luatool:Fetch(current_time, current_level, param("Q-KGKG"), current_forecast_type)

if not q then
  logger:Error("Q-KGKG data not found")
  return
end

local tv = {}

-- Missing values are NaN and propagate to the result
for i = 1, #t do
  tv[i] = t[i] * (1 + 0.61 * q[i])
end

result:SetParam(param("TVIRT-K"))
result:SetValues(tv)
luatool:WriteToFile(result)
