"""Legacy physics-to-calendar adapter. Values are indexed by physical inclusive UTC closes."""
import numpy as np
import pandas as pd
def clock_values(index):
    minute=index.hour*60+index.minute+(index.second+index.microsecond/1e6)/60
    out={"F_1m__TIME_HOUR__utc":index.hour,"F_1m__TIME_WEEKDAY__utc":index.weekday,
         "F_1m__FUNDING_CLOCK__fixed_000816":480-minute%480}
    for label,zone,at in (("tokyo","Asia/Tokyo",540),("london","Europe/London",480),("new_york","America/New_York",570)):
        local=index.tz_convert(zone)
        out["F_1m__LOCAL_OPEN_CLOCK__"+label]=(local.hour*60+local.minute-at)%1440
    return out
