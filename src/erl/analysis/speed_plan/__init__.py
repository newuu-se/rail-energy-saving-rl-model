"""The speed plan of an evaluated trip, one row per 50 m of track, for a driver to follow.

Reads results/<trip>/action_profile[_stochastic].csv (one row per simulated second)
and writes results/<trip>/speed_plan_50m[_stochastic].csv with, for every 50 m from
departure:

  from_m, to_m       the stretch of track (distance from the departure station)
  clock_in           when the simulated train reached from_m (h:mm:ss after departure);
  time_in_s          the same in seconds
  limit_kmh          the lowest speed limit on the stretch
  target_pct         the policy's target at from_m, % of the speed limit there ("coast" =
                     it chose to coast). The policy picks a new target every 15 s.
  target_kmh         that target as a speed: target_pct × the limit at from_m
  mode               "drive": power up to the target and hold it (the simulator's driver
                     picked the notch); "coast": throttle off, because the train was
                     faster than its target (floor rule) or the policy chose to coast.
                     More than half of the stretch's seconds decide. Braking for a lower
                     limit or a station happens in either mode.
  speed_in_kmh,      the simulated train's speed when it entered and left the stretch:
  speed_out_kmh      the speed to be at on the real train at these points
  stop               1 if the train stood still on the stretch (a station stop)
  energy_kwh         energy consumed on the stretch (regeneration not subtracted)
  grade_perc         the track's grade on the stretch, % in the direction of travel
                     (+ uphill), averaged over its length
  curvature_perc     the track's curvature on the stretch as NeTrainSim takes it, % = 100
                     / curve radius in m (0 = straight), averaged over its length

Positions between two simulated seconds are interpolated linearly. Grade and curvature
come from the route's links file (LINK_FILE, and TRAIN_FILE / TRAIN_RETURN_FILE for the
trip's end nodes), mapped onto the trip's distance.

The Excel export writes both trips into one workbook, results/speed_plan_50m.xlsx: a
sheet per trip and an energy total. It needs openpyxl (pip install -e ".[xlsx]").
"""
