from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.fast.forecast_proposals import propose_from_forecast
from hybrid_drive.fast.metric_bev import observed_planning_motion, past_forward_speed
from hybrid_drive.safety.kinematics import KinematicLimits, check_kinematics
from test_forward_advisory import shot


def test_braking_history_average_cannot_authorize_the_current_plan():
    before, last = shot(0.,0.,8.), shot(.5,3.25,5.)
    measured = type(last.motion)(5.,0.,-6.,0.)
    now = CameraSnapshot(last.snapshot_id,last.ref_time_us,last.ego_to_world,measured,last.views,
                         rig_id=last.rig_id,max_skew_us=0)
    assert past_forward_speed(now,before)==6.5  # after a 0.5-s 6 m/s² brake
    observed = observed_planning_motion(now,before)
    assert observed is measured
    limits=KinematicLimits(.5,20.,8.,20.)

    def maintain(speed, initial_ax=None):
        p=propose_from_forecast(now.snapshot_id,now.ref_time_us,Pose2D(3.25,0.,0.),speed,(),initial_acceleration_mps2=initial_ax)
        return next(c.trajectory for c in p.plan.candidates if c.candidate_id=='maintain')

    assert not check_kinematics(maintain(6.5),measured,limits).within_limits
    assert not check_kinematics(maintain(observed.vx_mps),measured,limits).within_limits
    tapered = check_kinematics(maintain(observed.vx_mps,measured.ax_mps2),measured,limits)
    assert tapered.within_limits and tapered.max_jerk_mps3<=12.000001


def test_unmeasured_offline_replay_still_uses_only_observed_displacement():
    before,last=shot(0.,0.,8.),shot(.5,3.25,5.)
    raw=CameraSnapshot(last.snapshot_id,last.ref_time_us,last.ego_to_world,None,last.views,
                       rig_id=last.rig_id,max_skew_us=0)
    motion=observed_planning_motion(raw,before)
    assert motion.vx_mps==6.5 and motion.ax_mps2==0.


def test_tangent_speed_limits_do_not_erase_a_positive_distance():
    import numpy as np
    import pytest
    from hybrid_drive.fast.forecast_proposals import _planning_profile_x

    grid=np.arange(5)*.125
    minimum=_planning_profile_x(grid,.125,1.,-1.)
    maximum=_planning_profile_x(grid,59.625,-3.,3.)
    # v(t)=2(t-.25)^2 touches zero, and v(t)=60-6(t-.25)^2
    # touches the maximum. Neither is actually saturated on an interval.
    assert minimum[-1]==pytest.approx(.0208333333333333)
    assert maximum[-1]==pytest.approx(29.9375)
    assert (np.diff(minimum)>=0.).all() and (np.diff(maximum)>=0.).all()
