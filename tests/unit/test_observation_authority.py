from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.adapters.sparse4d_boxes import CanonicalSparse4DObserver
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.anchor_visibility import unresolved_anchor_boxes
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.safety.timed_contact import measure_timed_contacts


def test_sparse4d_adapter_preserves_length_axis_and_refuses_double_conversion():
    actor=ForecastObject('metric-10',(8.,0.,1.),(4.8,1.9,1.7),.3,(3.,.1),.8)
    old=SimpleNamespace(content_sha256='0'*64)
    now=SimpleNamespace(content_sha256='1'*64)
    aid=actor.object_id
    base={'schema':'mv-independent-metric-pair-v1','previous_snapshot_sha256':old.content_sha256,
          'current_snapshot_sha256':now.content_sha256,'actors':[{'object_id':aid,'size_wlh':list(actor.size_wlh)}],
          'runtime':{'schema':'mv-sparse4dv3-aligned-trace-runtime-v1','decoder_output_unchanged':True,
                     'source_commit':'4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750',
                     'trace_py_sha256':'00191461b00aa8ca8dfd8d1fb0b3ae83dd09b96ab7dac822a660c63280fa18c0'}}
    wrapped=CanonicalSparse4DObserver(SimpleNamespace(observe=lambda *args:((actor,),base)))
    adjusted,audit=wrapped.observe(old,now)
    assert adjusted==(replace(actor,size_wlh=(1.9,4.8,1.7)),)
    assert audit['actors'][0]['native_size_lwh']==[4.8,1.9,1.7]
    wrong=CanonicalSparse4DObserver(SimpleNamespace(observe=lambda *args:(adjusted,audit)))
    with pytest.raises(ValueError,match='pinned raw'):
        wrong.observe(old,now)


@pytest.mark.parametrize('externally_localized',[False,True])
def test_camera_inside_box_is_not_a_localized_anchor_without_an_outside_view(externally_localized):
    views=[]
    for i,side in enumerate(SURROUND_ORDER):
        cam_x=-6. if i==1 and externally_localized else 1.4
        e2c=((0,-1,0,0),(0,0,-1,1.3),(1,0,0,-cam_x),(0,0,0,1))
        cal=CameraCalibration(side.value,80,60,((60,0,40),(0,60,30),(0,0,1)),e2c)
        views.append(SurroundView(side,cal,np.full((60,80,3),90,np.uint8)))
    obs=CameraSnapshot('snap',1_000_000,np.eye(4),None,views,rig_id='test-rig')
    plan=CandidateSet('near-forecast','snap',1.,Pose2D(0.,0.,0.),(
        Candidate('forward',Trajectory([[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]],.5)),))
    actors=(ForecastObject('near',(1.5,0.,1.),(1.,2.,2.),0.,(0.,0.),.9),)
    history=measure_timed_contacts(plan,actors)
    assert history.gaps[0,0,0]<0.
    verdict=unresolved_anchor_boxes(history,actors,obs)
    assert bool(verdict) is not externally_localized
