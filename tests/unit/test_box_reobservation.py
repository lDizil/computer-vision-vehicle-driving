from math import sin, cos

import numpy as np
import pytest

from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.experiments.box_reobservation import observe_opaque_core
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.camera import CameraCalibration


_W, _H = 384, 240
_INTRINSIC = ((137.,0.,191.5),(0.,137.,119.5),(0.,0.,1.))
_CAM_ROT = np.array(((0., -1., 0.), (0., 0., -1.), (1., 0., 0.)))


def scene(stamp, advance, *, raised=False, uniform=False):
    px,py=np.meshgrid(np.arange(_W),np.arange(_H))
    camera_ray=np.stack(((px-191.5)/137.,(py-119.5)/137.,np.ones_like(px)),axis=-1)
    cameras=[]
    pose=np.eye(4)
    pose[0,3]=advance
    for i,direction in enumerate(SURROUND_ORDER):
        absolute=np.array((.15*(i%2), .65*(i%3-1), 1.65))
        yaw=(i-2.5)*.045
        c,s=cos(yaw),sin(yaw)
        rot=_CAM_ROT@np.array(((c,s,0.),(-s,c,0.),(0.,0.,1.)))
        ext=np.eye(4)
        ext[:3,:3]=rot
        ext[:3,3]=-rot@absolute
        cal=CameraCalibration(direction.value,_W,_H,_INTRINSIC,ext)
        rays=camera_ray@rot
        known=rays[...,2]<-.015
        z=.55 if raised else 0.
        f=(z-absolute[2])/np.where(known,rays[...,2],-1.)
        point=absolute+rays*f[...,None]+pose[:3,3]
        x,y=point[...,0],point[...,1]
        texture=(124+27*np.sin(10.3*x+3.1*y)+35*np.cos(17.2*y-2.1*x)
                 +25*np.sin(2.6*x*x+4.77*y)+20*np.cos(6.7*y*y-6.1*x))
        img=np.where(known,texture.clip(0,255),80.).astype(np.uint8)
        if uniform:
            img[:]=80
        cameras.append(SurroundView(direction,cal,np.repeat(img[...,None],3,axis=-1),capture_us=stamp))
    return CameraSnapshot(f"reobs-{stamp}",stamp,pose,None,cameras,rig_id='test-rig',max_skew_us=0)


BOX=ForecastObject('opaque-core',(3.7,0.,.65),(1.6,1.3,1.1),0.,(0.,0.),.8)


def test_different_camera_baselines_observe_patches_through_the_empty_hypothesis():
    prev,now=scene(500_000,-1.),scene(1_000_000,0.)
    proof=observe_opaque_core(now,prev,BOX)
    assert proof.eligible_targets>0
    assert proof.checked_targets>0
    assert proof.has_sampled_far_match
    assert any(ray.reference_camera!=ray.other_current_camera for ray in proof.samples)
    assert all(ray.crossing_height_m>=.22 for ray in proof.samples)
    assert all(ray.layers_checked>2 for ray in proof.samples)


@pytest.mark.parametrize('which',['raised','uniform'])
def test_foreground_plane_or_untextured_patch_never_confirms_look_through(which):
    phases={which:True}
    prev,now=scene(500_000,-1.,**phases),scene(1_000_000,0.,**phases)
    proof=observe_opaque_core(now,prev,BOX)
    assert proof.eligible_targets>0
    assert not proof.has_sampled_far_match


def test_repeated_or_future_bundle_cannot_replace_the_causal_baseline():
    now=scene(1_000_000,0.)
    future=scene(1_500_000,1.)
    assert observe_opaque_core(now,now,BOX).eligible_targets==0
    assert observe_opaque_core(now,future,BOX).eligible_targets==0
