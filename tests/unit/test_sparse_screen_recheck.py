from dataclasses import replace

import numpy as np
import pytest

from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.experiments.sparse_screen_recheck import _matching_peer, recheck_sparse_screen
from hybrid_drive.experiments.stereo_screen import MeasuredScreen, shadow_line_from_surface
from hybrid_drive.geometry.camera import CameraCalibration


_CAMERA_NAMES = ('CAM_F0','CAM_L0','CAM_L2','CAM_B0','CAM_R2','CAM_R0')
_WIDTH,_HEIGHT = 1280,720
_K = ((640.,0.,639.5),(0.,640.,359.5),(0.,0.,1.))
_R = np.array(((0.,-1.,0.),(0.,0.,-1.),(1.,0.,0.)))
_TEXTURE = np.random.default_rng(352).integers(50,210,size=(150,150),dtype=np.uint8)


@pytest.fixture(scope='module')
def images():
    cv2=pytest.importorskip('cv2')
    vx=np.arange(_WIDTH)[None,:]
    vy=np.arange(_HEIGHT)[:,None]

    def capture(stamp,ego_x,*,panel_x=18.,gap=False,rig='metric-sparse-fixture'):
        views=[]
        for name,direction in zip(_CAMERA_NAMES,SURROUND_ORDER,strict=True):
            extrinsic=np.eye(4)
            extrinsic[:3,:3]=_R
            if name in ('CAM_L0','CAM_R0'):
                origin=np.array((.5,.8 if name=='CAM_L0' else -.8,1.55))
                extrinsic[:3,3]=-_R@origin
                cal=CameraCalibration(name,_WIDTH,_HEIGHT,_K,extrinsic)
                distance=panel_x-ego_x-origin[0]
                yy,zz=np.broadcast_arrays(origin[1]-(vx-_K[0][2])*distance/640.,
                                          origin[2]-(vy-_K[1][2])*distance/640.)
                panel=(1.61<=yy)&(yy<=4.03)&(.30<=zz)&(zz<=2.65)
                if gap:
                    panel&=~((2.30<yy)&(yy<3.36)&(.95<zz)&(zz<1.98))
                intensity=cv2.remap(_TEXTURE,((yy-1.6)*58).astype('f4'),((zz-.2)*57).astype('f4'),
                                    cv2.INTER_LINEAR)
                shades=np.where(panel,intensity,104).astype(np.uint8)
                rgb=np.repeat(shades[...,None],3,axis=-1)
            else:
                cal=CameraCalibration(name,8,8,((4.,0.,3.5),(0.,4.,3.5),(0.,0.,1.)),extrinsic)
                rgb=np.zeros((8,8,3),np.uint8)
            views.append(SurroundView(direction,cal,rgb))
        pose=np.eye(4)
        pose[0,3]=ego_x
        return CameraSnapshot('capture-'+str(stamp),stamp,pose,None,views,rig_id=rig)

    return capture


@pytest.fixture(scope='module')
def source(images):
    before=images(500_000,0.)
    # Supply a source measurement in the fixture; the fresh rectangle must
    # then be independently derived from rendered texture and calibration.
    panel=MeasuredScreen(before.content_sha256,before.ref_time_us,(18.,2.82,1.475),(1.66,3.98),(.35,2.6),
                         (0.,0.),.1,.98,512)
    return before,panel,panel.center_in_world(before)


def recheck(current,source):
    before,panel,anchor=source
    return recheck_sparse_screen(current,panel,anchor,source_rig_id=before.rig_id)


def test_sparse_range_is_fresh_and_supports_the_same_foreground_shadow(images,source):
    current=images(1_000_000,2.)
    before,old,_=source
    result=recheck(current,source)
    assert result.disposition=='confirmed_current_plane', result
    assert result.source_sha256==before.content_sha256
    assert (result.current_sha256,result.current_time_us)==(current.content_sha256,current.ref_time_us)
    assert result.screen.snapshot_sha256==current.content_sha256
    assert result.screen.center_xyz[0]==pytest.approx(16.,abs=.18)
    assert result.screen.center_xyz[0]!=old.center_xyz[0]
    assert result.screen.points>=18 and result.competing_patches==0
    assert shadow_line_from_surface(current,result.screen) is not None


@pytest.mark.parametrize('actual_x',[15.5,20.5])
def test_witness_at_wrong_depth_cannot_be_substituted_for_source_panel(images,source,actual_x):
    result=recheck(images(1_000_000,2.,panel_x=actual_x),source)
    assert result.disposition=='competing_current_range', result
    assert result.screen is None and result.competing_patches>0


def test_an_unmeasured_middle_cannot_be_filled_from_a_measured_frame_border(images,source):
    result=recheck(images(1_000_000,2.,gap=True),source)
    assert result.disposition=='insufficient_current_plane_support', result
    assert result.screen is None and result.reciprocal_patches>=18


def test_wrong_rig_same_frame_and_stale_capture_cannot_refresh_an_anchor(images,source):
    before,screen,anchor=source
    for now in (before,images(1_000_000,2.,rig='unbound-rig'),images(6_500_000,2.)):
        result=recheck(now,source)
        assert result.disposition=='incompatible_capture'
        assert result.screen is None
    invented=replace(screen,y_span=(3.,1.))
    with pytest.raises(ValueError,match='Invalid source panel'):
        recheck_sparse_screen(images(1_000_000,2.),invented,anchor,source_rig_id=before.rig_id)


def test_repeated_epipolar_texture_fails_uniqueness_even_with_strong_correlation():
    pytest.importorskip('cv2')
    rng=np.random.default_rng(18)
    source=np.tile(rng.integers(30,220,size=(21,13),dtype=np.uint8),(1,30))
    other=np.roll(source,-17,axis=1)
    valid=np.ones_like(other)
    assert _matching_peer(source,other,valid,valid,300,10,direction=-1) is None
