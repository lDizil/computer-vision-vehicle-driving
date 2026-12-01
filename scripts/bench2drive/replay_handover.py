"""Exact, read-only reconstruction of a frozen local handover recording."""

from dataclasses import replace
import json

from carla_adapter import SensorHistory
from carla_wire import ControlReply
from reactive_occlusion_world import OcclusionWireWorld
from reactive_wire_world import OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M, _describe


def reconstruct(arm, trace):
    """Yield causal inputs; verify the committed action before advancing."""
    world,hs=_setup(arm,trace,'near_stereo')
    lead=world.observe()
    _equal(_normalize(lead),trace['prehistory_camera'],'prehistory capture')
    if hs.accept(lead).previous is not None:
        raise ValueError('Frozen prehistory is not the first capture')
    neutral=ControlReply(lead.stamp,lead.sha256,'candidate',(0.,0.,0.))
    _equal(world.apply_reply(lead,neutral),OBSERVATION_STRIDE_TICKS,'prehistory advance')
    _equal(_normalize(world.observe()),trace['handover'],'scored start')
    for row in trace['trace']:
        packet=world.observe()
        _equal(_normalize(packet),row['observation'],'current camera/pose bytes')
        pair=hs.accept(packet)
        when=packet.stamp.sim_us/1e6-.5
        yield when,packet,pair,row
        prior=row['reply']
        if (prior['session'],prior['frame'],prior['sim_us'],prior['source_sha256'])!=(
                packet.stamp.session,packet.stamp.frame,packet.stamp.sim_us,packet.sha256):
            raise ValueError('Recorded reply is not bound to the same recovered packet')
        reply=ControlReply(packet.stamp,prior['source_sha256'],prior['status'],tuple(prior['control']))
        _equal(world.apply_reply(packet,reply),row['applied_ticks'],'recorded appended ticks')
        _equal(_normalize(world.observe()),row['next_observation'],'next camera/pose bytes')
    _equal(world.termination,trace['metrics']['termination'],'physical outcome')


def reconstruct_reframed(arm,trace,profile):
    """Render an alternate optics rig at exactly the verified physical state."""
    world,hs=_setup(arm,trace,profile)
    lead=world.observe()
    if hs.accept(lead).previous is not None:
        raise ValueError('Reframed prehistory is not the first capture')
    control=ControlReply(lead.stamp,lead.sha256,'candidate',(0.,0.,0.))
    _equal(world.apply_reply(lead,control),OBSERVATION_STRIDE_TICKS,'reframed prehistory advance')
    for when,source,source_pair,row in reconstruct(arm,trace):
        packet=world.observe()
        _equal(packet.navigation,source.navigation,'reframed physics and clock')
        pair=hs.accept(packet)
        yield when,source,source_pair,row,packet,pair
        # The same recorded command is rebound explicitly to the new pixels.
        # Neither the optical probe nor the model chooses a command here.
        command=row['reply']
        reply=ControlReply(packet.stamp,packet.sha256,command['status'],tuple(command['control']))
        _equal(world.apply_reply(packet,reply),row['applied_ticks'],'reframed applied ticks')
    _equal(world.termination,trace['metrics']['termination'],'reframed physical outcome')


def _setup(arm,trace,profile):
    session=trace['prehistory_camera']['session']
    world=OcclusionWireWorld(arm.split('-forward')[0].removesuffix('-fast'),session=session,
                             approach='long',camera_profile=profile)
    world._ego.x_m=-2.5
    world._ego.speed_mps=5.
    world._approach=replace(world._approach,exit_tick=world._approach.exit_tick+OBSERVATION_STRIDE_TICKS,
                            deadline_ticks=world._approach.deadline_ticks+OBSERVATION_STRIDE_TICKS)
    hs=SensorHistory(session=session,rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                     pinhole_verified=True,camera_profile=profile)
    return world,hs


def _normalize(packet):
    return json.loads(json.dumps(_describe(packet)))


def _equal(a,b,name):
    if a!=b:
        raise ValueError(f'Frozen handover differs at {name}')
