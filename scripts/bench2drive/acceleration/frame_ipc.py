"""One private shared slot per synchronous evaluator/worker process pair (Linux)."""

import carla_wire as wire

MAGIC = b"MVS4"
SIZE = wire.BODY_BYTES


def publish(stream, packet, slot):
    if not isinstance(packet, wire.RawObservation):
        raise TypeError("expected immutable observation")
    slot.seek(0)
    for image in packet.bgra:
        if slot.write(image) != wire.CAMERA_BYTES:
            raise OSError("incomplete camera slot")
    header = wire._observation_header(packet)
    header["sha256"] = packet.sha256
    wire._write_header(stream, MAGIC, header)


def receive(stream, slot):
    header = wire._read_header(stream, MAGIC, wire._OBS_KEYS, optional_keys={"route_intent"})
    if header is None:
        return None
    slot.seek(0)
    # Copy to the original immutable bytes and retain the standard digest check.
    return wire._read_observation_body(slot, header)
