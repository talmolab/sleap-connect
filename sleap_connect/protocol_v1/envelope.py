"""Wire envelope for the sleap-connect protocol v2.

Every message on the wire is one JSON object of the form
``{"v": 2, "type": "hello" | "req" | "res" | "event", ...}``.

This module handles frame (de)serialization and strict field-type validation;
dispatch and transport live in `server.py`.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from sleap_connect.auth.keypair import is_valid_nonce

PROTO_MIN = 2
PROTO_MAX = 2
PROTOCOL_VERSION = 2


class EnvelopeError(Exception):
    """Raised when a raw wire message doesn't parse as a valid envelope frame."""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_v(d: dict) -> int:
    v = d.get("v", PROTOCOL_VERSION)
    if not _is_int(v):
        raise EnvelopeError("Field 'v' must be an integer")
    return v


@dataclass
class Hello:
    """The `hello` frame — sent by both sides immediately on connect."""

    proto: Dict[str, int]
    agent: Dict[str, str]
    node_id: str
    nonce: str
    blob_port: Optional[int] = None
    proof: Optional[str] = None
    # Optional capabilities usable before pairing (e.g. "pair_check"). Peers
    # that don't know the field ignore it.
    features: Optional[List[str]] = None
    v: int = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        """Serialize to the wire dict shape."""
        d = {
            "v": self.v,
            "type": "hello",
            "proto": self.proto,
            "agent": self.agent,
            "node_id": self.node_id,
            "nonce": self.nonce,
        }
        if self.blob_port is not None:
            d["blob_port"] = self.blob_port
        if self.proof is not None:
            d["proof"] = self.proof
        if self.features is not None:
            d["features"] = list(self.features)
        return d

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Hello":
        """Deserialize and strictly validate types from a parsed wire dict."""
        v = _validate_v(d)
        proto = d["proto"]
        if (
            not isinstance(proto, dict)
            or not _is_int(proto.get("min"))
            or not _is_int(proto.get("max"))
        ):
            raise EnvelopeError("hello.proto must be {'min': int, 'max': int}")
        agent = d["agent"]
        if not isinstance(agent, dict):
            raise EnvelopeError("hello.agent must be an object")
        node_id = d["node_id"]
        if not isinstance(node_id, str) or not node_id:
            raise EnvelopeError("hello.node_id must be a non-empty string")
        nonce = d["nonce"]
        if not is_valid_nonce(nonce):
            raise EnvelopeError(
                "hello.nonce must be a non-empty ASCII string (<= 128 chars)"
            )
        blob_port = d.get("blob_port")
        if blob_port is not None and (
            not _is_int(blob_port) or not (1 <= blob_port <= 65535)
        ):
            raise EnvelopeError("hello.blob_port must be an integer in 1..65535")
        proof = d.get("proof")
        if proof is not None and not isinstance(proof, str):
            raise EnvelopeError("hello.proof must be a string")
        raw_features = d.get("features")
        # Lenient on purpose: an unusable list means "no features", not a bad hello.
        features = (
            [f for f in raw_features if isinstance(f, str)]
            if isinstance(raw_features, list)
            else None
        )
        return cls(
            v=v,
            proto=proto,
            agent=agent,
            node_id=node_id,
            nonce=nonce,
            blob_port=blob_port,
            proof=proof,
            features=features,
        )


@dataclass
class Req:
    """The `req` frame — a request, correlated to its `res` by `id`."""

    id: int
    method: str
    params: Dict[str, Any] = field(default_factory=dict)
    v: int = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        """Serialize to the wire dict shape."""
        return {
            "v": self.v,
            "type": "req",
            "id": self.id,
            "method": self.method,
            "params": self.params,
        }

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Req":
        """Deserialize and strictly validate types from a parsed wire dict."""
        v = _validate_v(d)
        req_id = d["id"]
        if not _is_int(req_id):
            raise EnvelopeError("req.id must be an integer")
        method = d["method"]
        if not isinstance(method, str) or not method:
            raise EnvelopeError("req.method must be a non-empty string")
        params = d.get("params", {})
        if not isinstance(params, dict):
            raise EnvelopeError("req.params must be an object")
        return cls(v=v, id=req_id, method=method, params=params)


@dataclass
class Res:
    """The `res` frame — a reply to a `req`, carrying `result` xor `error`."""

    id: int
    result: Optional[dict] = None
    error: Optional[dict] = None
    v: int = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        """Serialize to the wire dict shape."""
        d = {"v": self.v, "type": "res", "id": self.id}
        if self.error is not None:
            d["error"] = self.error
        else:
            d["result"] = self.result if self.result is not None else {}
        return d

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Res":
        """Deserialize and strictly validate types from a parsed wire dict."""
        v = _validate_v(d)
        res_id = d["id"]
        if not _is_int(res_id):
            raise EnvelopeError("res.id must be an integer")
        result = d.get("result")
        if result is not None and not isinstance(result, dict):
            raise EnvelopeError("res.result must be an object")
        error = d.get("error")
        if error is not None and not isinstance(error, dict):
            raise EnvelopeError("res.error must be an object")
        return cls(v=v, id=res_id, result=result, error=error)

    @classmethod
    def ok(cls, id: int, result: Optional[dict] = None) -> "Res":
        """Build a success reply."""
        return cls(id=id, result=result if result is not None else {})

    @classmethod
    def err(cls, id: int, code: str, msg: str, data: Any = None) -> "Res":
        """Build an error reply."""
        error: Dict[str, Any] = {"code": code, "msg": msg}
        if data is not None:
            error["data"] = data
        return cls(id=id, error=error)


@dataclass
class Event:
    """The `event` frame — unsolicited, server→client, per-job sequenced."""

    topic: str
    seq: int
    data: Dict[str, Any]
    job_id: Optional[str] = None
    v: int = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        """Serialize to the wire dict shape."""
        d = {
            "v": self.v,
            "type": "event",
            "topic": self.topic,
            "seq": self.seq,
            "data": self.data,
        }
        if self.job_id is not None:
            d["job_id"] = self.job_id
        return d

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        """Deserialize and strictly validate types from a parsed wire dict."""
        v = _validate_v(d)
        topic = d["topic"]
        if not isinstance(topic, str) or not topic:
            raise EnvelopeError("event.topic must be a non-empty string")
        seq = d["seq"]
        if not _is_int(seq):
            raise EnvelopeError("event.seq must be an integer")
        data = d.get("data", {})
        if not isinstance(data, dict):
            raise EnvelopeError("event.data must be an object")
        job_id = d.get("job_id")
        if job_id is not None and not isinstance(job_id, str):
            raise EnvelopeError("event.job_id must be a string")
        return cls(v=v, topic=topic, seq=seq, data=data, job_id=job_id)


Envelope = Union[Hello, Req, Res, Event]

_FRAME_TYPES = {
    "hello": Hello,
    "req": Req,
    "res": Res,
    "event": Event,
}


def parse_envelope(raw: str) -> Envelope:
    """Parse a raw wire message into the appropriate frame type.

    Raises:
        EnvelopeError: If `raw` isn't valid JSON, has an unrecognized or
            missing `type`, or fails field presence/type validation.
    """
    if not isinstance(raw, str):
        raise EnvelopeError("Envelope frame must be a JSON string")
    try:
        d = json.loads(raw)
    except json.JSONDecodeError as e:
        raise EnvelopeError(f"Invalid JSON: {e}") from e

    if not isinstance(d, dict):
        raise EnvelopeError("Envelope frame must be a JSON object")

    frame_type = d.get("type")
    if not isinstance(frame_type, str):
        raise EnvelopeError(f"Unknown or missing envelope type: {frame_type!r}")
    cls = _FRAME_TYPES.get(frame_type)
    if cls is None:
        raise EnvelopeError(f"Unknown or missing envelope type: {frame_type!r}")

    try:
        return cls.from_dict(d)
    except KeyError as e:
        raise EnvelopeError(
            f"Missing required field {e} for type {frame_type!r}"
        ) from e
