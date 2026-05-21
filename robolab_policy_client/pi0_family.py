# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import logging

import numpy as np
from openpi_client import image_tools, websocket_client_policy

from robolab.eval.base_client import InferenceClient

logger = logging.getLogger(__name__)


# Pad a sub-N batch to a fixed wire batch size by repeating the first request
# so JAX doesn't retrace mid-rollout as envs terminate. Padded responses are discarded.
def _pad_to_size(requests: list, size: int) -> list:
    if size is None or size <= len(requests):
        return requests
    pad = requests[0]
    return list(requests) + [pad] * (size - len(requests))


class Pi0DroidJointposClient(InferenceClient):
    # Per-variant action horizons. One Pi0 server class serves multiple trained
    # variants; each has its own training-time action_horizon. Callers pass
    # ``policy_variant`` to select the right default, or override directly via
    # ``open_loop_horizon``.
    DEFAULT_HORIZONS: dict[str, int] = {
        "pi0": 10,
        "pi0_fast": 10,
        "paligemma": 10,
        "paligemma_fast": 10,
        "pi05": 15,
    }
    FALLBACK_HORIZON: int = 15

    def __init__(
        self,
        remote_host: str = "localhost",
        remote_port: int = 8000,
        open_loop_horizon: int | None = None,
        remote_uri: str | None = None,
        policy_variant: str = "pi05",
    ) -> None:
        super().__init__()
        if open_loop_horizon is None:
            open_loop_horizon = self.DEFAULT_HORIZONS.get(policy_variant, self.FALLBACK_HORIZON)
        self.open_loop_horizon = int(open_loop_horizon)
        self.policy_variant = policy_variant
        self._remote_uri = remote_uri
        self._remote_host = remote_host
        self._remote_port = remote_port
        self._display = remote_uri if remote_uri is not None else f"{remote_host}:{remote_port}"

        print(f"[{self.__class__.__name__}] Awaiting for server on {self._display} to be ready...")
        self.client = self._connect()
        print(f"[{self.__class__.__name__}] Connected to {self._display}.")

    def _connect(self):
        if self._remote_uri is not None:
            return websocket_client_policy.WebsocketClientPolicy(self._remote_uri)
        return websocket_client_policy.WebsocketClientPolicy(self._remote_host, self._remote_port)

    def _connect_batch(self):
        if getattr(self, "_batch_client", None) is not None:
            return self._batch_client
        if self._remote_uri is not None:
            self._batch_client = websocket_client_policy.WebsocketBatchClientPolicy(self._remote_uri)
        else:
            self._batch_client = websocket_client_policy.WebsocketBatchClientPolicy(
                self._remote_host, self._remote_port
            )
        return self._batch_client

    # Set ROBOLAB_DEBUG_FIRST_INFER=<output_dir> to dump the first batched infer call
    # (per-env packed request hash + arrays + returned chunk) for divergence debugging.
    _dumped_first_infer = False

    def _dump_first_infer(self, refresh_envs, requests, padded, responses) -> None:
        import hashlib
        import json
        import os

        dbg_root = os.environ.get("ROBOLAB_DEBUG_FIRST_INFER")
        if not dbg_root:
            return
        dbg_dir = os.path.join(dbg_root, "_dbg_first_infer")
        os.makedirs(dbg_dir, exist_ok=True)

        from openpi_client import msgpack_numpy
        packer = msgpack_numpy.Packer()

        summary: dict = {"refresh_envs": list(map(int, refresh_envs)), "padded_size": len(padded)}
        for i, eid in enumerate(refresh_envs):
            req = requests[i]
            packed = packer.pack(req)
            req_hash = hashlib.sha256(packed).hexdigest()
            entry: dict = {
                "env_id": int(eid),
                "packed_request_bytes": len(packed),
                "packed_request_sha256": req_hash,
                "prompt": req.get("prompt"),
            }
            for k in (
                "observation/exterior_image_1_left",
                "observation/wrist_image_left",
                "observation/joint_position",
                "observation/gripper_position",
            ):
                v = req.get(k)
                if v is None:
                    continue
                arr = np.asarray(v)
                fname = k.replace("/", "_")
                np.save(os.path.join(dbg_dir, f"env_{eid}_{fname}.npy"), arr)
                entry[f"{k}_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
                entry[f"{k}_shape"] = list(arr.shape)
                entry[f"{k}_dtype"] = str(arr.dtype)

            chunk = self._unpack_response(responses[i])
            np.save(os.path.join(dbg_dir, f"env_{eid}_chunk.npy"), chunk)
            entry["returned_chunk_sha256"] = hashlib.sha256(chunk.tobytes()).hexdigest()
            entry["returned_chunk_shape"] = list(chunk.shape)
            entry["returned_chunk_first_action"] = chunk[0].tolist()

            with open(os.path.join(dbg_dir, f"env_{eid}.json"), "w") as f:
                json.dump(entry, f, indent=2)
            summary[f"env_{eid}"] = {
                "packed_sha256": req_hash,
                "chunk_sha256": entry["returned_chunk_sha256"],
            }

        with open(os.path.join(dbg_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[DBG first-infer] Dumped per-env packed requests + chunks to {dbg_dir}", flush=True)

    def infer_batch(
        self,
        raw_obs: dict,
        instr_by_env: dict[int, str],
        active_env_ids: list[int],
        *,
        viz_env_id: int | None = None,
        pad_to: int | None = None,
    ) -> dict[int, dict]:
        """Batched analogue of :meth:`infer` for multi-env rollouts.

        Sends all chunk-exhausted envs in one /infer_batch call, padded to
        ``pad_to`` for stable JAX batch dim. Builds viz only for ``viz_env_id``.
        """
        extracted: dict[int, dict] = {
            eid: self._extract_observation(raw_obs, env_id=eid) for eid in active_env_ids
        }

        refresh_envs: list[int] = [eid for eid in active_env_ids if self._needs_refresh(eid)]

        if refresh_envs:
            requests = [self._pack_request(extracted[eid], instr_by_env[eid]) for eid in refresh_envs]
            padded = _pad_to_size(requests, pad_to)

            batch_client = self._connect_batch()
            responses = batch_client.infer_batch(padded)

            if not Pi0DroidJointposClient._dumped_first_infer:
                try:
                    self._dump_first_infer(refresh_envs, requests, padded, responses)
                finally:
                    Pi0DroidJointposClient._dumped_first_infer = True

            for i, eid in enumerate(refresh_envs):
                chunk = self._unpack_response(responses[i])
                chunk = self._postprocess_chunk(chunk)
                self._set_chunk(eid, chunk)

        out: dict[int, dict] = {}
        for eid in active_env_ids:
            action = self._next_action(eid)
            viz = self._build_visualization(extracted[eid]) if eid == viz_env_id else None
            out[eid] = {"action": action, "viz": viz}
        return out

    def reset_seed(self, seed: int) -> None:
        """Reset the openpi server's RNG to ``jax.random.key(seed)`` and flush local chunks.

        Requires the server to expose the ``/reset`` endpoint.
        """
        import websockets.sync.client
        from openpi_client import msgpack_numpy

        if self._remote_uri is not None:
            uri = self._remote_uri.rstrip("/") + "/reset"
        else:
            uri = f"ws://{self._remote_host}:{self._remote_port}/reset"

        with websockets.sync.client.connect(
            uri, compression=None, max_size=None, open_timeout=10.0
        ) as conn:
            conn.send(msgpack_numpy.Packer().pack({"seed": int(seed)}))
            ack = msgpack_numpy.unpackb(conn.recv(timeout=10.0))
        if not ack.get("ok"):
            raise RuntimeError(f"Server rejected reset_seed: {ack!r}")
        # Old chunks were produced with the previous RNG.
        self._chunks.clear()
        self._counters.clear()

    def _infer_with_retry(self, request: dict, max_retries: int = 3) -> dict:
        """Call server, reconnecting up to ``max_retries`` times on connection drop."""
        import websockets.exceptions

        for attempt in range(max_retries):
            try:
                return self.client.infer(request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as e:
                if attempt + 1 >= max_retries:
                    raise
                logger.warning(
                    "[%s] Connection lost (%s), reconnecting (attempt %d/%d)...",
                    self.__class__.__name__, e, attempt + 1, max_retries,
                )
                self.client = self._connect()
                # Flush chunk cache so all envs re-request on next step
                self._chunks.clear()
                self._counters.clear()

    # ---- required hooks -----------------------------------------------

    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        right_image = raw_obs["image_obs"]["over_shoulder_left_camera"][env_id].clone().detach().cpu().numpy()
        wrist_image = raw_obs["image_obs"]["wrist_cam"][env_id].clone().detach().cpu().numpy()

        robot_state = raw_obs["proprio_obs"]
        joint_position = robot_state["arm_joint_pos"][env_id].clone().detach().cpu().numpy()
        gripper_position = robot_state["gripper_pos"][env_id].clone().detach().cpu().numpy()

        return {
            "right_image": right_image,
            "wrist_image": wrist_image,
            "joint_position": joint_position,
            "gripper_position": gripper_position,
        }

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        return {
            "observation/exterior_image_1_left": image_tools.resize_with_pad(
                extracted_obs["right_image"], 224, 224
            ),
            "observation/wrist_image_left": image_tools.resize_with_pad(
                extracted_obs["wrist_image"], 224, 224
            ),
            "observation/joint_position": extracted_obs["joint_position"],
            "observation/gripper_position": extracted_obs["gripper_position"],
            "prompt": instruction,
        }

    def _query_server(self, request: dict) -> dict:
        return self._infer_with_retry(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        return np.asarray(response["actions"])

    # ---- optional hooks -----------------------------------------------

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        chunk = chunk.copy()
        chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
        return chunk

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray:
        img1 = image_tools.resize_with_pad(extracted_obs["right_image"], 224, 224)
        img2 = image_tools.resize_with_pad(extracted_obs["wrist_image"], 224, 224)
        return np.concatenate([img1, img2], axis=1)


if __name__ == "__main__":
    import time

    import torch

    client = Pi0DroidJointposClient()
    fake_obs = {
        "image_obs": {
            "over_shoulder_left_camera": [torch.zeros((224, 224, 3), dtype=torch.uint8)],
            "wrist_cam": [torch.zeros((224, 224, 3), dtype=torch.uint8)],
        },
        "proprio_obs": {
            "arm_joint_pos": torch.zeros((1, 7), dtype=torch.float32),
            "gripper_pos": torch.zeros((1, 1), dtype=torch.float32),
        },
    }
    fake_instruction = "pick up the object"

    start = time.time()
    client.infer(fake_obs, fake_instruction)  # warm up
    num = 20
    for _ in range(num):
        ret = client.infer(fake_obs, fake_instruction)
        print(ret["action"].shape)
    end = time.time()

    print(f"Average inference time: {(end - start) / num}")
