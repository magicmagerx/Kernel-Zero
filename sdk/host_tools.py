import time
from typing import Optional

from k0 import K0Runtime


class A0HostTools:
    """Zero-dependency live external host tool router for `sys_io.k0lib` / `ffi_bridge.k0lib` 64-bit RPC frames."""

    def __init__(self) -> None:
        self.kv: dict[int, int] = {}
        self.metrics: list[int] = []

    @staticmethod
    def decode_req(req: int) -> tuple[int, int, int]:
        tool_id = (req >> 48) & 0xFFFF
        op = (req >> 40) & 0xFF
        arg = req & 0xFFFFFFFFFF
        return tool_id, op, arg

    @staticmethod
    def encode_resp(status: int, result: int, meta: int = 0) -> int:
        return ((status & 0xFF) << 56) | ((meta & 0xFFFF) << 40) | (result & 0xFFFFFFFFFF)

    def handle(self, req: int) -> int:
        tool_id, op, arg = self.decode_req(req)
        if tool_id == 0:  # Ping
            return self.encode_resp(0, 1)
        if tool_id == 1:  # Monotonic Clock us
            us = int(time.monotonic() * 1_000_000) & 0xFFFFFFFFFF
            return self.encode_resp(0, us)
        if tool_id == 2:  # KV Store
            if op == 0:  # Get
                return self.encode_resp(0, self.kv.get(arg, 0))
            if op == 1:  # Put (key16 | val24)
                key = (arg >> 24) & 0xFFFF
                val = arg & 0xFFFFFF
                self.kv[key] = val
                return self.encode_resp(0, val)
            return self.encode_resp(1, 0)
        if tool_id == 3:  # Metric Logger
            self.metrics.append(arg)
            return self.encode_resp(0, arg)
        if tool_id == 4:  # Quantized Oracle Scorer
            score = ((arg * 37) + 13) & 0xFFFF
            return self.encode_resp(0, score)
        return self.encode_resp(255, 0)

    def call_silicon(
        self,
        rt: K0Runtime,
        kernel_name: str,
        ch0: int = 0,
        arg0: int = 0,
    ) -> tuple[int, int, list[tuple[int, int]], Optional[int]]:
        """Execute an `K0` `sys_io` kernel on x86-64 silicon, handling its `!10` -> `~11` RPC."""
        # Phase 1: capture !10 RPC request frame
        _, _, emits1 = rt.run_io(kernel_name, arg0, ch0, 0)
        req: Optional[int] = None
        for ch, payload in emits1:
            if ch == 10:
                req = payload
                break
        if req is None:
            return 0, 0, emits1, None
        resp = self.handle(req)
        # Phase 2: execute kernel on x86-64 silicon with real host response on ~11
        val, mem0, emits2 = rt.run_io(kernel_name, arg0, ch0, resp)
        return val, mem0, emits2, resp
