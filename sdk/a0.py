import subprocess
from pathlib import Path
from typing import NamedTuple, Optional

DEFAULT_A0C = Path(__file__).resolve().parent.parent / "compiler" / "a0c" / "target" / "release" / "a0c.exe"


class LoadInfo(NamedTuple):
    eff: str
    ty: str
    a0b_bytes: int
    jit_bytes: int
    compile_us: float
    a0b_hex: str


class GraphInfo(NamedTuple):
    stages: int
    jit_bytes: int
    compile_us: float


class RunResult(NamedTuple):
    val: int
    mem0: int
    events: int


class A0Error(RuntimeError):
    pass


class A0Runtime:
    """Zero-dependency Python SDK for the persistent `a0c daemon` silicon JIT."""

    def __init__(self, a0c_path: Optional[Path] = None):
        self.a0c_path = Path(a0c_path) if a0c_path else DEFAULT_A0C
        self._proc: Optional[subprocess.Popen[str]] = None

    def __enter__(self) -> "A0Runtime":
        self._proc = subprocess.Popen(
            [str(self.a0c_path), "daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def _cmd(self, line: str) -> str:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise A0Error("A0Runtime is not open")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp = self._proc.stdout.readline()
        if not resp:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise A0Error(f"daemon closed unexpectedly: {err}")
        resp = resp.strip()
        if resp.startswith("ERR "):
            raise A0Error(resp[4:])
        return resp

    def load(self, name: str, a0_src: str) -> LoadInfo:
        resp = self._cmd(f"LOAD {name} {a0_src}")
        parts = resp.split()
        if len(parts) < 7 or parts[0] != "OK":
            raise A0Error(f"unexpected LOAD response: {resp}")
        return LoadInfo(
            eff=parts[1],
            ty=parts[2],
            a0b_bytes=int(parts[3]),
            jit_bytes=int(parts[4]),
            compile_us=float(parts[5]),
            a0b_hex=parts[6],
        )

    def load_a0b(self, name: str, hex_str: str) -> LoadInfo:
        resp = self._cmd(f"LOAD_A0B {name} {hex_str}")
        parts = resp.split()
        if len(parts) < 7 or parts[0] != "OK":
            raise A0Error(f"unexpected LOAD_A0B response: {resp}")
        return LoadInfo(
            eff=parts[1],
            ty=parts[2],
            a0b_bytes=int(parts[3]),
            jit_bytes=int(parts[4]),
            compile_us=float(parts[5]),
            a0b_hex=parts[6],
        )

    def load_graph(self, name: str, stages: list[str]) -> GraphInfo:
        joined = " || ".join(stages)
        resp = self._cmd(f"GRAPH {name} {joined}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "OK_GRAPH":
            raise A0Error(f"unexpected GRAPH response: {resp}")
        return GraphInfo(
            stages=int(parts[1]),
            jit_bytes=int(parts[2]),
            compile_us=float(parts[3]),
        )

    def load_dag(self, name: str, nodes: list[str]) -> GraphInfo:
        joined = " ;; ".join(nodes)
        resp = self._cmd(f"DAG {name} {joined}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "OK_DAG":
            raise A0Error(f"unexpected DAG response: {resp}")
        return GraphInfo(
            stages=int(parts[1]),
            jit_bytes=int(parts[2]),
            compile_us=float(parts[3]),
        )

    def run(self, name: str, arg0: int = 0, oracle: int = 0) -> RunResult:
        resp = self._cmd(f"RUN {name} {arg0} {oracle}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "RES":
            raise A0Error(f"unexpected RUN response: {resp}")
        return RunResult(
            val=int(parts[1]),
            mem0=int(parts[2]),
            events=int(parts[3]),
        )

    def run_io(self, name: str, arg0: int, ch0: int, ch11: int = 0) -> tuple[int, int, list[tuple[int, int]]]:
        resp = self._cmd(f"RUN_IO {name} {arg0} {ch0} {ch11}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "RES_IO":
            raise A0Error(f"unexpected RUN_IO response: {resp}")
        emits: list[tuple[int, int]] = []
        if parts[3] != "-":
            for item in parts[3].split(","):
                c_s, p_s = item.split(":", 1)
                emits.append((int(c_s), int(p_s)))
        return int(parts[1]), int(parts[2]), emits

    def vm_run(self, name: str, arg0: int = 0, oracle: int = 0) -> RunResult:
        resp = self._cmd(f"VM_RUN {name} {arg0} {oracle}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "RES":
            raise A0Error(f"unexpected VM_RUN response: {resp}")
        return RunResult(
            val=int(parts[1]),
            mem0=int(parts[2]),
            events=int(parts[3]),
        )

    def reset(self, name: str) -> None:
        resp = self._cmd(f"RESET {name}")
        if resp != "OK_RESET":
            raise A0Error(f"unexpected RESET response: {resp}")

    def lib_load(self, path: str) -> int:
        resp = self._cmd(f"LIB_LOAD {path}")
        parts = resp.split()
        if len(parts) < 2 or parts[0] != "OK_LIB":
            raise A0Error(f"unexpected LIB_LOAD response: {resp}")
        return int(parts[1])

    def lib_list(self) -> dict[str, str]:
        resp = self._cmd("LIB_LIST")
        parts = resp.split()
        if not parts or parts[0] != "OK_LIST":
            raise A0Error(f"unexpected LIB_LIST response: {resp}")
        out: dict[str, str] = {}
        for item in parts[1:]:
            k, v = item.split("=", 1)
            out[k] = v
        return out

    def mem_set(self, name: str, slot: int, val: int) -> None:
        resp = self._cmd(f"MEM_SET {name} {slot} {val}")
        if resp != "OK_MEM":
            raise A0Error(f"unexpected MEM_SET response: {resp}")

    def arena_set(self, idx: int, val: int) -> None:
        resp = self._cmd(f"ARENA_SET {idx} {val}")
        if resp != "OK_ARENA":
            raise A0Error(f"unexpected ARENA_SET response: {resp}")

    def arena_get(self, idx: int) -> int:
        resp = self._cmd(f"ARENA_GET {idx}")
        parts = resp.split()
        if len(parts) != 2 or parts[0] != "OK_ARENA_VAL":
            raise A0Error(f"unexpected ARENA_GET response: {resp}")
        return int(parts[1])

    def arena_zero(self) -> None:
        resp = self._cmd("ARENA_ZERO")
        if resp != "OK_ARENA":
            raise A0Error(f"unexpected ARENA_ZERO response: {resp}")

    def cpu_cores(self) -> int:
        resp = self._cmd("CPU_CORES")
        parts = resp.split()
        if len(parts) != 2 or parts[0] != "CORES":
            raise A0Error(f"unexpected CPU_CORES response: {resp}")
        return int(parts[1])

    def par_run(self, name: str, threads: int, total_calls: int, arg: int = 0) -> dict:
        resp = self._cmd(f"PAR_RUN {name} {threads} {total_calls} {arg}")
        parts = resp.split()
        if not parts or parts[0] != "PAR_OK":
            raise A0Error(resp)
        out: dict = {}
        for item in parts[1:]:
            k, v = item.split("=", 1)
            if k in ("threads", "calls", "last", "checksum"):
                out[k] = int(v)
            else:
                out[k] = float(v)
        return out
