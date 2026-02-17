import argparse
import heapq
import os
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from typing import BinaryIO, List, Optional, Sequence, Tuple

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None


U128_BYTES = 16
MB = 1024 * 1024
RUN_IO_BUFFER_BYTES = 8 * MB
MERGE_FILE_BUFFER_BYTES = 1 * MB
RAM_BUDGET_BYTES = 1 * 1024 * MB
CHUNK_SIZE_BYTES = 100 * MB
MERGE_RAM_BUDGET_BYTES = RAM_BUDGET_BYTES // 4
FD_RESERVE = 64
MAX_OPEN_FILES_CAP = 4096
MAX_WORKERS_CAP = 4


def detect_fd_soft_limit() -> int:
    """Return process soft limit for open files with a safe fallback."""
    if resource is None:
        return 256

    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ValueError, OSError):
        return 256

    if soft_limit == resource.RLIM_INFINITY:
        return MAX_OPEN_FILES_CAP
    if soft_limit <= 0:
        return 256
    return int(soft_limit)


def auto_tune_runtime_params(workers_override: Optional[int]) -> Tuple[int, int, int]:
    """
    Derive chunk size, merge fan-in and worker count from fixed RAM budget and fd limits.
    """
    fd_soft_limit = detect_fd_soft_limit()
    max_by_fd = max(2, min(MAX_OPEN_FILES_CAP, fd_soft_limit - FD_RESERVE))
    max_by_memory = max(
        2,
        min(
            MAX_OPEN_FILES_CAP,
            MERGE_RAM_BUDGET_BYTES // MERGE_FILE_BUFFER_BYTES,
        ),
    )
    max_open_files = min(max_by_fd, max_by_memory)

    cpu_count = os.cpu_count() or 1
    auto_workers = max(1, min(MAX_WORKERS_CAP, cpu_count))
    if workers_override is not None:
        worker_count = max(1, min(workers_override, MAX_WORKERS_CAP))
    else:
        worker_count = auto_workers

    return CHUNK_SIZE_BYTES, max_open_files, worker_count


def parse_hextet(token: bytes) -> int:
    """Convert one IPv6 hextet (1..4 hex chars) into an integer."""
    value = 0
    for char in token:
        if char <= 57:  # '9'
            digit = char - 48
        elif char <= 70:  # 'F'
            digit = char - 55
        else:  # 'f'
            digit = char - 87
        value = (value << 4) | digit
    return value


def parse_ipv6_to_int(raw: bytes) -> int:
    """Convert a valid IPv6 string (full or compressed form) to a 128-bit integer."""
    if b"::" not in raw:
        groups = raw.split(b":")
        value = 0
        for group in groups:
            value = (value << 16) | parse_hextet(group)
        return value

    left, right = raw.split(b"::", 1)
    left_groups = left.split(b":") if left else []
    right_groups = right.split(b":") if right else []
    missing = 8 - (len(left_groups) + len(right_groups))

    value = 0
    for group in left_groups:
        value = (value << 16) | parse_hextet(group)
    for _ in range(missing):
        value <<= 16
    for group in right_groups:
        value = (value << 16) | parse_hextet(group)
    return value


def trim_newline(raw_line: bytes) -> bytes:
    """Strip trailing LF/CRLF from a raw input line."""
    if raw_line.endswith(b"\n"):
        raw_line = raw_line[:-1]
    if raw_line.endswith(b"\r"):
        raw_line = raw_line[:-1]
    return raw_line


def write_unique_sorted_run(values: List[int], run_path: str) -> None:
    """Sort one chunk, drop duplicates in chunk, and write as packed u128 values."""
    values.sort()
    with open(run_path, "wb", buffering=RUN_IO_BUFFER_BYTES) as out:
        if not values:
            return
        prev = None
        buffer = bytearray()
        for value in values:
            if value == prev:
                continue
            buffer.extend(value.to_bytes(U128_BYTES, "big"))
            prev = value
            if len(buffer) >= 1024 * 1024:
                out.write(buffer)
                buffer.clear()
        if buffer:
            out.write(buffer)


def process_chunk_to_run(chunk_path: str, run_path: str, run_idx: int) -> Tuple[int, str]:
    """Worker: parse one chunk file, dedupe/sort it and write binary run file."""
    values: List[int] = []
    with open(chunk_path, "rb", buffering=RUN_IO_BUFFER_BYTES) as src:
        for raw_line in src:
            values.append(parse_ipv6_to_int(trim_newline(raw_line)))
    write_unique_sorted_run(values, run_path)
    os.remove(chunk_path)
    return run_idx, run_path


def build_runs_parallel(
    input_path: str,
    run_dir: str,
    chunk_size_bytes: int,
    worker_count: int,
) -> List[str]:
    """Split input into chunk files and process them in parallel workers."""
    run_refs: List[Tuple[int, str]] = []
    pending = set()
    max_pending = max(1, worker_count * 2)
    run_idx = 0
    consumed = 0
    chunk_file = None
    chunk_path: Optional[str] = None

    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        with open(input_path, "rb", buffering=RUN_IO_BUFFER_BYTES) as src:
            for raw_line in src:
                if chunk_file is None:
                    chunk_path = os.path.join(run_dir, f"chunk_{run_idx:06d}.txt")
                    chunk_file = open(chunk_path, "wb", buffering=RUN_IO_BUFFER_BYTES)

                chunk_file.write(raw_line)
                consumed += len(raw_line)

                if consumed >= chunk_size_bytes:
                    chunk_file.close()
                    run_path = os.path.join(run_dir, f"run_{run_idx:06d}.bin")
                    pending.add(pool.submit(process_chunk_to_run, chunk_path, run_path, run_idx))

                    run_idx += 1
                    consumed = 0
                    chunk_file = None
                    chunk_path = None

                if len(pending) >= max_pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        run_refs.append(future.result())

        if chunk_file is not None and chunk_path is not None:
            chunk_file.close()
            run_path = os.path.join(run_dir, f"run_{run_idx:06d}.bin")
            pending.add(pool.submit(process_chunk_to_run, chunk_path, run_path, run_idx))

        for future in as_completed(pending):
            run_refs.append(future.result())

    run_refs.sort(key=lambda pair: pair[0])
    return [path for _, path in run_refs]


def read_u128(stream: BinaryIO) -> Optional[int]:
    """Read one 128-bit big-endian value from binary run stream."""
    raw = stream.read(U128_BYTES)
    if not raw:
        return None
    return int.from_bytes(raw, "big")


def merge_runs_to_file(input_runs: Sequence[str], output_path: str) -> None:
    """Merge sorted run files into one sorted unique run using a min-heap."""
    files = [open(path, "rb", buffering=MERGE_FILE_BUFFER_BYTES) for path in input_runs]
    try:
        heap: List[Tuple[int, int]] = []
        for idx, fobj in enumerate(files):
            value = read_u128(fobj)
            if value is not None:
                heapq.heappush(heap, (value, idx))

        with open(output_path, "wb", buffering=RUN_IO_BUFFER_BYTES) as out:
            prev = None
            buffer = bytearray()
            while heap:
                value, idx = heapq.heappop(heap)
                if value != prev:
                    buffer.extend(value.to_bytes(U128_BYTES, "big"))
                    prev = value
                    if len(buffer) >= 1024 * 1024:
                        out.write(buffer)
                        buffer.clear()

                next_value = read_u128(files[idx])
                if next_value is not None:
                    heapq.heappush(heap, (next_value, idx))

            if buffer:
                out.write(buffer)
    finally:
        for fobj in files:
            fobj.close()


def merge_group_worker(group: Sequence[str], out_path: str, group_idx: int) -> Tuple[int, str]:
    """Worker: merge one group of runs into a new run file."""
    merge_runs_to_file(group, out_path)
    return group_idx, out_path


def reduce_run_count_parallel(
    run_files: List[str],
    run_dir: str,
    max_open_files: int,
    worker_count: int,
) -> List[str]:
    """Merge runs in parallel by groups until one final merge pass is enough."""
    round_idx = 0
    current = run_files

    while len(current) > max_open_files:
        groups: List[List[str]] = []
        for group_start in range(0, len(current), max_open_files):
            groups.append(current[group_start:group_start + max_open_files])

        next_round_refs: List[Tuple[int, str]] = []
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            future_to_group: dict = {}
            for group_idx, group in enumerate(groups):
                out_path = os.path.join(run_dir, f"merge_{round_idx:03d}_{group_idx:06d}.bin")
                future = pool.submit(merge_group_worker, group, out_path, group_idx)
                future_to_group[future] = group

            for future in as_completed(future_to_group):
                next_round_refs.append(future.result())

        for group in groups:
            for old_path in group:
                os.remove(old_path)

        next_round_refs.sort(key=lambda pair: pair[0])
        current = [path for _, path in next_round_refs]
        round_idx += 1

    return current


def count_unique_from_runs(run_files: Sequence[str]) -> int:
    """Count global unique values across sorted runs via k-way heap merge."""
    files = [open(path, "rb", buffering=MERGE_FILE_BUFFER_BYTES) for path in run_files]
    try:
        heap: List[Tuple[int, int]] = []
        for idx, fobj in enumerate(files):
            value = read_u128(fobj)
            if value is not None:
                heapq.heappush(heap, (value, idx))

        count = 0
        prev = None
        while heap:
            value, idx = heapq.heappop(heap)
            if value != prev:
                count += 1
                prev = value

            next_value = read_u128(files[idx])
            if next_value is not None:
                heapq.heappush(heap, (next_value, idx))
        return count
    finally:
        for fobj in files:
            fobj.close()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for input path, temporary files and worker count."""
    parser = argparse.ArgumentParser(
        description=(
            "Parallel external-sort IPv6 unique counter. "
            "Uses multiprocessing for chunk processing and merge rounds."
        )
    )
    parser.add_argument("input_file", help="Path to input text file with one IPv6 per line")
    parser.add_argument(
        "--tmp-dir",
        default=None,
        help="Directory for temporary run files (default: system temporary directory)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Number of worker processes (default: auto, max {MAX_WORKERS_CAP})",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary files after completion",
    )
    return parser.parse_args()


def main() -> int:
    """Run full parallel external-sort pipeline and print unique IPv6 count."""
    args = parse_args()
    if args.workers is not None and args.workers <= 0:
        raise ValueError("--workers must be positive")

    chunk_size_bytes, max_open_files, worker_count = auto_tune_runtime_params(args.workers)
    temp_ctx = None

    if args.keep_temp:
        run_dir = tempfile.mkdtemp(prefix="ipv6_runs_parallel_", dir=args.tmp_dir)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="ipv6_runs_parallel_", dir=args.tmp_dir)
        run_dir = temp_ctx.name

    try:
        run_files = build_runs_parallel(
            args.input_file,
            run_dir,
            chunk_size_bytes,
            worker_count,
        )
        if not run_files:
            print(0)
            return 0

        run_files = reduce_run_count_parallel(
            run_files,
            run_dir,
            max_open_files,
            worker_count,
        )
        result = count_unique_from_runs(run_files)
        print(result)

        if args.keep_temp:
            print(f"Temporary files are stored in: {run_dir}", file=sys.stderr)
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
