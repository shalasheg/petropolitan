#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import re
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

PHONE_ALIASES = {"телефон", "phone", "тел"}
EMAIL_ALIASES = {"email", "e-mail", "почта", "mail"}
ADDRESS_ALIASES = {"адрес", "address", "addr"}

RUS_ALPHABET = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
LATIN_ALPHABET = "abcdefghijklmnopqrstuvwxyz"

ADDRESS_MARKERS = (
    "д.",
    "дом",
    "кв.",
    "квартира",
    "ул.",
    "улица",
    "пл.",
    "площад",
    "пер.",
    "переул",
    "наб.",
    "набереж",
    "пр.",
    "пр-т",
    "просп",
    "б-р",
    "бул.",
    "ш.",
    "шоссе",
    "корп.",
    "корпус",
    "стр.",
    "строение",
    "г.",
    "город",
    "р-н",
    "район",
)

SHA1_HEX_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def normalize_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_header(value: object) -> str:
    text = normalize_cell(value).lower()
    return " ".join(text.split())


def find_alias_index(row_values: List[str], aliases: set[str]) -> Optional[int]:
    for idx, value in enumerate(row_values):
        if value in aliases:
            return idx
    for idx, value in enumerate(row_values):
        if any(alias in value for alias in aliases):
            return idx
    return None


def detect_columns(raw_df: pd.DataFrame) -> Tuple[int, int, int, int]:
    max_scan = min(30, len(raw_df))
    for row_idx in range(max_scan):
        row_values = [normalize_header(v) for v in raw_df.iloc[row_idx].tolist()]
        phone_idx = find_alias_index(row_values, PHONE_ALIASES)
        email_idx = find_alias_index(row_values, EMAIL_ALIASES)
        address_idx = find_alias_index(row_values, ADDRESS_ALIASES)
        if phone_idx is not None and email_idx is not None and address_idx is not None:
            return row_idx + 1, phone_idx, email_idx, address_idx
    return 0, 0, 1, 2


def extract_encrypted_rows(
    raw_df: pd.DataFrame,
    start_row: int,
    phone_idx: int,
    email_idx: int,
    address_idx: int,
) -> pd.DataFrame:
    records: List[Dict[str, str]] = []
    for row_idx in range(start_row, len(raw_df)):
        row = raw_df.iloc[row_idx]
        phone = normalize_cell(row.iloc[phone_idx]) if phone_idx < len(row) else ""
        email = normalize_cell(row.iloc[email_idx]) if email_idx < len(row) else ""
        address = normalize_cell(row.iloc[address_idx]) if address_idx < len(row) else ""

        if not (phone or email or address):
            continue

        records.append(
            {
                "телефон": phone,
                "email": email,
                "адрес": address,
            }
        )

    return pd.DataFrame(records, columns=["телефон", "email", "адрес"])


def caesar_decode(text: str, shift: int, alphabet: str) -> str:
    if not text:
        return ""
    pos = {ch: idx for idx, ch in enumerate(alphabet)}
    alpha_len = len(alphabet)
    out: List[str] = []

    for ch in text:
        low = ch.lower()
        if low in pos:
            dec = alphabet[(pos[low] - shift) % alpha_len]
            out.append(dec.upper() if ch.isupper() else dec)
        else:
            out.append(ch)

    return "".join(out)


def score_address(decoded_address: str) -> int:
    lowered = decoded_address.lower()
    return sum(lowered.count(marker) for marker in ADDRESS_MARKERS)


def decode_address_with_best_shift(encrypted_address: str) -> Tuple[str, int]:
    best_shift = 0
    best_decoded = encrypted_address
    best_score = -1

    for shift in range(len(RUS_ALPHABET)):
        decoded = caesar_decode(encrypted_address, shift, RUS_ALPHABET)
        score = score_address(decoded)
        if score > best_score:
            best_shift = shift
            best_decoded = decoded
            best_score = score

    return best_decoded, best_shift


def decode_email(encrypted_email: str, shift: int) -> str:
    return caesar_decode(encrypted_email, shift % 26, LATIN_ALPHABET)


def _search_phone_chunk(args: Tuple[List[str], int, int, int, int]) -> Dict[str, str]:
    target_hashes, op_start, op_end, num_start, num_end = args
    target_set = set(target_hashes)
    found: Dict[str, str] = {}
    local_sha1 = hashlib.sha1

    for operator in range(op_start, op_end):
        prefix = f"8{operator:03d}"  # always starts with 89...
        for suffix in range(num_start, num_end):
            phone = f"{prefix}{suffix:07d}"
            digest = local_sha1(phone.encode("utf-8")).hexdigest()
            if digest in target_set and digest not in found:
                found[digest] = phone
                if len(found) == len(target_set):
                    return found

    return found


def _run_phone_tasks_sequential(tasks: List[Tuple[List[str], int, int, int, int]], total_hashes: int) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for idx, task in enumerate(tasks, start=1):
        partial = _search_phone_chunk(task)
        if partial:
            found.update(partial)
        print(f"    chunks done: {idx}/{len(tasks)}, found: {len(found)}/{total_hashes}")
        if len(found) == total_hashes:
            break
    return found


def bruteforce_phone_hashes(
    target_hashes: List[str],
    workers: Optional[int] = None,
    op_start: int = 900,
    op_end: int = 1000,
    num_start: int = 0,
    num_end: int = 10_000_000,
) -> Dict[str, str]:
    unique_hashes: List[str] = []
    seen: set[str] = set()
    for value in target_hashes:
        normalized = normalize_cell(value).lower()
        if SHA1_HEX_RE.fullmatch(normalized) and normalized not in seen:
            seen.add(normalized)
            unique_hashes.append(normalized)

    if not unique_hashes:
        return {}

    if workers is None:
        workers = max(1, cpu_count() - 1)
    workers = max(1, min(workers, op_end - op_start))

    tasks = [(unique_hashes, operator, operator + 1, num_start, num_end) for operator in range(op_start, op_end)]

    found: Dict[str, str] = {}
    started = time.time()
    print(f"[*] Phone brute-force started for {len(unique_hashes)} hash(es)")
    print(f"[*] Search space: operators {op_start}..{op_end - 1}, suffixes {num_start}..{num_end - 1}")
    print(f"[*] Workers: {workers}, tasks: {len(tasks)}")

    try:
        pool = Pool(processes=workers)
    except (OSError, PermissionError):
        print("[!] multiprocessing недоступен, переключаюсь на один процесс")
        found = _run_phone_tasks_sequential(tasks, len(unique_hashes))
    else:
        try:
            for idx, partial in enumerate(pool.imap_unordered(_search_phone_chunk, tasks), start=1):
                if partial:
                    found.update(partial)

                print(f"    chunks done: {idx}/{len(tasks)}, found: {len(found)}/{len(unique_hashes)}")

                if len(found) == len(unique_hashes):
                    pool.terminate()
                    break
            else:
                pool.close()
        finally:
            pool.join()

    elapsed = time.time() - started
    print(f"[*] Phone brute-force finished in {elapsed:.1f}s: {len(found)}/{len(unique_hashes)} found")
    return found


def run_pipeline(
    input_xlsx: Path,
    output_xlsx: Path,
    workers: Optional[int],
    skip_phone: bool,
    op_start: int,
    op_end: int,
    num_start: int,
    num_end: int,
) -> None:
    raw_df = pd.read_excel(input_xlsx, header=None, dtype=str)

    start_row, phone_idx, email_idx, address_idx = detect_columns(raw_df)
    encrypted_df = extract_encrypted_rows(raw_df, start_row, phone_idx, email_idx, address_idx)
    if encrypted_df.empty:
        raise RuntimeError("Не удалось извлечь строки с колонками телефон/email/адрес.")

    address_decoded: List[str] = []
    key_codes: List[int] = []
    for address in encrypted_df["адрес"].tolist():
        decoded_address, shift = decode_address_with_best_shift(normalize_cell(address))
        address_decoded.append(decoded_address)
        key_codes.append(shift)

    encrypted_df["адрес расшифровка"] = address_decoded
    encrypted_df["код шифрования"] = key_codes
    encrypted_df["email расшифровка"] = [
        decode_email(normalize_cell(email), shift)
        for email, shift in zip(encrypted_df["email"].tolist(), key_codes)
    ]

    if skip_phone:
        phone_map: Dict[str, str] = {}
    else:
        phone_map = bruteforce_phone_hashes(
            [normalize_cell(v).lower() for v in encrypted_df["телефон"].tolist()],
            workers=workers,
            op_start=op_start,
            op_end=op_end,
            num_start=num_start,
            num_end=num_end,
        )

    encrypted_df["телефон расшифровка"] = [
        phone_map.get(normalize_cell(v).lower(), "")
        for v in encrypted_df["телефон"].tolist()
    ]

    output_df = encrypted_df[
        [
            "телефон",
            "email",
            "адрес",
            "телефон расшифровка",
            "адрес расшифровка",
            "email расшифровка",
            "код шифрования",
        ]
    ]
    output_df.to_excel(output_xlsx, index=False)
    print(f"[ok] Result XLSX saved: {output_xlsx}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Деобезличивание датасета: "
            "xlsx -> телефон (SHA-1 brute-force 89...), адрес/email (Caesar) -> xlsx."
        )
    )
    parser.add_argument("input_xlsx", nargs="?", default="tmp.xlsx", help="Входной .xlsx файл")
    parser.add_argument(
        "output_xlsx",
        nargs="?",
        default="tmp_out_final.xlsx",
        help="Итоговый .xlsx файл с расшифровкой",
    )
    parser.add_argument("--workers", type=int, default=None, help="Кол-во процессов для phone brute-force")
    parser.add_argument(
        "--skip-phone",
        action="store_true",
        help="Не выполнять brute-force телефонов (для быстрой отладки)",
    )
    parser.add_argument("--op-start", type=int, default=900, help="Начало диапазона operator-кодов (включительно)")
    parser.add_argument("--op-end", type=int, default=1000, help="Конец диапазона operator-кодов (не включая)")
    parser.add_argument("--num-start", type=int, default=0, help="Начало 7-значного суффикса (включительно)")
    parser.add_argument("--num-end", type=int, default=10_000_000, help="Конец 7-значного суффикса (не включая)")
    args = parser.parse_args()

    if args.op_start < 0 or args.op_end > 1000 or args.op_start >= args.op_end:
        parser.error("--op-start/--op-end должны задавать валидный диапазон в пределах 0..1000.")
    if args.num_start < 0 or args.num_end > 10_000_000 or args.num_start >= args.num_end:
        parser.error("--num-start/--num-end должны задавать валидный диапазон в пределах 0..10000000.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers должен быть >= 1.")

    return args


def main() -> None:
    args = parse_args()
    input_xlsx = Path(args.input_xlsx)
    output_xlsx = Path(args.output_xlsx)

    run_pipeline(
        input_xlsx=input_xlsx,
        output_xlsx=output_xlsx,
        workers=args.workers,
        skip_phone=args.skip_phone,
        op_start=args.op_start,
        op_end=args.op_end,
        num_start=args.num_start,
        num_end=args.num_end,
    )


if __name__ == "__main__":
    main()
