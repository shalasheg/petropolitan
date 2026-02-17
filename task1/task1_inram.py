import argparse


def parse_hextet(token: bytes) -> int:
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
    if raw_line.endswith(b"\n"):
        raw_line = raw_line[:-1]
    if raw_line.endswith(b"\r"):
        raw_line = raw_line[:-1]
    return raw_line


def count_unique(input_file: str) -> int:
    seen = set()
    with open(input_file, "rb") as src:
        for raw_line in src:
            seen.add(parse_ipv6_to_int(trim_newline(raw_line)))
    return len(seen)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simplified in-RAM unique IPv6 counter (no external sorting)."
    )
    parser.add_argument("input_file", help="Path to input text file with one IPv6 per line")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(count_unique(args.input_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
