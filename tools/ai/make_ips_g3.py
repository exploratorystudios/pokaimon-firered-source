"""Build an IPS patch from a stock ROM to the learned-AI ROM.

    python make_ips_g3.py vanilla.gba pokefirered_ai.gba out.ips

The baseline must be a ROM the recipient can actually produce: a build of
*unmodified* pokefirered sources at the same commit. Diffing against a build
that merely has the policy compiled-out is not equivalent - the weights and the
inference code would be present in both, so the patch would not carry them, and
applying it to a real stock ROM would produce a game that jumps into 24 KB of
whatever happened to be at that address.

IPS format, in full:

    "PATCH"                        5 bytes
    records:
        offset                     3 bytes, big-endian
        size                       2 bytes, big-endian
        data                       `size` bytes
      or, for a run of one repeated byte (RLE):
        offset                     3 bytes
        0x0000                     2 bytes, marks RLE
        run length                 2 bytes, big-endian
        value                      1 byte
    "EOF"                          3 bytes

The format addresses offsets in 3 bytes, so it cannot describe anything past
16 MB - exactly the size of this ROM, so a change in the last bytes would be
unpatchable. That is checked rather than assumed.

A record offset of 0x454F46 would be read as the "EOF" marker by a strict
patcher. The standard workaround is to start that record one byte earlier, and
it is applied here.
"""
import argparse
import hashlib
import os
import sys

EOF_OFFSET = 0x454F46      # "EOF" read as a 3-byte big-endian offset
MAX_OFFSET = 0xFFFFFF      # 16 MB - 1, the format's addressing limit
MAX_CHUNK = 0xFFFF
MIN_RLE = 8                # shorter runs cost more as RLE than as literal


def diff_regions(base, mod, min_gap=6):
    """Byte ranges where the two differ, merging runs separated by < min_gap.

    Merging matters: a patch made of thousands of 1-byte records is far larger
    than one made of a few coalesced ones, because every record costs 5 bytes
    of header.
    """
    if len(mod) < len(base):
        raise SystemExit('the modified ROM is smaller than the base; '
                         'these are not the same build target')
    regions = []
    start = None
    gap = 0
    for i in range(len(mod)):
        b = base[i] if i < len(base) else None
        if b != mod[i]:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                regions.append((start, i - gap + 1))
                start = None
    if start is not None:
        regions.append((start, len(mod)))
    return regions


def emit(mod, regions):
    out = bytearray(b'PATCH')
    literal = rle = 0
    for start, end in regions:
        pos = start
        while pos < end:
            chunk = min(MAX_CHUNK, end - pos)

            # A record cannot begin at the offset that spells "EOF".
            if pos == EOF_OFFSET:
                pos -= 1
                chunk = min(MAX_CHUNK, end - pos)

            if pos > MAX_OFFSET:
                raise SystemExit(
                    f'change at 0x{pos:X} is past the IPS 16 MB addressing '
                    f'limit and cannot be expressed in this format')

            block = mod[pos:pos + chunk]
            # RLE only pays for a long run of one byte.
            if chunk >= MIN_RLE and len(set(block)) == 1:
                out += pos.to_bytes(3, 'big')
                out += (0).to_bytes(2, 'big')
                out += chunk.to_bytes(2, 'big')
                out += bytes([block[0]])
                rle += 1
            else:
                out += pos.to_bytes(3, 'big')
                out += chunk.to_bytes(2, 'big')
                out += block
                literal += 1
            pos += chunk
    out += b'EOF'
    return bytes(out), literal, rle


def apply_ips(base, patch):
    """Apply a patch, so the result can be checked against the real ROM."""
    if patch[:5] != b'PATCH':
        raise ValueError('not an IPS file')
    out = bytearray(base)
    i = 5
    while True:
        if patch[i:i + 3] == b'EOF':
            break
        off = int.from_bytes(patch[i:i + 3], 'big')
        size = int.from_bytes(patch[i + 3:i + 5], 'big')
        i += 5
        if size == 0:
            run = int.from_bytes(patch[i:i + 2], 'big')
            val = patch[i + 2]
            i += 3
            if off + run > len(out):
                out.extend(b'\0' * (off + run - len(out)))
            out[off:off + run] = bytes([val]) * run
        else:
            if off + size > len(out):
                out.extend(b'\0' * (off + size - len(out)))
            out[off:off + size] = patch[i:i + size]
            i += size
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base', help='stock ROM built from unmodified sources')
    ap.add_argument('modified', help='the ROM with the learned AI')
    ap.add_argument('out', help='IPS file to write')
    a = ap.parse_args()

    base = open(a.base, 'rb').read()
    mod = open(a.modified, 'rb').read()
    print(f'base     {len(base):,} bytes  md5 {hashlib.md5(base).hexdigest()}')
    print(f'modified {len(mod):,} bytes  md5 {hashlib.md5(mod).hexdigest()}')
    if base == mod:
        raise SystemExit('the two ROMs are identical - nothing to patch. '
                         'Did the baseline build actually rebuild?')

    regions = diff_regions(base, mod)
    changed = sum(e - s for s, e in regions)
    patch, literal, rle = emit(mod, regions)
    with open(a.out, 'wb') as fh:
        fh.write(patch)

    print(f'{len(regions):,} changed regions, {changed:,} bytes '
          f'({100*changed/len(mod):.3f}% of the ROM)')
    print(f'{literal:,} literal records, {rle:,} RLE records')
    print(f'wrote {a.out}: {len(patch):,} bytes')

    # Apply it back and confirm byte equality. A patch that has never been
    # applied is a guess.
    rebuilt = apply_ips(base, patch)
    if rebuilt == mod:
        print('verified: applying the patch to the base reproduces the '
              'modified ROM exactly')
    else:
        n = sum(1 for x, y in zip(rebuilt, mod) if x != y)
        raise SystemExit(f'VERIFICATION FAILED: {n:,} bytes differ after '
                         f'applying the patch')
    print(f'patch md5 {hashlib.md5(patch).hexdigest()}')


if __name__ == '__main__':
    main()
