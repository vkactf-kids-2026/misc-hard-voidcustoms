import hashlib
import hmac
import struct
from collections import deque
from functools import lru_cache
from itertools import product

from serve import error, reply, run

SIZE = 16
COORDS = tuple(product(range(SIZE), repeat=3))
DIRECTIONS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
    (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, 1, -1),
    (1, -1, 1), (1, -1, -1),
)
EXTRA = ((1, 2, 0), (1, 0, -2), (1, -2, 1), (0, 1, 2))
VOID = 0x7FFF
JIG = (
    (0, 0, 6), (0, 1, 3), (0, 6, 15), (1, 4, 10), (1, 10, 11),
    (1, 13, 6), (2, 14, 11), (2, 15, 3), (3, 8, 7), (4, 1, 0),
    (4, 8, 3), (4, 10, 7), (4, 10, 8), (4, 11, 9), (5, 2, 1),
    (5, 6, 4), (5, 7, 12), (5, 11, 2), (6, 1, 3), (7, 3, 8),
    (7, 4, 4), (7, 12, 9), (7, 13, 13), (8, 7, 6), (8, 15, 14),
    (9, 6, 13), (9, 12, 0), (10, 5, 14), (10, 15, 3), (11, 5, 9),
    (11, 5, 12), (11, 6, 13), (11, 8, 8), (11, 10, 5), (12, 0, 3),
    (13, 6, 5), (14, 0, 8), (14, 8, 13), (14, 12, 4), (15, 0, 9),
    (15, 3, 0),
)


def index(x, y, z):
    return (x * SIZE + y) * SIZE + z


@lru_cache(maxsize=None)
def detector(direction):
    pivot = next(i for i, value in enumerate(direction) if value)
    u, v = (axis for axis in range(3) if axis != pivot)
    keys = [(p[u] - direction[u] * p[pivot], p[v] - direction[v] * p[pivot]) for p in COORDS]
    u_min, u_max = min(k[0] for k in keys), max(k[0] for k in keys)
    v_min, v_max = min(k[1] for k in keys), max(k[1] for k in keys)
    columns, rows = u_max - u_min + 1, v_max - v_min + 1
    cells = [[[] for _ in range(columns)] for _ in range(rows)]
    for index_, (u_key, v_key) in enumerate(keys):
        cells[v_key - v_min][u_key - u_min].append(index_)
    return cells


def measurements(voxels, direction):
    return [[sum(voxels[i] for i in ray) for ray in row] for row in detector(direction)]


def mount(table, angle):
    if angle >= 4:
        table = [row[::-1] for row in table]
    for _ in range(angle % 4):
        table = [list(column) for column in zip(*reversed(table), strict=True)]
    return table


def cargo(rng):
    setting = bytearray(len(COORDS))
    protected = set()
    for section in (0, 1):
        origins = tuple(rng.randint(1, 2) if not section else rng.randint(9, 10) for _ in range(3))
        spans = (7, rng.randint(5, 7), rng.randint(5, 7)) if not section else tuple(
            rng.randint(5, 6) for _ in range(3)
        )
        hatch = (rng.choice((2, 4)), rng.randrange(1, spans[1] - 1), rng.randrange(1, spans[2] - 1))
        for pos in product(*(range(span) for span in spans)):
            x, y, z = (start + p for start, p in zip(origins, pos, strict=True))
            cell = index(x, y, z)
            protected.add(cell)
            exterior = any(p in (0, span - 1) for p, span in zip(pos, spans, strict=True))
            partition = not section and pos[0] in (2, 4) and pos != hatch
            setting[cell] = int(exterior or partition)

    offsets = [rng.randrange(2) for _ in range(3)]
    for origin in product(*(range(shift, SIZE - 1, 2) for shift in offsets)):
        bounds = tuple(product(*(range(base, base + 2) for base in origin)))
        if any(index(*coord) in protected for coord in bounds) or rng.random() >= .61:
            continue
        parity = rng.randrange(2)
        for coord in bounds:
            setting[index(*coord)] = int(sum(coord) % 2 == parity)
    return bytes(setting)


def forced_count(sweeps):
    sums, remaining, membership, rays = [], [], [[] for _ in COORDS], []
    for direction, reading in sweeps:
        for observed, row in zip(reading, detector(direction), strict=True):
            for value, ray in zip(observed, row, strict=True):
                if value is None or not ray:
                    continue
                ray_index = len(rays)
                rays.append(ray)
                sums.append(value)
                remaining.append(len(ray))
                for variable in ray:
                    membership[variable].append(ray_index)
    pending = deque(i for i, (value, count) in enumerate(zip(sums, remaining, strict=True))
                    if value in (0, count))
    unknown = bytearray(b"\x02") * len(COORDS)
    determined = 0
    while pending:
        ray_index = pending.popleft()
        if remaining[ray_index] == 0:
            continue
        bit = int(sums[ray_index] != 0)
        for variable in rays[ray_index]:
            if unknown[variable] != 2:
                continue
            unknown[variable] = bit
            determined += 1
            for neighbor in membership[variable]:
                remaining[neighbor] -= 1
                sums[neighbor] -= bit
                if remaining[neighbor] and sums[neighbor] in (0, remaining[neighbor]):
                    pending.append(neighbor)
    return determined


def sweeps_for(rng, volume):
    options = [*DIRECTIONS[:3], *rng.sample(DIRECTIONS[3:], len(DIRECTIONS) - 3), *EXTRA]
    scans = []
    for direction in options:
        readings = measurements(volume, direction)
        readings = [[None if rng.randrange(100) < 15 else value for value in row] for row in readings]
        scans.append((direction, readings))
        if len(scans) >= 10 and forced_count(scans) == len(COORDS):
            return scans
    return None


@lru_cache(maxsize=None)
def neighbors(cell):
    point = COORDS[cell]
    result = []
    for axis in range(3):
        for step in (-1, 1):
            changed = point[axis] + step
            if 0 <= changed < SIZE:
                result.append(index(*(point[:axis] + (changed,) + point[axis + 1:])))
    return result


def void_report(voxels):
    seen = bytearray(len(COORDS))
    sealed = []
    for first, occupied in enumerate(voxels):
        if occupied or seen[first]:
            continue
        region = [first]
        seen[first] = 1
        outside = False
        for cell in region:
            if len(neighbors(cell)) < 6:
                outside = True
            for candidate in neighbors(cell):
                if not seen[candidate] and not voxels[candidate]:
                    seen[candidate] = 1
                    region.append(candidate)
        if not outside:
            sealed.append((-len(region), first))
    lines = [hashlib.sha256(voxels).hexdigest()]
    for size, first in sorted(sealed)[:3]:
        x, y, z = COORDS[first]
        lines.append(f"{x},{y},{z}|{-size}")
    return "\n".join(lines)


def encoding(sweeps, rng):
    reference = bytearray(len(COORDS))
    for point in JIG:
        reference[index(*point)] = 1
    records = []
    for direction, reading in sweeps:
        angle = rng.randrange(8)
        jig = mount(measurements(reference, direction), angle)
        mounted = mount(reading, angle)
        width = len(jig[0])
        raw = bytearray(rng.randbytes(4) + bytes((width, len(jig))))
        pack_row = struct.Struct(f"<{1 + 2 * width}h")
        for row_index, (jig_row, vox_row) in enumerate(zip(jig, mounted, strict=True)):
            reference_level = rng.randrange(-63, 64)
            if row_index % 2:
                jig_row, vox_row = jig_row[::-1], vox_row[::-1]
            raw.extend(pack_row.pack(reference_level,
                                     *(ref + reference_level for ref in jig_row),
                                     *(val + reference_level if val is not None else VOID for val in vox_row)))
        records.append(bytes(raw))
    rng.shuffle(records)
    return b"VCT2" + bytes((SIZE, len(records))) + b"".join(records)


@lru_cache(maxsize=24)
def shipment(case):
    rng = case.rng()
    for _ in range(24):
        volume = cargo(rng)
        scans = sweeps_for(rng, volume)
        if scans is not None:
            return encoding(scans, rng), void_report(volume)
    scans = [(direction, measurements(volume, direction)) for direction in DIRECTIONS + EXTRA]
    if forced_count(scans) != len(COORDS):
        raise RuntimeError("The archive cannot establish a unique cargo")
    return encoding(scans, rng), void_report(volume)


class VoidCustoms:
    NAME = "VoidCustoms"
    RESOURCE = "cargo"

    def describe(self, case):
        return {"data": f"/cargo/{case.token}/parcel.vct"}

    def read(self, case, name, _headers, _method):
        if name != "parcel.vct":
            return error("Груз не предъявлен.", 404)
        return reply(shipment(case)[0], content_type="application/octet-stream")

    def accept(self, case, answer):
        report = answer.replace("\r\n", "\n").removesuffix("\n")
        return (
            64 < len(report) <= 110 and
            hmac.compare_digest(report, shipment(case)[1])
        )


if __name__ == "__main__":
    run(VoidCustoms())
