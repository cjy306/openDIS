"""Resume a legacy ExaDiS loading checkpoint without losing particle pin IDs."""
from pathlib import Path

import numpy as np


def _frame(path):
    step = int(path.name.split(".")[1])
    with path.open() as f:
        metadata = {}
        for line in f:
            if not line.strip():
                continue
            key, *values = line.split()
            if key == "Nnodes":
                count = int(values[0])
                break
            if key in ("step", "strain"):
                metadata[key] = values[0]
        else:
            raise ValueError(f"Missing node table in {path}")
        if int(metadata["step"]) != step:
            raise ValueError(f"Checkpoint step mismatch: {path}")
        pins = []
        for i in range(count):
            index, x, y, z, constraint = next(f).split()
            if int(index) != i:
                raise ValueError(f"Unexpected node index in {path}")
            if int(constraint) == 7:
                pins.append((float(x), float(y), float(z)))
        key, size = next(line for line in f if line.strip()).split()
        if key != "Nsegs" or sum(1 for line in f if len(line.split()) == 8) != int(size):
            raise ValueError(f"Incomplete segment table in {path}")
    return step, float(metadata["strain"]), np.array(pins).reshape(-1, 3)


def prepare_restart(source, out, initial_nodes):
    # The saved network has constraints but no sphere_id. Only immutable initial
    # FR endpoint pins can be faithfully read back by the legacy restart reader.
    endpoints = initial_nodes[initial_nodes[:, -1] == 7, -4:-1]
    if len(endpoints) != 192:
        raise ValueError("Expected 192 original FR endpoints")
    frames = sorted(source.glob("restart.*.exadis"),
                    key=lambda p: int(p.name.split(".")[1]), reverse=True)
    for path in frames:
        step, strain, pins = _frame(path)
        if strain >= 0.005:
            raise ValueError(f"Loading already reached 0.5%: {path}")
        if step == 0 or strain <= 0 or len(pins) > len(endpoints):
            continue
        if any(not np.any(np.all(np.isclose(endpoints, pin, atol=1e-7, rtol=0), axis=1))
               for pin in pins):
            continue
        break
    else:
        raise RuntimeError(f"No recoverable nonzero loading checkpoint in {source}")
    print(f"Resuming step {step}, total strain {100*strain:.8f}%, from {path}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    # initialize() emits the restored step again; keep the prefix strictly before it.
    with (source/"stress_strain_dens.dat").open() as src, (out/"stress_strain_dens.dat").open("x") as dst:
        for line in src:
            if line.strip() and not line.startswith("#"):
                row_step = int(line.split()[0])
                if row_step >= step:
                    if row_step != step:
                        raise ValueError("Checkpoint step missing from loading history")
                    break
            dst.write(line)
        else:
            raise ValueError("Loading history ends before checkpoint")
    (out/"restart_source.txt").write_text(str(path.resolve())+"\n", encoding="utf-8")
    return str(path.resolve())
