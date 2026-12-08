"""Build a ground-truth oversplit dataset for testing the SLAy integration.

Run with the SLAy environment's interpreter (it needs SpikeInterface)::

    <slay-env>/python tools/slay_synthetic.py --out <folder> [--duration 180]

It writes, inside ``--out``:

* ``synthetic_g0_t0.imec0.ap.bin`` + ``.ap.meta``: an int16 recording (SpikeGLX
  style, 0.195 uV/bit) simulated by ``generate_ground_truth_recording``;
* ``ks/``: a minimal phy/Kilosort folder (``spike_times.npy``,
  ``spike_clusters.npy``, ``spike_templates.npy``, ``templates.npy``,
  ``params.py``, ``channel_map.npy``, ``channel_positions.npy``, identity
  ``whitening_mat(_inv).npy``, ``cluster_group.tsv``) in which some units are deliberately oversplit;
* ``ground_truth.json``: which cluster ids are fragments of the same neuron.

Two kinds of artificial oversplit are made, mirroring Kilosort failure modes:

* ``random``: each spike of the unit goes to one of two ids at random
  (the classic duplicate-template split; the CCG shows a refractory dip);
* ``temporal``: spikes after a cut at 40-60 % of the session go to the second
  id (a drift-like split with no temporal overlap).

Nothing about the split is visible in the binary itself, so SLAy has to find
the fragments from waveforms and correlograms alone, exactly as on real data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Parameters (edit here or override on the command line)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "duration": 180.0,  # seconds of recording
    "fs": 30000.0,  # Hz, Neuropixels AP band
    "num_channels": 48,  # contacts, 2 columns
    "num_units": 24,  # ground-truth neurons
    "firing_rate": 10.0,  # Hz per neuron
    "noise_uv": 6.0,  # background noise (uV)
    "n_random_splits": 3,  # neurons split at random
    "n_temporal_splits": 2,  # neurons split in time (drift-like)
    "uv_per_bit": 0.195,  # int16 scaling written to the binary
    "seed": 7,
}


def write_meta(
    path: Path,
    n_channels: int,
    fs: float,
    uv_per_bit: float,
    n_samples: int,
    locations: np.ndarray | None = None,
) -> None:
    """Write a SpikeGLX-like .meta whose gain fields reproduce ``uv_per_bit``.

    Besides the gain it carries the channel counts (``snsApLfSy``, no sync
    channel) and the probe geometry (``~snsGeomMap`` from ``locations``), which
    the pipeline's ecephys input builder reads for every queued recording.
    """
    vmax, imax = 0.6, 512
    gain = 2 * vmax * 1e6 / (2 * imax * uv_per_bit)
    if locations is None:
        locations = np.stack([np.zeros(n_channels), np.arange(n_channels) * 20.0], axis=1)
    geom = "(NP1000,1,0,70)" + "".join(
        f"(0:{int(round(x))}:{int(round(z))}:1)" for x, z in np.asarray(locations, dtype=float)[:, :2]
    )
    lines = {
        "imSampRate": f"{fs:g}",
        "nSavedChans": str(n_channels),
        "imAiRangeMax": f"{vmax:g}",
        "imAiRangeMin": f"{-vmax:g}",
        "imMaxInt": str(imax),
        "imChan0apGain": f"{gain:.6f}",
        "fileSizeBytes": str(n_samples * n_channels * 2),
        "fileTimeSecs": f"{n_samples / fs:.6f}",
        "typeThis": "imec",
        "imDatPrb_type": "0",
        "snsApLfSy": f"{n_channels},0,0",
        "snsSaveChanSubset": "all",
        "~snsGeomMap": geom,
    }
    path.write_text("".join(f"{k}={v}\n" for k, v in lines.items()), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import spikeinterface.core as sc

    out = args.out.resolve()
    ks = out / "ks"
    ks.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1) Simulate the recording (uV, float32) and its ground-truth sorting.
    recording, sorting = sc.generate_ground_truth_recording(
        durations=[args.duration],
        sampling_frequency=args.fs,
        num_channels=args.num_channels,
        num_units=args.num_units,
        generate_probe_kwargs={
            "num_columns": 2,
            "xpitch": 32,
            "ypitch": 20,
            "contact_shapes": "square",
            "contact_shape_params": {"width": 12},
        },
        generate_sorting_kwargs={"firing_rates": args.firing_rate, "refractory_period_ms": 4.0},
        noise_kwargs={"noise_levels": args.noise_uv, "strategy": "on_the_fly"},
        seed=args.seed,
    )
    n_samples = recording.get_num_samples()
    n_channels = recording.get_num_channels()

    # 2) Write it as an int16 SpikeGLX-style binary (chunked, low memory).
    bin_path = out / "synthetic_g0_t0.imec0.ap.bin"
    chunk = int(args.fs * 10)
    with bin_path.open("wb") as handle:
        for start in range(0, n_samples, chunk):
            traces = recording.get_traces(start_frame=start, end_frame=min(n_samples, start + chunk))
            np.clip(np.round(traces / args.uv_per_bit), -32768, 32767).astype(np.int16).tofile(handle)
    write_meta(
        out / "synthetic_g0_t0.imec0.ap.meta", n_channels, args.fs, args.uv_per_bit, n_samples,
        locations=recording.get_channel_locations(),
    )

    # 3) Ground-truth spike vector, then oversplit some neurons.
    vector = sorting.to_spike_vector()
    times = vector["sample_index"].astype(np.uint64)
    labels = np.asarray(sorting.unit_ids)[vector["unit_index"]].astype(np.int64)
    clusters = labels.copy()
    unit_ids = [int(u) for u in sorting.unit_ids]
    to_split = rng.choice(unit_ids, size=args.n_random_splits + args.n_temporal_splits, replace=False)
    next_id = max(unit_ids) + 1
    splits = []
    for k, unit in enumerate(to_split.tolist()):
        mask = np.flatnonzero(labels == unit)
        kind = "random" if k < args.n_random_splits else "temporal"
        if kind == "random":
            second = mask[rng.random(mask.size) < 0.5]
        else:
            # Drift-like split: everything after a cut between 40 % and 60 % of
            # the session becomes a second unit (no temporal overlap at all).
            cut = rng.uniform(0.4, 0.6) * n_samples
            second = mask[times[mask] >= cut]
        clusters[second] = next_id
        splits.append({"neuron": int(unit), "fragments": [int(unit), int(next_id)], "kind": kind})
        next_id += 1

    # 4) Minimal phy/Kilosort folder.
    np.save(ks / "spike_times.npy", times)
    np.save(ks / "spike_clusters.npy", clusters.astype(np.int32))
    np.save(ks / "spike_templates.npy", clusters.astype(np.int32))
    np.save(ks / "templates.npy", np.zeros((next_id, 1, 1), dtype=np.float32))
    np.save(ks / "amplitudes.npy", np.ones(times.size, dtype=np.float32))
    np.save(ks / "channel_map.npy", np.arange(n_channels, dtype=np.int32))
    np.save(ks / "channel_positions.npy", recording.get_channel_locations().astype(np.float32))
    # Identity whitening: the data were never whitened. Real Kilosort folders
    # always carry these two files, and phy / the folder resolver expect them.
    np.save(ks / "whitening_mat.npy", np.eye(n_channels, dtype=np.float32))
    np.save(ks / "whitening_mat_inv.npy", np.eye(n_channels, dtype=np.float32))
    (ks / "params.py").write_text(
        f"dat_path = r'{bin_path.as_posix()}'\n"
        f"n_channels_dat = {n_channels}\n"
        "dtype = 'int16'\n"
        "offset = 0\n"
        f"sample_rate = {args.fs:.1f}\n"
        "hp_filtered = False\n",
        encoding="utf-8",
    )
    ids = sorted(set(clusters.tolist()))
    (ks / "cluster_group.tsv").write_text(
        "cluster_id\tgroup\n" + "".join(f"{cid}\tgood\n" for cid in ids), encoding="utf-8"
    )
    truth = {
        "duration_s": args.duration,
        "n_neurons": len(unit_ids),
        "n_clusters": len(ids),
        "splits": splits,
        "params": {k: getattr(args, k) for k in DEFAULTS},
    }
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "ks_folder": str(ks), "n_clusters": len(ids), "splits": splits}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
