"""Generate small non-square astrogwb HDF5 fixtures for the Julia interop tests.

Run from the GWBackground.jl repo root with the astrogwb environment, passing any
real astrogwb background file whose configuration is reused::

    uv run --frozen --extra io --project <astrogwb-package> python scripts/generate_astrogwb_fixtures.py \\
        <background.h5> GWBackground/test/fixtures

The source file must be a background written by the astrogwb ``BackgroundDraw`` writer
(its configuration is reused); it is read before any output is written.

Writes ``astrogwb_background.h5`` (3 pairs, 5 frequencies in two uniform bands of
different widths, 4 segments) in GWBackground.jl format version 3 and
``astrogwb_catalog.h5`` (6 frequencies, 4 sources). Every entry is distinct so a
transposed read cannot pass by symmetry. Version 3 adds the ``pair_a``, ``pair_b`` and
``band_lengths`` datasets to the astrogwb layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from astrogwb.background.importance.catalog import ReferenceCatalog
from astrogwb.background.simulation.result import BackgroundDraw
from pydantic import BaseModel


class _CatalogMetadata(BaseModel):
    note: str = "GWBackground.jl interop fixture"


def main(source: Path, directory: Path) -> None:
    """Write both fixtures under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    _, config = BackgroundDraw.read(source)
    pairs, frequencies = 3, 5
    pair_names = [("H1", "L1"), ("H1", "V1"), ("L1", "V1")]
    band_lengths = [3, 2]
    spectral_density = (
        1.0e-3 * (np.arange(pairs)[:, None] + 1) + 1.0e-5 * (np.arange(frequencies)[None, :] + 1)
    )
    BackgroundDraw(
        frequencies=np.array([10.0, 20.0, 30.0, 60.0, 80.0]),
        pair_spectral_density=spectral_density,
        segment_counts=np.array([3, 1, 4, 1], dtype=np.int64),
    ).write(directory / "astrogwb_background.h5", config)
    _upgrade_to_v3(directory / "astrogwb_background.h5", pair_names, band_lengths)

    nfreq, nsource = 6, 4
    intensity = 1.0e-40 * (np.arange(nfreq)[:, None] + 1 + 0.1 * (np.arange(nsource)[None, :] + 1))
    ReferenceCatalog(
        frequencies=np.geomspace(2.0, 64.0, nfreq),
        intensity=intensity,
        intrinsic={
            "source_frame_mass_1": np.array([30.0, 36.0, 12.0, 45.0]),
            "source_frame_mass_2": np.array([20.0, 29.0, 10.0, 31.0]),
        },
        proposal_log_prob=np.zeros(nsource),
        reference_redshift=0.0001,
        reference_distance=0.44312071420042826,
    ).write(directory / "astrogwb_catalog.h5", _CatalogMetadata())
    _drop_attribute(directory / "astrogwb_catalog.h5", "host")


def _upgrade_to_v3(
    path: Path, pair_names: list[tuple[str, str]], band_lengths: list[int]
) -> None:
    """Add the version 3 pair labels and band lengths and set ``format_version`` to 3."""
    with h5py.File(path, "r+") as file:
        n_pairs = file["pair_spectral_density"].shape[0]
        n_frequencies = file["frequencies"].shape[0]
        if len(pair_names) != n_pairs or sum(band_lengths) != n_frequencies:
            raise ValueError("pair labels and band lengths must match the stored arrays")
        text = h5py.string_dtype(encoding="utf-8")
        file.create_dataset("pair_a", data=[a for a, _ in pair_names], dtype=text)
        file.create_dataset("pair_b", data=[b for _, b in pair_names], dtype=text)
        file.create_dataset("band_lengths", data=np.array(band_lengths, dtype=np.int64))
        file.attrs["format_version"] = np.int64(3)


def _drop_attribute(path: Path, name: str) -> None:
    """Rewrite ``path`` without root attribute ``name`` so its bytes leave the file."""
    staging = path.with_suffix(".tmp")
    with h5py.File(path, "r") as source, h5py.File(staging, "w") as target:
        for key, value in source.attrs.items():
            if key != name:
                target.attrs[key] = value
        for key in source:
            source.copy(key, target)
    staging.replace(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
