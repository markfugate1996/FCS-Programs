"""
fcs_reader.py
=============
Reader for binary FCS (Fluorescence Correlation Spectroscopy) data files
as produced by ISS VistaVision / Alba FCS and similar confocal microscopy
acquisition software.

Data format
-----------
The binary .fcs file stores individual photon arrival records in
Time-Tagged Time-Resolved (TTTR) T3 mode.  Each photon has two
time coordinates:

  macrotime  — which laser clock cycle the photon arrived in,
               as an absolute count of cycles since t=0
  microtime  — which of 4096 bins within that cycle it arrived in
               (enables ~12 ps lifetime resolution via TCSPC)

Macrotimes are stored as the difference between each photon's macrotime
and the previous photon's macrotime on the same channel.  Cumulative-
summing these differences recovers the absolute macrotimes.  Microtimes
are stored as absolute bin indices.  The four blocks are:

    [Ch0 macrotime differences]  [Ch1 macrotime differences]
    [Ch0 microtimes]             [Ch1 microtimes]

Each block is preceded by a 2-word preamble: a length marker giving the
block size in bytes (= 4 x photon count) followed by one zero pad word.
The length marker locates each block deterministically, independent of
count rate.

Single-channel files
--------------------
An acquisition with only one detector enabled writes only TWO blocks —
that channel's macrotimes followed by its microtimes — and its metadata
lists only the one channel under [Detection Channels].  The reader detects
this from the block structure and reports it as ``FCSData.channels``,
which is ``(1, 2)``, ``(1,)`` or ``(2,)``.  Arrays belonging to a channel
that was not recorded are empty rather than absent, so attribute access
still works; gate channel-dependent features on ``has_ch1`` / ``has_ch2``
or :func:`require_channels`.

A DEAD channel is a different thing from an ABSENT one and is read
differently: a dual-channel acquisition in which one detector saw no
photons still writes all four blocks, one of them empty, and is reported
as ``channels == (1, 2)`` with zero photons on that channel.  The reader
does not downgrade it to single-channel — whether a silent detector means
a broken PMT or an empty sample is the user's judgement, not the parser's.

Well-scanning (multi-well) files
--------------------------------
The instrument's well-scanning function visits several wells in one run and
writes them all into ONE file.  Such a file has a single binary header and a
single ASCII metadata trailer, exactly like a one-well file; what differs is
the payload, which holds 2 blocks per well per channel instead of 2.

The blocks are NOT laid out as whole wells one after another.  They are
grouped by data KIND across the entire run — every macrotime block first,
then every microtime block — and within each group the order is well-major,
channel-minor::

    macro w0ch1, macro w0ch2, macro w1ch1, macro w1ch2, ... ,
    micro w0ch1, micro w0ch2, micro w1ch1, micro w1ch2, ...

which is just the single-well layout [macro Ch0, macro Ch1, micro Ch0,
micro Ch1] with W wells substituted for one.  Each well's macrotimes restart
from zero, so a well is self-contained: ``read_fcs_multi`` hands back one
ordinary :class:`FCSData` per well and everything downstream treats it as it
would a single-well file.

Getting the ordering wrong here is silent rather than loud, which is why
:func:`_group_wells` checks it instead of assuming it: reading the groups
channel-major would pair one well's Ch1 with a different well's Ch2 and
destroy every cross-correlation while leaving both autocorrelations intact.
Two invariants are verified per file — each well's macrotime and microtime
blocks must agree on photon count, and every block in the microtime group
must be bounded by the 4096 TCSPC bins.

A well has no file of its own on disk, so it is named for one: the well index
is appended to the real file's stem (``plate.fcs`` well 3 -> ``plate_3.fcs``)
while the directory is left alone, because the suite takes export and figure
names from ``filepath.stem`` and writes output to ``filepath.parent``.  The
real path stays on :attr:`FCSData.source_path`.

Binary layout
-------------
Offset              Content
------------------  ----------------------------------------------------------
0x000–0x3FF         Binary header (1024 bytes)
                    -- dual-channel payload (single-channel omits the Ch1
                       blocks entirely; see "Single-channel files" above) --
0x400               uint32: 4*n0  (byte length of Ch0 macro block)
0x404               uint32: 0 (padding)
0x408               uint32[n0]: Ch0 macrotime differences (laser clock cycles)
...                 uint32: 4*n1  (byte length of Ch1 macro block)
...                 uint32: 0 (padding)
...                 uint32[n1]: Ch1 macrotime differences
...                 uint32: 4*n0  (byte length of Ch0 micro block)
...                 uint32: 0 (padding)
...                 uint32[n0]: Ch0 microtimes (0–4095)
...                 uint32: 4*n1  (byte length of Ch1 micro block)
...                 uint32: 0 (padding)
...                 uint32[n1]: Ch1 microtimes (0–4095)
...                 footer + UTF-8 metadata block

Key header fields
-----------------
0x50  float64   Nominal laser clock frequency in Hz (~20 MHz).
                MacroTime period = 1 / clock_hz.
                The binary stores a rounded value; pass the precise clock
                from the plain-text export for accurate lifetime/diffusion
                measurements (~1% correction).

Usage
-----
    from fcs_reader import read_fcs

    d = read_fcs("experiment.fcs")
    print(d)                               # formatted summary

    # Photon arrival times (macrotime, seconds)
    d.ch0_times_s                          # absolute arrival times, Ch0
    d.ch1_times_s                          # absolute arrival times, Ch1

    # Microtimes (TCSPC, 0-4095 bins within each laser period)
    d.ch0_micro                            # shape (n0,), uint32
    d.ch1_micro                            # shape (n1,), uint32

    # Convert microtime bins to nanoseconds
    laser_period_ns = 1e9 / d.params["clock_hz"]
    d.ch0_micro * laser_period_ns / 4096   # Ch0 arrival time within cycle (ns)

    # Binned intensity trace
    t, I0, I1 = d.bin_intensity(bin_width_s=1e-3)

    # pandas DataFrame of binned intensity
    df = d.to_dataframe(bin_width_s=1e-3)

    # Supply accurate clock from text export header
    d2 = read_fcs("experiment.fcs", clock_hz=20_194_704.968582)
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False


# ── File layout constants ────────────────────────────────────────────────────

_HEADER_SIZE       = 0x0400      # 1024 bytes
_DATA_START        = _HEADER_SIZE
_HDR_CLOCK_OFF     = 0x50       # float64: nominal (rounded) laser clock frequency in Hz
_HDR_TRUE_CLOCK_OFF = 0x22       # float64: true measured laser clock frequency in Hz (unaligned)

# Channel index mapping: the binary file uses 0-based indexing (ch0, ch1).
# All public-facing attributes use 1-based naming (ch1, ch2) to match
# the instrument labelling.
# NOTE: Blocks are NOT delimited by magnitude sentinels.  Each block carries
# an explicit length prefix (4 * photon_count bytes); see _extract_four_blocks.
# The old _MARKER_THRESHOLD heuristic is removed because real macrotime
# differences exceed any fixed threshold at low count rates.
_MICROTIME_BINS    = 4096       # fixed by instrument (MicroTime Resolution)
# Safety stop for the unbounded block scan a well-scanning file needs.  A
# 384-well dual-channel run is 1536 blocks; the cap exists only so that a
# corrupt file cannot be walked indefinitely, not as a real plate limit.
_MAX_SCAN_BLOCKS   = 4096


# ── Result container ─────────────────────────────────────────────────────────

@dataclass
class FCSData:
    """
    Container returned by :func:`read_fcs`.

    Attributes
    ----------
    filepath : Path
    params : dict
        Experimental parameters.  Keys include ``clock_hz``, ``timestamp``,
        ``objective_mag``, ``excitation_laser``, ``excitation_dichroic``,
        ``emission_dichroic``, ``channel_ch1``, ``channel_ch2``.
        ``clock_hz`` may be overwritten with a more accurate value.
    ch1_deltas : np.ndarray (uint32)
        Inter-photon macrotime differences for Ch1, in laser clock cycles.
    ch2_deltas : np.ndarray (uint32)
        Inter-photon macrotime differences for Ch2, in laser clock cycles.
    ch1_micro : np.ndarray (uint32)
        TCSPC microtime bin for each Ch1 photon (0 – 4095).
    ch2_micro : np.ndarray (uint32)
        TCSPC microtime bin for each Ch2 photon (0 – 4095).
    channels : tuple of int
        Which detector channels the file actually RECORDED: ``(1, 2)`` for a
        normal dual-channel acquisition, ``(1,)`` or ``(2,)`` for a
        single-channel one.  Defaults to ``(1, 2)`` so existing construction
        sites and pickled/cached objects keep working unchanged.

        This describes the FILE LAYOUT, not the photon yield.  A dual-channel
        acquisition in which one detector saw nothing still reports
        ``channels == (1, 2)`` with an empty array for that channel — a dead
        PMT is the user's call to make, not the reader's, and it is a
        different situation from a channel that was never recorded at all.
        Arrays for a channel that is absent from *channels* are empty, so
        attribute access never fails; use :attr:`has_ch1` / :attr:`has_ch2`
        (or :func:`require_channels`) to gate features rather than testing
        array length, which cannot tell "absent" from "dead".
    well_index : int or None
        Which well of a well-scanning file this dataset came from,
        numbered from 1, or None for an ordinary single-well file.
    well_count : int
        How many wells the source file held; 1 for an ordinary file.
        ``well_count > 1`` is the test for "this is one well of a plate
        run", since *well_index* alone cannot say how many there were.
    source_path : Path or None
        The real file on disk.  For a well of a multi-well file this is
        NOT :attr:`filepath`, which carries a per-well name that exists
        only in the workspace; use *source_path* when the actual file is
        meant and *filepath* for naming output.
    """
    filepath   : Path
    params     : dict
    ch1_deltas : np.ndarray
    ch2_deltas : np.ndarray
    ch1_micro  : np.ndarray
    ch2_micro  : np.ndarray
    channels   : Tuple[int, ...] = (1, 2)
    well_index : Optional[int] = None
    well_count : int = 1
    source_path: Optional[Path] = None

    # ── Channel availability ─────────────────────────────────────────────────

    @property
    def n_channels(self) -> int:
        """Number of detector channels recorded in the file (1 or 2)."""
        return len(self.channels)

    @property
    def has_ch1(self) -> bool:
        """True when Ch1 was recorded (regardless of how many photons it saw)."""
        return 1 in self.channels

    @property
    def has_ch2(self) -> bool:
        """True when Ch2 was recorded (regardless of how many photons it saw)."""
        return 2 in self.channels

    @property
    def is_single_channel(self) -> bool:
        """True when only one detector channel was recorded."""
        return len(self.channels) == 1

    @property
    def channel_summary(self) -> str:
        """Human-readable channel list, e.g. ``'Ch1 + Ch2'`` or ``'Ch1 only'``."""
        if len(self.channels) == 1:
            return f"Ch{self.channels[0]} only"
        return " + ".join(f"Ch{c}" for c in self.channels)

    def deltas(self, channel: int) -> np.ndarray:
        """Macrotime deltas for *channel* (1 or 2), channel-agnostically."""
        return self.ch1_deltas if channel == 1 else self.ch2_deltas

    def micro(self, channel: int) -> np.ndarray:
        """Microtimes for *channel* (1 or 2), channel-agnostically."""
        return self.ch1_micro if channel == 1 else self.ch2_micro

    def times_s(self, channel: int) -> np.ndarray:
        """Absolute arrival times (s) for *channel* (1 or 2), channel-agnostically."""
        return self.ch1_times_s if channel == 1 else self.ch2_times_s

    def count_rate_hz(self, channel: int) -> float:
        """Mean count rate (Hz) for *channel* (1 or 2), channel-agnostically."""
        return self.count_rate_ch1_hz if channel == 1 else self.count_rate_ch2_hz

    # ── Timing ───────────────────────────────────────────────────────────────

    @property
    def macrotime_period_s(self) -> float:
        """Duration of one laser clock tick in seconds (= 1 / clock_hz)."""
        return 1.0 / float(self.params["clock_hz"])

    @property
    def laser_period_ns(self) -> float:
        """Duration of one laser clock cycle in nanoseconds."""
        return 1e9 / float(self.params["clock_hz"])

    @property
    def microtime_resolution_ns(self) -> float:
        """Width of one TCSPC microtime bin in nanoseconds."""
        return self.laser_period_ns / _MICROTIME_BINS

    @property
    def ch1_times_s(self) -> np.ndarray:
        """Absolute photon arrival times for Ch1, in seconds from t=0."""
        return np.cumsum(self.ch1_deltas.astype(np.float64)) * self.macrotime_period_s

    @property
    def ch2_times_s(self) -> np.ndarray:
        """Absolute photon arrival times for Ch2, in seconds from t=0."""
        return np.cumsum(self.ch2_deltas.astype(np.float64)) * self.macrotime_period_s

    @property
    def ch1_micro_ns(self) -> np.ndarray:
        """Ch1 microtime in nanoseconds (arrival time within laser cycle)."""
        return self.ch1_micro.astype(np.float64) * self.microtime_resolution_ns

    @property
    def ch2_micro_ns(self) -> np.ndarray:
        """Ch2 microtime in nanoseconds (arrival time within laser cycle)."""
        return self.ch2_micro.astype(np.float64) * self.microtime_resolution_ns

    @property
    def duration_s(self) -> float:
        """Total measurement duration in seconds."""
        t0 = float(self.ch1_deltas.sum()) * self.macrotime_period_s
        t1 = float(self.ch2_deltas.sum()) * self.macrotime_period_s
        return max(t0, t1)

    @property
    def count_rate_ch1_hz(self) -> float:
        """Mean count rate on Ch1 in Hz."""
        d = self.duration_s
        return len(self.ch1_deltas) / d if d else float("nan")

    @property
    def count_rate_ch2_hz(self) -> float:
        """Mean count rate on Ch2 in Hz."""
        d = self.duration_s
        return len(self.ch2_deltas) / d if d else float("nan")

    # ── Analysis helpers ─────────────────────────────────────────────────────

    def bin_intensity(
        self,
        bin_width_s: float = 1e-3,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Bin photon arrivals into a regular intensity time trace.

        Parameters
        ----------
        bin_width_s : float
            Width of each time bin in seconds (default: 1 ms).

        Returns
        -------
        time_s : np.ndarray (float64)
            Left edge of each bin in seconds.
        I0 : np.ndarray (uint32)
            Photon counts per bin, channel 1.
        I2 : np.ndarray (uint32)
            Photon counts per bin, channel 2.
        """
        t0 = self.ch1_times_s
        t1 = self.ch2_times_s
        duration = max(t0[-1] if len(t0) else 0.0,
                       t1[-1] if len(t1) else 0.0)
        n_bins = int(np.ceil(duration / bin_width_s))
        edges  = np.arange(n_bins + 1) * bin_width_s
        I1, _ = np.histogram(t0, bins=edges)
        I2, _ = np.histogram(t1, bins=edges)
        return edges[:-1], I1.astype(np.uint32), I2.astype(np.uint32)

    def lifetime_histogram(
        self,
        channel: int = 1,
        n_bins: int = _MICROTIME_BINS,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build a TCSPC lifetime decay histogram from the microtime data.

        Parameters
        ----------
        channel : int
            1 or 2.  Defaults to 1.
        n_bins : int
            Number of histogram bins (default: 4096, one per microtime bin).

        Returns
        -------
        bin_times_ns : np.ndarray (float64)
            Left edge of each bin in nanoseconds (within one laser period).
        counts : np.ndarray (uint32)
            Photon counts per bin.
        """
        # The default used to be 0, which fell through to Ch2 because the
        # selection was written as "Ch1 if channel == 1 else Ch2" -- so a
        # bare lifetime_histogram() silently returned the WRONG channel and
        # contradicted this docstring.  Every call site in the suite passes
        # channel= explicitly, so correcting the default is safe, and an
        # out-of-range channel is now an error rather than a silent Ch2.
        if channel not in (1, 2):
            raise ValueError(
                f"channel must be 1 or 2, got {channel!r}."
            )
        if channel not in self.channels:
            raise ValueError(
                f"{self.filepath.name} recorded {self.channel_summary}; "
                f"there are no Ch{channel} microtimes to histogram."
            )
        micro = self.ch1_micro if channel == 1 else self.ch2_micro
        counts, edges = np.histogram(micro, bins=n_bins,
                                     range=(0, _MICROTIME_BINS))
        bin_times_ns = edges[:-1] * self.microtime_resolution_ns
        return bin_times_ns, counts.astype(np.uint32)

    def to_dataframe(self, bin_width_s: float = 1e-3):
        """
        Return a :class:`pandas.DataFrame` of binned intensity with columns
        ``time_s``, ``ch0``, ``ch1``.
        """
        if not _PANDAS_AVAILABLE:
            raise ImportError(
                "pandas is required for to_dataframe().  "
                "Install with:  pip install pandas"
            )
        t, I1, I2 = self.bin_intensity(bin_width_s)
        return pd.DataFrame({"time_s": t, "ch1": I1, "ch2": I2})

    # ── Display ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        clk = self.params.get("clock_hz", float("nan"))
        lines = [
            f"FCSData — {self.filepath.name}" + (
                f"   (well {self.well_index} of {self.well_count}"
                f" in {self.source_path.name})"
                if self.well_count > 1 and self.source_path is not None
                else ""),
            "─" * 52,
            "[ Measurement ]",
            f"  Timestamp              : {self.params.get('timestamp', 'unknown')}",
            f"  Duration               : {self.duration_s:.3f} s  ({self.duration_s/60:.3f} min)",
            f"  Clock frequency        : {clk/1e6:.6f} MHz",
            f"  Laser period           : {self.laser_period_ns:.4f} ns",
            f"  Microtime bin width    : {self.microtime_resolution_ns*1000:.4f} ps",
            f"  Channels recorded      : {self.channel_summary}",
            "",
            "[ Photon Statistics ]",
        ]
        # Only list channels the file actually recorded.  Printing "Ch2
        # photons: 0" for a single-channel file would be indistinguishable
        # from a dead detector, which is exactly the distinction this reader
        # now preserves.
        for ch in self.channels:
            lines.append(f"  Ch{ch} photons            : {len(self.deltas(ch)):,}")
        for ch in self.channels:
            lines.append(f"  Ch{ch} count rate         : {self.count_rate_hz(ch)/1e3:.2f} kHz")
        if self.params.get("_channel_note"):
            lines.append(f"  Note                   : {self.params['_channel_note']}")
        lines += [
            "",
            "[ Instrument ]",
        ]
        for key in ("objective_mag", "excitation_laser",
                    "excitation_dichroic", "emission_dichroic"):
            val = self.params.get(key)
            if val:
                lines.append(f"  {key.replace('_',' ').title():<26}: {val}")
        for ch_num in self.channels:
            ch_info = self.params.get(f"channel_ch{ch_num}", {})
            if ch_info:
                lines.append(f"  Ch{ch_num}                        :")
                for k, v in ch_info.items():
                    lines.append(f"    {k:<26}: {v}")
        return "\n".join(lines)


# ── Public API ────────────────────────────────────────────────────────────────

def read_fcs(path: str | Path,
             clock_hz: Optional[float] = None,
             well: Optional[int] = None) -> FCSData:
    """
    Parse a binary FCS data file and return a single :class:`FCSData`.

    Parameters
    ----------
    path : str or Path
        Path to the ``.fcs`` file.
    clock_hz : float, optional
        Override the laser clock frequency (Hz).  The binary header stores
        only a rounded nominal value (20,000,000 Hz), causing ~1% timing
        error.  Supply the precise value from the plain-text export's
        "Laser Clock (Hz)" header line for accurate results.
        Example: ``read_fcs("data.fcs", clock_hz=20_194_704.968582)``
    well : int, optional
        Which well to return from a well-scanning (multi-well) file,
        numbered from 1.  Ignored for an ordinary single-well file, whose
        only dataset is returned whatever this is set to.

    Returns
    -------
    FCSData

    Raises
    ------
    FileNotFoundError
    ValueError
        If the file is too small, if the data blocks match none of the
        recognised layouts, or if the file holds several wells and *well*
        was not given.  That last case raises rather than returning the
        first well, because silently analysing one well of seven is a
        mistake the caller would have no way of noticing; use
        :func:`read_fcs_multi` for the general case.
    """
    datasets = read_fcs_multi(path, clock_hz=clock_hz)

    if len(datasets) == 1:
        return datasets[0]

    if well is None:
        raise ValueError(
            f"{Path(path).name} is a well-scanning file holding "
            f"{len(datasets)} wells, so there is no single dataset to "
            f"return.  Call read_fcs_multi() for all of them, or pass "
            f"well=1..{len(datasets)} to pick one."
        )
    if not 1 <= well <= len(datasets):
        raise ValueError(
            f"well={well} is out of range: {Path(path).name} holds "
            f"{len(datasets)} wells, numbered 1..{len(datasets)}."
        )
    return datasets[well - 1]


def read_fcs_multi(path: str | Path,
                   clock_hz: Optional[float] = None) -> list[FCSData]:
    """
    Parse a binary FCS data file and return one :class:`FCSData` per well.

    An ordinary acquisition gives a one-element list, so this is the general
    entry point: callers that want to treat every file the same way can use
    it unconditionally.  A file written by the instrument's well-scanning
    function gives one element per well in acquisition order, each a
    self-contained dataset indistinguishable downstream from a single-well
    file (see "Well-scanning (multi-well) files" in the module docstring).

    Each well's :attr:`FCSData.filepath` carries the well index appended to
    the file's stem — ``plate.fcs`` holding three wells yields
    ``plate_1.fcs``, ``plate_2.fcs``, ``plate_3.fcs`` — while its *parent*
    stays the real directory, so export and figure naming stay per-well and
    output still lands beside the original.  The real path is kept on
    :attr:`FCSData.source_path`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    raw_bytes = path.read_bytes()
    if len(raw_bytes) < _HEADER_SIZE + 16:
        raise ValueError(f"File too small ({len(raw_bytes)} bytes).")

    # 1. Binary header
    header        = raw_bytes[:_HEADER_SIZE]
    nominal_clock = float(struct.unpack_from("<d", header, _HDR_CLOCK_OFF)[0])
    true_clock    = float(struct.unpack_from("<d", header, _HDR_TRUE_CLOCK_OFF)[0])

    # 2. ASCII metadata
    meta_offset = _find_metadata_offset(raw_bytes)
    meta_params = _parse_metadata(raw_bytes[meta_offset:].decode("utf-8", errors="replace"))

    # 3. Load all uint32 words from data region
    data_end   = meta_offset - (meta_offset % 4)
    all_words  = np.frombuffer(raw_bytes[_DATA_START:data_end], dtype="<u4")
    word_dtype = all_words.dtype

    # 4. Read every length-prefixed data block, then work out the layout.
    #    Single well, dual-channel:   [macro Ch0, macro Ch1, micro Ch0, micro Ch1]
    #    Single well, single-channel: [macro, micro]
    #    Well scan:                   every macro block, then every micro
    #                                 block, well-major (see _group_wells)
    blocks = _scan_blocks(all_words)
    n_channels, wells = _resolve_layout(blocks, meta_params, path)

    # The block list owns its own copies, so let the file image go before
    # building the datasets — a well-scanning file runs to hundreds of
    # megabytes and there is no reason to hold two copies of it.
    del all_words, raw_bytes

    well_count = len(wells)
    base_params: dict = {
        "clock_hz": clock_hz if clock_hz is not None else true_clock,
        **meta_params,
    }

    datasets: list[FCSData] = []
    for index, well_blocks in enumerate(wells, start=1):
        params = dict(base_params)
        if well_count > 1:
            params["well_index"]  = index
            params["well_count"]  = well_count
            params["source_file"] = path.name
        arrays, channels = _assign_channels(well_blocks, n_channels,
                                            meta_params, params, word_dtype)
        ch0_macro, ch1_macro, ch0_micro, ch1_micro = arrays
        datasets.append(FCSData(
            filepath    = _well_filepath(path, index, well_count),
            params      = params,
            ch1_deltas  = ch0_macro,
            ch2_deltas  = ch1_macro,
            ch1_micro   = ch0_micro,
            ch2_micro   = ch1_micro,
            channels    = channels,
            well_index  = index if well_count > 1 else None,
            well_count  = well_count,
            source_path = path,
        ))
    return datasets


def load_datasets(path: str | Path) -> list:
    """
    Load any supported dataset file and return a LIST of containers.

    This is the general form of :func:`load_dataset` and the entry point the
    GUI uses when adding a file to the workspace, because one file no longer
    means one dataset: the instrument's well-scanning function writes every
    well of a plate run into a single ``.fcs`` file, and each well becomes a
    workspace entry of its own.

    Dispatches by file type:
      * ISS time-domain lifetime decays (``.ifx``)  -> [fcs_ifx.LifetimeData]
      * binary photon-record files (``.fcs``, default) -> [FCSData, ...]

    An ordinary single-well file gives a one-element list, so callers do not
    have to know which kind of file they were handed.
    """
    p = Path(path)
    # Lazy import keeps fcs_ifx optional and avoids any import-time coupling.
    try:
        import fcs_ifx
    except Exception:
        fcs_ifx = None
    if fcs_ifx is not None and fcs_ifx.is_ifx_file(p):
        return [fcs_ifx.read_ifx(p)]
    return read_fcs_multi(p)


def load_dataset(path: str | Path):
    """
    Load a single-dataset file and return its container.
    Added 24 june 2026

    Kept for callers that want exactly one dataset.  A well-scanning file
    holds several, so this raises rather than handing back the first well
    as though it were the whole file; use :func:`load_datasets` for the
    general case.
    """
    datasets = load_datasets(path)
    if len(datasets) == 1:
        return datasets[0]
    raise ValueError(
        f"{Path(path).name} is a well-scanning file holding "
        f"{len(datasets)} wells, so there is no single dataset to return.  "
        f"Call load_datasets() to get all of them."
    )


def _count_metadata_channels(meta_params: dict) -> Optional[int]:
    """
    How many detectors the trailing ASCII metadata says were enabled.

    Returns 1, 2, or None when ``[Detection Channels]`` named neither.  This
    resolves the one genuine ambiguity in the well-scan layout: W
    dual-channel wells and 2W single-channel wells produce block lists of
    identical shape, and only the metadata tells them apart.
    """
    n = sum(1 for key in ("channel_ch1", "channel_ch2") if key in meta_params)
    return n or None


def _group_wells(blocks: list[np.ndarray],
                 n_channels: int) -> Optional[list[tuple]]:
    """
    Group a flat block list into per-well block tuples, or return None when
    it does not fit an *n_channels*-channel well-scan layout.

    The instrument does not append complete wells one after another.  It
    groups by data KIND across the whole run — every macrotime block first,
    then every microtime block — each group ordered well-major and
    channel-minor::

        macro w0ch1, macro w0ch2, macro w1ch1, macro w1ch2, ... ,
        micro w0ch1, micro w0ch2, micro w1ch1, micro w1ch2, ...

    A well's tuple is reassembled in the single-well order
    [macro Ch0, macro Ch1, micro Ch0, micro Ch1], so nothing downstream can
    tell a well apart from a whole file.

    The ordering within each group is load-bearing, not cosmetic: reading it
    channel-major instead would pair one well's Ch1 with another well's Ch2
    and quietly destroy every cross-correlation while leaving both
    autocorrelations looking perfectly healthy.  Two invariants are
    therefore checked rather than assumed — each well's macrotime and
    microtime blocks must report the same photon count (one entry per photon
    in each), and every block in the microtime group must be bounded by the
    TCSPC bin count.
    """
    n_blocks = len(blocks)
    per_well = 2 * n_channels            # macro + micro, for each channel
    if n_blocks < per_well or n_blocks % per_well:
        return None
    n_wells = n_blocks // per_well
    half    = n_blocks // 2
    macro, micro = blocks[:half], blocks[half:]

    if [len(b) for b in macro] != [len(b) for b in micro]:
        return None
    if not all(_looks_like_microtimes(b) for b in micro):
        return None

    wells = []
    for w in range(n_wells):
        sl = slice(w * n_channels, (w + 1) * n_channels)
        wells.append(tuple(macro[sl]) + tuple(micro[sl]))
    return wells


def _resolve_layout(blocks: list[np.ndarray],
                    meta_params: dict,
                    path: Path) -> Tuple[int, list[tuple]]:
    """
    Decide how many channels *blocks* holds and split it into wells.

    Returns ``(n_channels, wells)`` where *wells* is a list of block tuples
    in the single-well order :func:`_classify_blocks` returns — four blocks
    for a dual-channel well, two for a single-channel one.  An ordinary file
    yields exactly one well, classified by the existing single-well logic
    and reported exactly as before.

    A file is read as a well scan only when it holds MORE blocks than one
    well can account for, so nothing about the single-well path changes.
    The one exception is four blocks in a file whose metadata names a single
    detector: a single-channel well writes two blocks, so four of them is
    two single-channel wells, not one dual-channel well.  That case has to
    be caught here, because its block lengths are [n0, n1, n0, n1] on either
    reading — which the dual-channel test accepts — and reading it as one
    dual-channel well would cross-correlate two different wells against
    each other.

    If no well-scan layout fits, the single-well classifier is tried anyway,
    so a single-well file whose footer happens to parse as one more preamble
    still loads the way it always has.
    """
    n_meta = _count_metadata_channels(meta_params)
    single_well = len(blocks) <= 4 and not (n_meta == 1 and len(blocks) == 4)

    if not single_well:
        # Trust the metadata's channel count where it gave one; with no
        # channel named, prefer the dual-channel reading, as elsewhere.
        for n_try in ([2, 1] if n_meta is None else [n_meta]):
            wells = _group_wells(blocks, n_try)
            if wells is not None:
                return n_try, wells

    try:
        n_channels, trimmed = _classify_blocks(blocks)
    except ValueError as exc:
        if len(blocks) > 4:
            raise ValueError(
                f"{path.name}: {exc}  It does not fit the well-scan layout "
                f"either (every macrotime block followed by every microtime "
                f"block, two blocks per well per channel, with matching "
                f"photon counts), so the file may be truncated or written "
                f"by an unrecognised acquisition mode."
            ) from exc
        raise
    return n_channels, [tuple(trimmed)]


def _assign_channels(well_blocks: tuple,
                     n_channels: int,
                     meta_params: dict,
                     params: dict,
                     word_dtype) -> Tuple[tuple, Tuple[int, ...]]:
    """
    Put one well's blocks onto the detector channels they belong to.

    Returns ``((ch0_macro, ch1_macro, ch0_micro, ch1_micro), channels)``
    with empty arrays standing in for a channel the file never recorded, so
    attribute access downstream never fails.  *params* may gain a
    ``_channel_note`` entry when the single-channel identity had to be
    guessed.
    """
    empty = np.empty(0, dtype=word_dtype)

    if n_channels == 2:
        ch0_macro, ch1_macro, ch0_micro, ch1_micro = well_blocks
        return (ch0_macro, ch1_macro, ch0_micro, ch1_micro), (1, 2)

    macro, micro = well_blocks
    # Which detector this is comes from the metadata, not the layout:
    # a Ch2-only file has exactly the same two-block payload as a
    # Ch1-only one.  Put the data on the channel it belongs to and
    # leave the other one empty, so nothing downstream has to special-
    # case "the single channel" — it is always Ch1 or always Ch2.
    ch_id, note = _detect_single_channel_id(meta_params)
    if note:
        params["_channel_note"] = note
    if ch_id == 1:
        return (macro, empty, micro, empty), (ch_id,)
    return (empty, macro, empty, micro), (ch_id,)


def _well_filepath(path: Path, well_index: int, well_count: int) -> Path:
    """
    The name a single well is known by.

    A well of a plate run has no file of its own on disk, so one is named
    for it by appending the well index to the real file's stem —
    ``plate.fcs`` well 3 becomes ``plate_3.fcs``.  The DIRECTORY is
    deliberately left alone: the suite derives export and figure names from
    ``filepath.stem`` (which should differ per well) and writes output to
    ``filepath.parent`` (which should not), so both keep working untouched.
    An ordinary file keeps its own path exactly.
    """
    if well_count <= 1:
        return path
    return path.with_name(f"{path.stem}_{well_index}{path.suffix}")

# ── Internal helpers ─────────────────────────────────────────────────────────

def _scan_blocks(words: np.ndarray,
                 max_blocks: Optional[int] = None) -> list[np.ndarray]:
    """
    Read up to *max_blocks* length-prefixed data blocks from *words*,
    or as many as the data region holds when *max_blocks* is None.

    Scanning is unbounded by default because a well-scanning file holds 2
    blocks per well per channel — 28 of them for a 7-well dual-channel
    run — and the count is not known until they have been read.  Stopping
    at four would truncate such a file to its first two wells' macrotimes.

    Block structure
    ---------------
    Each block is preceded by a 2-word preamble::

        [ length_marker ][ 0 pad ][ block data ... ]

    where ``length_marker`` is the block's size **in bytes** — i.e.
    ``4 * (number of photons in the block)`` — and the pad word is 0.
    Reading the marker gives the block length deterministically, so the
    parser never has to guess boundaries from value magnitudes.  This is
    essential: at low count rates ordinary inter-photon macrotime
    differences routinely exceed any fixed magnitude threshold, so the
    old "scan for words > threshold" approach mis-split the blocks and
    desynchronised the two channels (a spurious Ch1/Ch2 offset that
    corrupted cross-correlation).  The length prefix is count-rate
    independent and recovers the photon counts exactly, including the
    normal case where the two channels differ.

    A marker of 0 is a legitimate EMPTY block: a dual-channel acquisition
    in which one detector recorded nothing still writes all four preambles,
    just with zero payload.  That file is read as an ordinary two-channel
    dataset with an empty channel, so the user sees the missing photons and
    judges for themselves; it is not silently downgraded to single-channel.

    This function does not decide how many channels the file has — it only
    reports how many well-formed blocks it could read before the data ran
    out or stopped looking like a preamble.  :func:`_classify_blocks` makes
    the layout decision.  Scanning is therefore tolerant: it STOPS rather
    than raising, because a stop is the normal way a two-block
    (single-channel) file ends.
    """
    blocks: list[np.ndarray] = []
    pos = 0
    n   = len(words)
    limit = _MAX_SCAN_BLOCKS if max_blocks is None else max_blocks

    while len(blocks) < limit:
        if pos + 2 > n:
            break                      # no room for another preamble
        marker = int(words[pos])
        pad    = int(words[pos + 1])
        if marker % 4 != 0 or pad != 0:
            break                      # not a preamble — end of the data region
        count = marker // 4
        start = pos + 2
        end   = start + count
        if end > n:
            break                      # declared length overruns; not a real block
        blocks.append(words[start:end].copy())
        pos = end

    return blocks


def _looks_like_microtimes(block: np.ndarray) -> bool:
    """
    True when *block* could be a microtime block.

    Microtimes are TCSPC bin indices bounded by ``_MICROTIME_BINS`` (4096),
    i.e. they fit in 12 bits.  Macrotime deltas are not so bounded — in a
    typical measurement they run to tens of thousands of laser cycles — so
    this cheaply distinguishes the two-block single-channel layout
    (macro, micro) from a truncated read of the four-block layout
    (macro Ch0, macro Ch1, ...).  An empty block carries no evidence either
    way and is accepted.
    """
    return block.size == 0 or int(block.max()) < _MICROTIME_BINS


def _classify_blocks(blocks: list[np.ndarray]) -> Tuple[int, list[np.ndarray]]:
    """
    Decide whether *blocks* describe a two-channel or a single-channel file.

    Returns ``(n_channels, blocks)`` with the block list trimmed to the ones
    that belong to the detected layout.

    Two-channel layout (4 blocks + trailing footer)::

        [4*n0][0]  Ch0 macrotime diffs  (n0 words)
        [4*n1][0]  Ch1 macrotime diffs  (n1 words)
        [4*n0][0]  Ch0 microtimes       (n0 words)
        [4*n1][0]  Ch1 microtimes       (n1 words)
        [footer / metadata tag ...]

    Single-channel layout (2 blocks + trailing footer)::

        [4*n][0]   macrotime diffs      (n words)
        [4*n][0]   microtimes           (n words)
        [footer / metadata tag ...]

    The four-block reading is tried FIRST, so a genuine dual-channel file can
    never be mistaken for a single-channel one.  It is accepted only when the
    macro and micro counts agree per channel; that per-channel consistency
    check is what rejects a spurious four-block read of a single-channel file
    whose footer happened to parse as a preamble.  (This is not hypothetical:
    the footer of a real single-channel file starts with the word 3072, which
    is a positive multiple of 4 followed by a zero — a valid-looking preamble
    that only the length and consistency checks reject.)
    """
    lens = [len(b) for b in blocks]

    # ── Two channels: [macro0, macro1, micro0, micro1] ───────────────────────
    if len(blocks) >= 4 and lens[0] == lens[2] and lens[1] == lens[3]:
        return 2, blocks[:4]

    # ── One channel: [macro, micro] ──────────────────────────────────────────
    if len(blocks) >= 2 and lens[0] == lens[1] and _looks_like_microtimes(blocks[1]):
        return 1, blocks[:2]

    # ── Neither ──────────────────────────────────────────────────────────────
    if len(blocks) < 2:
        raise ValueError(
            f"Found only {len(blocks)} length-prefixed data block(s); a file "
            f"needs 2 (single-channel) or 4 (dual-channel).  The file may be "
            f"truncated, or not in the expected length-prefixed format."
        )
    raise ValueError(
        f"Found {len(blocks)} data blocks with photon counts {lens}, which "
        f"match neither the dual-channel layout (4 blocks, counts "
        f"[n0, n1, n0, n1]) nor the single-channel layout (2 blocks, counts "
        f"[n, n] with microtimes below {_MICROTIME_BINS}).  File may be "
        f"corrupt."
    )


def _detect_single_channel_id(meta_params: dict) -> Tuple[int, Optional[str]]:
    """
    Work out WHICH detector a single-channel file used.

    The binary payload of a Ch2-only acquisition is byte-for-byte the same
    shape as a Ch1-only one — two blocks, macro then micro — so the layout
    alone cannot say which detector produced it.  The trailing ASCII metadata
    can: ``[Detection Channels]`` lists only the channels that were actually
    enabled, which :func:`_parse_metadata` turns into ``channel_ch1`` /
    ``channel_ch2`` keys.

    Returns ``(channel_id, note)`` where *note* is None when the metadata was
    decisive and a short explanation otherwise.  The fallback is Ch1, but it
    is a REPORTED fallback: the note is stored in ``params['_channel_note']``
    and printed in the summary, rather than being assumed silently.
    """
    has1 = "channel_ch1" in meta_params
    has2 = "channel_ch2" in meta_params

    if has1 and not has2:
        return 1, None
    if has2 and not has1:
        return 2, None
    if has1 and has2:
        return 1, ("File contains one data channel but its metadata lists both "
                   "Ch1 and Ch2; assuming the data is Ch1.")
    return 1, ("File contains one data channel and its metadata names no "
               "detection channel; assuming the data is Ch1.")


# ── Feature gating ────────────────────────────────────────────────────────────

def require_channels(data, channels, feature: str) -> None:
    """
    Raise a descriptive ValueError unless *data* recorded every channel in
    *channels*.

    This is the single correctness gate for channel-dependent features.  The
    GUI should ALSO disable the relevant controls for a file that lacks a
    channel, so in normal use this never fires; it is here so that a code
    path which slips past the greying-out fails with an explanation instead
    of an IndexError, a division by zero, or — worst of all — a correlation
    curve computed against an empty array.

    Parameters
    ----------
    data : FCSData
        The dataset to check.  Objects without a ``channels`` attribute are
        treated as dual-channel, so this is safe to call on anything the
        workspace holds.
    channels : iterable of int
        The channel numbers the feature needs, e.g. ``(1, 2)`` for
        cross-correlation or ``(2,)`` for a Ch2 autocorrelation.
    feature : str
        Human-readable feature name, used in the message.
    """
    available = tuple(getattr(data, "channels", (1, 2)))
    missing   = [c for c in channels if c not in available]
    if not missing:
        return
    name    = getattr(getattr(data, "filepath", None), "name", "This dataset")
    have    = " + ".join(f"Ch{c}" for c in available) or "no channels"
    need    = " and ".join(f"Ch{c}" for c in missing)
    raise ValueError(
        f"{feature} needs {need}, but {name} recorded {have}.\n\n"
        f"This is a single-channel acquisition: the missing channel was never "
        f"recorded, so there are no photons to correlate, plot or histogram "
        f"for it.  Choose an analysis that uses {have}."
    )


def require_two_channels(data, feature: str) -> None:
    """Convenience wrapper: raise unless *data* recorded both Ch1 and Ch2."""
    require_channels(data, (1, 2), feature)


def _find_metadata_offset(raw: bytes) -> int:
    window = raw[-4096:]
    for tag in (b"[Excitation", b"[Experiment", b"[Detection", b"[Microscope"):
        idx = window.find(tag)
        if idx != -1:
            return len(raw) - 4096 + idx
    return len(raw)


def _parse_metadata(meta_text: str) -> dict:
    params: dict = {}
    current_section: Optional[str] = None
    current_channel: Optional[str] = None
    channel_data: dict = {}

    def flush_channel():
        nonlocal current_channel, channel_data
        if current_channel and channel_data:
            params[f"channel_{current_channel.lower()}"] = dict(channel_data)
        current_channel, channel_data = None, {}

    for line in meta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\[([^\]]+)\](?:\s*=\s*(.+))?$", line)
        if m:
            name, inline_val = m.group(1).strip(), m.group(2)
            flush_channel()
            if re.match(r"^Ch\d+$", name):
                current_channel = name
            else:
                current_section = name
            if inline_val:
                params[_norm(name)] = inline_val.strip()
            continue
        m = re.match(r"^(.+?)\s*[-–]?\s*:\s*(.+)$", line)
        if m:
            value = m.group(2).strip()
            key   = _norm(m.group(1).strip())
            if current_channel:
                channel_data[key] = value
            elif current_section == "Excitation Laser":
                params["excitation_laser"] = value
            elif current_section == "Excitation Dichroic":
                params["excitation_dichroic"] = value
            elif current_section == "Emission Dichroic":
                params["emission_dichroic"] = value
            else:
                params[key] = value

    flush_channel()

    for old, new in {
        "experiment_time_stamp"             : "timestamp",
        "microscope_objective_magnification": "objective_mag",
    }.items():
        if old in params:
            params[new] = params.pop(old)

    return params


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python fcs_reader.py <file.fcs> [clock_hz]")
        sys.exit(1)
    clock = float(sys.argv[2]) if len(sys.argv) > 2 else None
    _wells = read_fcs_multi(sys.argv[1], clock_hz=clock)
    if len(_wells) > 1:
        print(f"Well-scanning file — {len(_wells)} wells")
        print("─" * 52)
        for _w in _wells:
            _counts = "  ".join(f"Ch{_c} {len(_w.deltas(_c)):>10,}"
                                for _c in _w.channels)
            print(f"  {_w.filepath.name:<28s} "
                  f"{_w.duration_s:9.3f} s   {_counts}")
        print()
        print("Detail for well 1 (pass well=N to read_fcs for others):")
        print()
    d = _wells[0]
    print(d)
    if "_clock_note" in d.params:
        print("\nNOTE:", d.params["_clock_note"])
    if "_channel_note" in d.params:
        print("\nNOTE:", d.params["_channel_note"])
    print()
    print(f"channels   : {d.channels}  ({d.channel_summary})")
    for _ch in d.channels:
        print(f"ch{_ch}_deltas : shape={d.deltas(_ch).shape}, dtype={d.deltas(_ch).dtype}")
        print(f"ch{_ch}_micro  : shape={d.micro(_ch).shape},  dtype={d.micro(_ch).dtype}")
    print()
    _ch = d.channels[0]
    print(f"Microtime bin width      : {d.microtime_resolution_ns*1000:.4f} ps")
    print(f"First 5 Ch{_ch} times (s)  : {d.times_s(_ch)[:5].tolist()}")
    print(f"First 5 Ch{_ch} micro (ns) : "
          f"{(d.micro(_ch)[:5] * d.microtime_resolution_ns).tolist()}")
