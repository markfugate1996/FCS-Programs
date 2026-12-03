#!/usr/bin/env python3
"""
apply_multiwell_fcs.py — add well-scanning (multi-well) .fcs support
====================================================================

Patches  fcs_reader.py  and  fcs_main.py  so that a single .fcs file written
by the instrument's well-scanning function is imported as one dataset per
well.  Each well arrives in the workspace as an ordinary dataset whose name
is the file's name with the well index appended:

    h3-9_5_min.fcs  (7 wells)  ->  h3-9_5_min_1.fcs ... h3-9_5_min_7.fcs

Nothing about single-well files changes.

Usage
-----
    python apply_multiwell_fcs.py --dry-run [DIR]     # report, write nothing
    python apply_multiwell_fcs.py [DIR]               # apply

DIR defaults to the directory this script sits in.  Each edited file is
backed up alongside itself as <name>.bak-multiwell before being rewritten.

How it edits
------------
Every edit is keyed to a unique anchor string and guarded by a
``count() == 1`` check.  If any anchor is missing, ambiguous, or already
patched, the script reports exactly which one and writes NOTHING — so a
working tree that has drifted from the version this was written against
fails loudly instead of being half-patched.  Line endings are detected per
file and restored on write, so a CRLF checkout stays CRLF.
"""

from __future__ import annotations

import hashlib
import io
import py_compile
import sys
import tempfile
from pathlib import Path

# ── fcs_reader.py ─────────────────────────────────────────────────────────────

R_DOCSTRING_ANCHOR = "\nBinary layout\n-------------\n"
R_DOCSTRING_NEW = '''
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
'''

R_FIELDS_ANCHOR = (
    "    ch1_micro  : np.ndarray\n"
    "    ch2_micro  : np.ndarray\n"
    "    channels   : Tuple[int, ...] = (1, 2)\n"
)
R_FIELDS_NEW = (
    "    ch1_micro  : np.ndarray\n"
    "    ch2_micro  : np.ndarray\n"
    "    channels   : Tuple[int, ...] = (1, 2)\n"
    "    well_index : Optional[int] = None\n"
    "    well_count : int = 1\n"
    "    source_path: Optional[Path] = None\n"
)

R_CLSDOC_ANCHOR = (
    "        (or :func:`require_channels`) to gate features rather than testing\n"
    '        array length, which cannot tell "absent" from "dead".\n'
    '    """\n'
)
R_CLSDOC_NEW = (
    "        (or :func:`require_channels`) to gate features rather than testing\n"
    '        array length, which cannot tell "absent" from "dead".\n'
    "    well_index : int or None\n"
    "        Which well of a well-scanning file this dataset came from,\n"
    "        numbered from 1, or None for an ordinary single-well file.\n"
    "    well_count : int\n"
    "        How many wells the source file held; 1 for an ordinary file.\n"
    "        ``well_count > 1`` is the test for \"this is one well of a plate\n"
    "        run\", since *well_index* alone cannot say how many there were.\n"
    "    source_path : Path or None\n"
    "        The real file on disk.  For a well of a multi-well file this is\n"
    "        NOT :attr:`filepath`, which carries a per-well name that exists\n"
    "        only in the workspace; use *source_path* when the actual file is\n"
    "        meant and *filepath* for naming output.\n"
    '    """\n'
)

R_REPR_ANCHOR = '            f"FCSData — {self.filepath.name}",\n'
R_REPR_NEW = (
    '            f"FCSData — {self.filepath.name}" + (\n'
    '                f"   (well {self.well_index} of {self.well_count}"\n'
    '                f" in {self.source_path.name})"\n'
    "                if self.well_count > 1 and self.source_path is not None\n"
    '                else ""),\n'
)

R_CONST_ANCHOR = (
    "_MICROTIME_BINS    = 4096       # fixed by instrument (MicroTime Resolution)\n"
)
R_CONST_NEW = (
    "_MICROTIME_BINS    = 4096       # fixed by instrument (MicroTime Resolution)\n"
    "# Safety stop for the unbounded block scan a well-scanning file needs.  A\n"
    "# 384-well dual-channel run is 1536 blocks; the cap exists only so that a\n"
    "# corrupt file cannot be walked indefinitely, not as a real plate limit.\n"
    "_MAX_SCAN_BLOCKS   = 4096\n"
)

R_SCANSIG_ANCHOR = (
    "def _scan_blocks(words: np.ndarray, max_blocks: int = 4) -> list[np.ndarray]:\n"
)
R_SCANSIG_NEW = (
    "def _scan_blocks(words: np.ndarray,\n"
    "                 max_blocks: Optional[int] = None) -> list[np.ndarray]:\n"
)

R_SCANDOC_ANCHOR = (
    "    Read up to *max_blocks* length-prefixed data blocks from *words*.\n"
)
R_SCANDOC_NEW = (
    "    Read up to *max_blocks* length-prefixed data blocks from *words*,\n"
    "    or as many as the data region holds when *max_blocks* is None.\n"
    "\n"
    "    Scanning is unbounded by default because a well-scanning file holds 2\n"
    "    blocks per well per channel — 28 of them for a 7-well dual-channel\n"
    "    run — and the count is not known until they have been read.  Stopping\n"
    "    at four would truncate such a file to its first two wells' macrotimes.\n"
)

R_SCANLOOP_ANCHOR = (
    "    blocks: list[np.ndarray] = []\n"
    "    pos = 0\n"
    "    n   = len(words)\n"
    "\n"
    "    while len(blocks) < max_blocks:\n"
)
R_SCANLOOP_NEW = (
    "    blocks: list[np.ndarray] = []\n"
    "    pos = 0\n"
    "    n   = len(words)\n"
    "    limit = _MAX_SCAN_BLOCKS if max_blocks is None else max_blocks\n"
    "\n"
    "    while len(blocks) < limit:\n"
)

R_SPAN_START = "def read_fcs(path: str | Path, clock_hz: Optional[float] = None) -> FCSData:\n"
R_SPAN_END   = "    return read_fcs(p)\n"

R_SPAN_NEW = '''def read_fcs(path: str | Path,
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
'''

R_CLI_ANCHOR = (
    "    clock = float(sys.argv[2]) if len(sys.argv) > 2 else None\n"
    "    d = read_fcs(sys.argv[1], clock_hz=clock)\n"
    "    print(d)\n"
)
R_CLI_NEW = (
    "    clock = float(sys.argv[2]) if len(sys.argv) > 2 else None\n"
    "    _wells = read_fcs_multi(sys.argv[1], clock_hz=clock)\n"
    "    if len(_wells) > 1:\n"
    "        print(f\"Well-scanning file — {len(_wells)} wells\")\n"
    '        print("─" * 52)\n'
    "        for _w in _wells:\n"
    '            _counts = "  ".join(f"Ch{_c} {len(_w.deltas(_c)):>10,}"\n'
    "                                for _c in _w.channels)\n"
    '            print(f"  {_w.filepath.name:<28s} "\n'
    '                  f"{_w.duration_s:9.3f} s   {_counts}")\n'
    "        print()\n"
    '        print("Detail for well 1 (pass well=N to read_fcs for others):")\n'
    "        print()\n"
    "    d = _wells[0]\n"
    "    print(d)\n"
)

# ── fcs_main.py ───────────────────────────────────────────────────────────────

M_IMPORT_ANCHOR = "from fcs_reader import load_dataset, FCSData\n"
M_IMPORT_NEW    = "from fcs_reader import load_dataset, load_datasets, FCSData\n"

M_ADDFILE_ANCHOR = (
    "def _add_file(path: Path) -> str:\n"
    "    key = _unique_key(path)\n"
    "    if key not in workspace:\n"
    "        workspace[key] = load_dataset(path)\n"
    "    return key\n"
)
M_ADDFILE_NEW = '''def _same_source(d, path: Path) -> bool:
    """
    True when workspace dataset *d* came out of the file at *path*.

    Checked against ``source_path`` rather than ``filepath`` because a well
    of a multi-well file carries a per-well name that exists only in the
    workspace, and no file of that name is on disk.  Datasets predating the
    field (and .ifx lifetime decays, which have no source_path) fall back to
    ``filepath``, which for them is the real file.
    """
    src = getattr(d, "source_path", None) or getattr(d, "filepath", None)
    if src is None:
        return False
    try:
        return Path(src).resolve() == path.resolve()
    except OSError:
        return False


def _add_file(path: Path) -> str:
    """
    Add every dataset *path* holds to the workspace; return the last key.

    One file no longer means one dataset.  A file written by the
    instrument's well-scanning function holds a whole plate run, and each
    well becomes a workspace entry of its own named ``<stem>_<n>.fcs``, so
    every analysis, batch and export path downstream treats a well exactly
    as it treats a single-well file.

    The already-loaded check is on the SOURCE file, not the key: the per-well
    keys cannot be known without reading the file, and re-reading a
    well-scanning file just to rediscover names already in the workspace
    would stall the GUI for hundreds of megabytes of no reason.
    """
    loaded = [k for k, d in workspace.items() if _same_source(d, path)]
    if loaded:
        return loaded[-1]

    last = None
    for d in load_datasets(path):
        key = _unique_key(d.filepath)
        workspace[key] = d
        last = key
    if last is None:
        raise ValueError(f"{path.name} holds no datasets.")
    return last
'''

M_SUMMARY_ANCHOR = (
    "    lines = [\n"
    '        f"{d.filepath.name}",\n'
    '        f"  Duration : {d.duration_s:.2f} s",\n'
    "    ]\n"
)
M_SUMMARY_NEW = (
    "    lines = [\n"
    '        f"{d.filepath.name}",\n'
    '        f"  Duration : {d.duration_s:.2f} s",\n'
    "    ]\n"
    "    # Say which well this is and which file it came out of: the name\n"
    "    # carries the index but not the plate run it belongs to, and the\n"
    "    # file it names is not one that exists on disk.\n"
    "    if getattr(d, \"well_count\", 1) > 1:\n"
    "        _src = getattr(d, \"source_path\", None)\n"
    '        lines.append(f"  Well     : {d.well_index} of {d.well_count}"\n'
    '                     + (f"   (from {Path(_src).name})" if _src else ""))\n'
)

EDITS = {
    "fcs_reader.py": [
        ("module docstring: well-scan section", R_DOCSTRING_ANCHOR, R_DOCSTRING_NEW + R_DOCSTRING_ANCHOR),
        ("FCSData: new fields",                 R_FIELDS_ANCHOR,    R_FIELDS_NEW),
        ("FCSData: docstring for new fields",   R_CLSDOC_ANCHOR,    R_CLSDOC_NEW),
        ("FCSData.__repr__: well line",         R_REPR_ANCHOR,      R_REPR_NEW),
        ("constants: _MAX_SCAN_BLOCKS",         R_CONST_ANCHOR,     R_CONST_NEW),
        ("_scan_blocks: signature",             R_SCANSIG_ANCHOR,   R_SCANSIG_NEW),
        ("_scan_blocks: docstring",             R_SCANDOC_ANCHOR,   R_SCANDOC_NEW),
        ("_scan_blocks: unbounded loop",        R_SCANLOOP_ANCHOR,  R_SCANLOOP_NEW),
    ],
    "fcs_main.py": [
        ("import load_datasets",                M_IMPORT_ANCHOR,    M_IMPORT_NEW),
        ("_add_file: one entry per well",       M_ADDFILE_ANCHOR,   M_ADDFILE_NEW),
        ("_file_summary: well line",            M_SUMMARY_ANCHOR,   M_SUMMARY_NEW),
    ],
}

SPAN_EDITS = {
    "fcs_reader.py": [
        ("read_fcs / read_fcs_multi / load_datasets / helpers",
         R_SPAN_START, R_SPAN_END, R_SPAN_NEW),
    ],
}

TAIL_EDITS = {
    "fcs_reader.py": [
        ("CLI: list wells", R_CLI_ANCHOR, R_CLI_NEW),
    ],
}

# A string the patch introduces and the original cannot contain.  Checked
# before anything else so that a re-run says "already patched" instead of
# reporting a confusing pile of missing anchors.
SENTINELS = {
    "fcs_reader.py": "def read_fcs_multi(",
    "fcs_main.py":   "def _same_source(",
}


# ── Mechanics ─────────────────────────────────────────────────────────────────

def detect_newline(data: bytes) -> str:
    crlf = data.count(b"\r\n")
    lf   = data.count(b"\n") - crlf
    return "\r\n" if crlf > lf else "\n"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def patch_file(path: Path, dry_run: bool) -> bool:
    data = path.read_bytes()
    newline = detect_newline(data)
    text = data.decode("utf-8").replace("\r\n", "\n")
    before = text

    if SENTINELS[path.name] in text:
        print(f"  {path.name}  ({newline!r}, sha {sha(text)})")
        print("    -> already patched, nothing to do.")
        return True

    problems: list[str] = []
    applied: list[str] = []

    def do(label: str, anchor: str, replacement: str):
        nonlocal text
        n = text.count(anchor)
        if n != 1:
            already = replacement.count("\n") > 1 and text.count(
                replacement.strip().splitlines()[0]) > 0
            problems.append(
                f"    {label}: anchor found {n} times (need exactly 1)"
                + ("  — looks already patched" if n == 0 and already else "")
            )
            return
        text = text.replace(anchor, replacement, 1)
        applied.append(f"    {label}")

    for label, anchor, replacement in EDITS.get(path.name, []):
        do(label, anchor, replacement)

    for label, start, end, replacement in SPAN_EDITS.get(path.name, []):
        ns, ne = text.count(start), text.count(end)
        if ns != 1 or ne != 1:
            problems.append(f"    {label}: span start x{ns}, end x{ne} (need 1 and 1)")
            continue
        i = text.index(start)
        j = text.index(end, i) + len(end)
        if j <= i:
            problems.append(f"    {label}: span end precedes span start")
            continue
        problems_span = text[i:j]
        text = text[:i] + replacement + text[j:]
        applied.append(f"    {label}  (replaced {problems_span.count(chr(10))} lines, "
                       f"old sha {sha(problems_span)})")

    for label, anchor, replacement in TAIL_EDITS.get(path.name, []):
        do(label, anchor, replacement)

    print(f"  {path.name}  ({newline!r}, sha {sha(before)})")
    for line in applied:
        print(line)
    for line in problems:
        print(line)

    if problems:
        print(f"    -> NOT WRITTEN: {len(problems)} anchor problem(s).")
        return False

    # Syntax-check the result before it touches the working tree.
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8", newline="") as fh:
        fh.write(text)
        tmp = Path(fh.name)
    try:
        py_compile.compile(str(tmp), cfile=str(tmp) + "c", doraise=True)
    except py_compile.PyCompileError as exc:
        print(f"    -> NOT WRITTEN: patched text does not compile:\n{exc}")
        return False
    finally:
        tmp.unlink(missing_ok=True)
        Path(str(tmp) + "c").unlink(missing_ok=True)

    print(f"    -> compiles clean, new sha {sha(text)}")
    if dry_run:
        print("    -> dry run, nothing written.")
        return True

    backup = path.with_suffix(path.suffix + ".bak-multiwell")
    backup.write_bytes(data)
    with io.open(path, "w", encoding="utf-8", newline=newline) as fh:
        fh.write(text)
    print(f"    -> written (backup: {backup.name})")
    return True


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("-")]
    dry_run = "--dry-run" in argv[1:] or "-n" in argv[1:]
    root = Path(args[0]) if args else Path(__file__).resolve().parent

    print(f"Multi-well .fcs import patch — {'DRY RUN' if dry_run else 'APPLY'}")
    print(f"Target directory: {root}")
    print()

    targets = ["fcs_reader.py", "fcs_main.py"]
    missing = [t for t in targets if not (root / t).is_file()]
    if missing:
        print("Cannot proceed — not found in target directory: "
              + ", ".join(missing))
        print("Pass the suite directory as an argument, e.g.:")
        print("    python apply_multiwell_fcs.py /path/to/FCS-Programs")
        return 1

    ok = True
    for name in targets:
        ok = patch_file(root / name, dry_run) and ok
        print()

    if not ok:
        print("FAILED — no file was modified by a failing step.  If the suite "
              "has moved on from the version this patch was written against, "
              "send the current fcs_reader.py / fcs_main.py and it can be "
              "re-anchored.")
        return 1

    print("Done." if not dry_run else "Dry run complete — re-run without "
          "--dry-run to apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
