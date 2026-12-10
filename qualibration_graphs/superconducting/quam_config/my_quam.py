from dataclasses import field
from typing import Any, Dict, List, Optional

from quam.core import QuamBase, quam_dataclass
from quam_builder.architecture.superconducting.qpu import CavityQuam, FixedFrequencyQuam


@quam_dataclass
class TemporaryCalibrationData(QuamBase):
    """Transient per-qubit calibration state.

    Stored in ``Quam.temp_calibration[qubit_name]`` and persisted to the QUAM
    state so that values survive node boundaries within a calibration run.
    All fields are optional and default to None (absent until first written).
    """

    parameters: Dict[str, Any] = None

    # ── Spectroscopy adaptation ───────────────────────────────────────────────
    adaptive_frequency_span_mhz: Optional[float] = None
    adaptive_power_shift_dbm: Optional[float] = None
    adaptive_num_shots: Optional[int] = None

    # ── Blacklists ────────────────────────────────────────────────────────────
    blacklisted_qubit_points: Optional[List[List[float]]] = None
    blacklisted_resonator_frequencies: Optional[List[float]] = None

    # ── Resonator rollback values ─────────────────────────────────────────────
    initial_resonator_f01: Optional[float] = None
    initial_resonator_RF_frequency: Optional[float] = None

    # ── x180 / qubit rollback values ─────────────────────────────────────────
    initial_x180_length_ns: Optional[float] = None

    # ── Spectroscopy result ───────────────────────────────────────────────────
    selected_power_dbm: Optional[float] = None
    selected_octave_gain_db: Optional[float] = None

    # ── Duration adaptation ───────────────────────────────────────────────────
    adaptive_x180_length_ns: Optional[float] = None

    # ── Metadata ─────────────────────────────────────────────────────────────
    last_updated: Optional[str] = None
    notes: Optional[str] = None


@quam_dataclass
class Quam(CavityQuam, FixedFrequencyQuam):
    """QUAM for a fixed-frequency transmon coupled to SRF cavities.

    Combines CavityQuam (adds cavities + cavity_transmon_pairs) with
    FixedFrequencyQuam (fixed-frequency transmon qubits, no flux lines).
    Adds `temp_calibration`: per-qubit temporary state used by adaptive calibration nodes.

    The load() override fixes a QUAM serialisation quirk where Octave loopbacks
    (Tuple[Tuple[str,str],str]) are round-tripped through JSON as nested lists,
    which typeguard rejects on reload.
    """

    temp_calibration: Dict[str, TemporaryCalibrationData] = None

    @classmethod
    def load(cls, filepath_or_dict=None, **kwargs) -> "Quam":
        """Load the QUAM state, patching Octave loopback tuples before validation.

        JSON has no tuple type, so QUAM serialises Octave loopbacks — which are
        typed as ``List[Tuple[Tuple[str, str], str]]`` — as nested lists.  On
        reload, typeguard rejects the inner list because it expects a
        ``Tuple[str, str]``, raising a validation error before the object is
        even constructed.

        This override loads the raw JSON dict first, converts the inner lists
        back to tuples, and only then passes the fixed dict to the standard QUAM
        instantiator via ``super().load()``.
        """
        if isinstance(filepath_or_dict, dict):
            contents = filepath_or_dict
        else:
            serialiser = cls.get_serialiser()
            contents, _ = serialiser.load(filepath_or_dict)

        # Fix loopbacks: JSON round-trip turns Tuple[str,str] -> list[str].
        # Convert back to tuple so typeguard validation passes.
        for oct_data in contents.get("octaves", {}).values():
            if isinstance(oct_data, dict):
                oct_data["loopbacks"] = [
                    (tuple(src) if isinstance(src, list) else src, dst)
                    for src, dst in oct_data.get("loopbacks", [])
                ]

        # Strip fields removed from TemporaryCalibrationData so that older
        # state.json files (written before the migration) load without error.
        _removed_temp_fields = ("initial_x180_amplitude", "initial_qubit_f01", "initial_rf_frequency")
        for tc_entry in (contents.get("temp_calibration") or {}).values():
            if isinstance(tc_entry, dict):
                for _f in _removed_temp_fields:
                    tc_entry.pop(_f, None)

        # SidebandTransition.dephasing was renamed to T2ramsey, to match the
        # Transmon and CavityMode fields holding the same quantity.  Every
        # snapshot under calibration_storage/ still carries the old key, so map
        # it here rather than breaking `load_data_id` against past runs.  A file
        # already carrying T2ramsey wins; the stale key is dropped either way.
        for _pair in (contents.get("cavity_transmon_pairs") or {}).values():
            if not isinstance(_pair, dict):
                continue
            for _tr in (_pair.get("transitions") or {}).values():
                if isinstance(_tr, dict) and "dephasing" in _tr:
                    _old = _tr.pop("dephasing")
                    _tr.setdefault("T2ramsey", _old)

        return super().load(contents, **kwargs)
