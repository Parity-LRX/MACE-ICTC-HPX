"""Plan a narrowly matched Kokkos force-merge scratch allocation patch.

This module edits text only. It never imports LAMMPS, PyTorch or Kokkos, and
does not build or execute a simulation. Unsupported source layouts are rejected
before the installer writes any file. All force arithmetic and the upstream
host/device selection remain in the original source.
"""
from __future__ import annotations

import difflib
from pathlib import Path
import re


PATCH_ID = "HPX_KOKKOS_FORCE_MERGE_SCRATCH_V1"
_CPP = Path("src/KOKKOS/verlet_kokkos.cpp")
_HEADER = Path("src/KOKKOS/verlet_kokkos.h")
_RUN_START = "void VerletKokkos::run(int n)\n{\n"
_RUN_END = "void VerletKokkos::force_clear()\n{\n"
_ENSURE = "ensure_hpx_force_merge_copy"
_PROFILES = {
    ("22 Jul 2025", "Update 5"): ("dualview_2025", "t_f_array"),
    ("30 Sep 2026", "Update 1"): ("transform_view_2026", "t_kkacc_1d_3"),
}

_LEGACY_BEFORE_PAIR = """      if (kspace_compute_flag) {
        if (force->kspace->execution_space == Host) {
          execute_on_host = true;
          datamask_read_host |= force->kspace->datamask_read;
        }
      }
    }

    if (pair_compute_flag) {
      atomKK->sync(force->pair->execution_space,force->pair->datamask_read);
      atomKK->sync(force->pair->execution_space,~(~force->pair->datamask_read|datamask_exclude));
"""
_MODERN_BEFORE_PAIR = """    if (execute_on_host) datamask_exclude = (F_MASK | ENERGY_MASK | VIRIAL_MASK);

    // sync what the pre_force fixes claimed on the forces before excluding them,
    // to where the pair accumulates, as the pair's own sync below would
"""


def _once(text: str, token: str, label: str) -> None:
    if text.count(token) != 1:
        raise ValueError(f"Cannot apply {PATCH_ID}: expected exactly one {label}; "
                         "inspect this LAMMPS source layout")


def _version(text: str) -> tuple[str, str]:
    values = []
    for key in ("LAMMPS_VERSION", "LAMMPS_UPDATE"):
        found = re.findall(r'^\s*#define\s+' + key + r'\s+"([^"\n]+)"\s*$',
                           text, re.MULTILINE)
        if len(found) != 1:
            raise ValueError(f"Cannot apply {PATCH_ID}: expected one {key} declaration")
        values.append(found[0])
    return values[0], values[1]


def _replacements(view_type: str, profile: str) -> tuple[tuple[str, str], ...]:
    constructor = (f'DAT::{view_type}("VerletKokkos::f_merge_copy",'
                   'atomKK->k_f.extent(0))')
    entry = ("  if (atomKK->sortfreq > 0) sortflag = 1;\n"
             "  else sortflag = 0;\n\n"
             f"  f_merge_copy = {constructor};\n\n"
             "  atomKK->sync(Device,ALL_MASK);\n")
    replacement_entry = f"""  if (atomKK->sortfreq > 0) sortflag = 1;
  else sortflag = 0;

  // {PATCH_ID}: no merge scratch for run 0 or device-only forces.
  // A previous run may have used a different force schedule. Complete its
  // consumers before releasing scratch, without overlapping old/new banks.
  if (f_merge_copy.data()) {{
    Kokkos::fence();
    f_merge_copy = DAT::{view_type}();
  }}
  const auto {_ENSURE} = [&]() {{
    if (f_merge_copy.extent(0) == atomKK->k_f.extent(0)) return;
    if (f_merge_copy.data()) {{
      Kokkos::fence();
      f_merge_copy = DAT::{view_type}();
    }}
    f_merge_copy = {constructor};
  }};

  atomKK->sync(Device,ALL_MASK);
"""
    growth = ("    if (execute_on_host) {\n"
              "      if (f_merge_copy.extent(0) < atomKK->k_f.extent(0))\n"
              f"        f_merge_copy = {constructor};\n"
              "      f = atomKK->k_f." +
              ("d_view;\n" if profile == "dualview_2025" else "view_device();\n"))
    replacement_growth = ("    if (execute_on_host) {\n"
                          f"      {_ENSURE}();\n"
                          "      f = atomKK->k_f." +
                          ("d_view;\n" if profile == "dualview_2025" else "view_device();\n"))
    reservation = ("    // Reserve host/device merge scratch before any force style runs,\n"
                   "    // so a model's available-memory query sees the native allocation.\n"
                   f"    if (execute_on_host) {_ENSURE}();\n\n")
    before_pair = (_LEGACY_BEFORE_PAIR if profile == "dualview_2025"
                   else _MODERN_BEFORE_PAIR)
    if profile == "dualview_2025":
        replacement_pair = before_pair.replace(
            "    if (pair_compute_flag) {\n", reservation + "    if (pair_compute_flag) {\n")
    else:
        replacement_pair = before_pair.replace(
            "    // sync what the pre_force fixes", reservation + "    // sync what the pre_force fixes")
    return ((entry, replacement_entry), (before_pair, replacement_pair),
            (growth, replacement_growth))


def patch_force_merge_text(source: str, header: str, version_text: str) -> tuple[str, dict]:
    """Return patched C++ text and its receipt, or reject an unknown layout."""
    version, update = _version(version_text)
    try:
        profile, view_type = _PROFILES[(version, update)]
    except KeyError as error:
        raise ValueError(f"Cannot apply {PATCH_ID}: unqualified LAMMPS version "
                         f"{version!r} {update!r}") from error
    _once(header, f"DAT::{view_type} f_merge_copy,f;", "force-view declaration")
    _once(source, _RUN_START, "VerletKokkos::run definition")
    _once(source, _RUN_END, "VerletKokkos::force_clear definition")
    begin = source.index(_RUN_START)
    end = source.index(_RUN_END)
    if begin >= end:
        raise ValueError(f"Cannot apply {PATCH_ID}: unexpected VerletKokkos method order")
    body = source[begin:end]
    replacements = _replacements(view_type, profile)
    already = PATCH_ID in source
    if already:
        _once(source, PATCH_ID, "patch marker")
        for old, new in replacements:
            _once(body, new, "complete installed patch context")
            if old in body:
                raise ValueError(f"Cannot apply {PATCH_ID}: partially patched source")
        if body.count(_ENSURE) != 3:
            raise ValueError(f"Cannot apply {PATCH_ID}: altered installed scratch helper")
        if source.count('("VerletKokkos::f_merge_copy",') != 1:
            raise ValueError(f"Cannot apply {PATCH_ID}: unexpected installed allocation site")
    else:
        if _ENSURE in source:
            raise ValueError(f"Cannot apply {PATCH_ID}: scratch-helper name already exists")
        for old, _ in replacements:
            _once(body, old, "original allocation/force-selection context")
        # The only two labelled allocations must be the matched entry and
        # merge-growth sites. Never leave an unknown unconditional site live.
        if source.count('("VerletKokkos::f_merge_copy",') != 2:
            raise ValueError(f"Cannot apply {PATCH_ID}: unexpected force-merge allocation site")
        for old, new in replacements:
            body = body.replace(old, new, 1)
        source = source[:begin] + body + source[end:]
    receipt = dict(patch_id=PATCH_ID, status="already_applied" if already else "planned",
                   lammps_version=version, lammps_update=update, profile=profile,
                   target=str(_CPP), force_arithmetic_changed=False,
                   host_selection_changed=False)
    return source, receipt


def plan_kokkos_force_merge_patch(root: Path) -> tuple[dict[Path, bytes], dict]:
    """Prepare a core-source change for the installer's backup/write transaction."""
    target = root / _CPP
    if not target.is_file():
        if (root / _HEADER).exists():
            raise ValueError(f"Cannot apply {PATCH_ID}: Kokkos source/header pair is incomplete")
        return {}, dict(patch_id=PATCH_ID, status="not_present", target=str(_CPP))
    try:
        original = target.read_text()
        patched, receipt = patch_force_merge_text(
            original, (root / _HEADER).read_text(), (root / "src/version.h").read_text())
    except OSError as error:
        raise ValueError(f"Cannot apply {PATCH_ID}: missing/unreadable source context: {error}") from error
    receipt["diff"] = "".join(difflib.unified_diff(
        original.splitlines(keepends=True), patched.splitlines(keepends=True),
        fromfile="a/" + str(_CPP), tofile="b/" + str(_CPP)))
    return ({target: patched.encode()} if patched != original else {}), receipt
