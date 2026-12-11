#!/usr/bin/env python3
"""Install USER-MFFTORCH sources and register its LAMMPS CMake package.

The default prints a dry-run plan. --apply backs up replaced files, copies the
package, updates the two package lists, and applies the matched Kokkos scratch
patch. It never builds or executes LAMMPS.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import time


def register_package(text: str, variable: str, commands: tuple[str, ...]) -> str:
    pattern = re.compile(r'(?m)^[ \t]*(?:'+ '|'.join(commands) +r')\(\s*'+
                         re.escape(variable)+r'\b([^)]*)\)')
    match = pattern.search(text)
    if match is None:
        raise ValueError(f'Cannot locate the {variable} CMake list; inspect this LAMMPS version before installing')
    body = re.sub(r'#[^\n]*', '', match.group(1))
    if re.search(r'(?<![\w-])USER-MFFTORCH(?![\w-])', body):
        return text
    return text[:match.end()-1]+'\n  USER-MFFTORCH'+text[match.end()-1:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lammps_root', type=Path, help='LAMMPS source root containing src/ and cmake/CMakeLists.txt')
    parser.add_argument('--apply', action='store_true', help='Apply the plan; changed existing files are backed up first')
    parser.add_argument('--skip-kokkos-force-merge-patch', action='store_true',
                        help='Install the package without the Kokkos force-merge scratch patch')
    parser.add_argument('--kokkos-host-pair-channel', action='store_true',
                        help='Apply the optional matched 2026 Host Pair channel core patch')
    args = parser.parse_args()
    root = args.lammps_root.expanduser().resolve()
    package = Path(__file__).resolve().parent
    cmake = root/'cmake/CMakeLists.txt'
    if not (root/'src').is_dir() or not cmake.is_file():
        parser.error('lammps_root must contain src/ and cmake/CMakeLists.txt')
    try:
        text = register_package(cmake.read_text(), 'STANDARD_PACKAGES', ('set',))
        text = register_package(text, 'PKG_WITH_INCL', ('foreach', 'set'))
    except ValueError as error:
        parser.error(str(error))
    planned = {cmake: text.encode()}
    for source in sorted((package/'src/USER-MFFTORCH').iterdir()):
        if source.is_file():
            planned[root/'src/USER-MFFTORCH'/source.name] = source.read_bytes()
    for relative in ('cmake/Modules/Packages/USER-MFFTORCH.cmake', 'cmake/Packages/USER-MFFTORCH.cmake'):
        planned[root/relative] = (package/relative).read_bytes()
    core_patch = dict(status='disabled')
    if not args.skip_kokkos_force_merge_patch:
        try:
            if __package__:
                from .kokkos_force_merge_patch import plan_kokkos_force_merge_patch
            else:
                from kokkos_force_merge_patch import plan_kokkos_force_merge_patch
            core_changes, core_patch = plan_kokkos_force_merge_patch(root)
        except ValueError as error:
            parser.error(str(error))
        planned.update(core_changes)
    host_pair_patch = dict(status='disabled')
    if args.kokkos_host_pair_channel:
        try:
            if __package__:
                from .kokkos_host_pair_channel_patch import plan_kokkos_host_pair_channel_patch
            else:
                from kokkos_host_pair_channel_patch import plan_kokkos_host_pair_channel_patch
            host_changes, host_pair_patch = plan_kokkos_host_pair_channel_patch(root)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        planned.update(host_changes)
    changed = {path: content for path, content in planned.items()
               if not path.is_file() or path.read_bytes() != content}
    backup = None
    if args.apply and changed:
        backup = root/'.mfftorch-backups'/str(time.time_ns())
        for path in changed:
            if path.exists():
                target = backup/path.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for path, content in changed.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if args.apply and core_patch['status'] == 'planned':
        core_patch['status'] = 'applied'
    if args.apply and host_pair_patch['status'] == 'planned':
        host_pair_patch['status'] = 'applied'
    result = dict(lammps_root=str(root), applied=bool(args.apply), files_changed=len(changed) if args.apply else 0,
                  files_to_change=[str(path.relative_to(root)) for path in changed],
                  backup=str(backup) if backup is not None else None,
                  kokkos_force_merge_patch=core_patch,
                  kokkos_host_pair_channel_patch=host_pair_patch,
                  next_step='Configure/reconfigure and rebuild LAMMPS with PKG_USER-MFFTORCH and MFF_ENABLE_PERIODIC_HP enabled')
    kokkos_base = root/'src/KOKKOS/kokkos_base.h'
    callbacks = ('pack_forward_comm_kokkos', 'unpack_forward_comm_kokkos',
                 'pack_reverse_comm_kokkos', 'unpack_reverse_comm_kokkos')
    comm_header = root/'src/KOKKOS/comm_kokkos.h'
    comm_text = comm_header.read_text() if comm_header.is_file() else ''
    legacy = all(name in comm_text for name in ('forward_pair_comm_legacy', 'reverse_pair_comm_legacy'))
    classic = all(name in comm_text for name in ('forward_pair_comm_classic', 'reverse_pair_comm_classic'))
    result['kokkos_pair_dispatch'] = 'legacy' if legacy else 'classic' if classic else 'unknown'
    result['optional_kokkos_pair_callbacks'] = (legacy and kokkos_base.is_file() and all(
        re.search(r'(?<!\w)'+re.escape(name)+r'\s*\(', kokkos_base.read_text()) for name in callbacks))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
