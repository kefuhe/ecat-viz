# ecat-viz agent instructions

This repository owns the independently installable `ecat_viz` plotting library.
Read README.md for public interfaces, behavior, module ownership and migration.

- Inspect actual implementation, callers and existing checks before editing.
  Preserve unrelated user changes and prefer the existing shallow module layout.
- Own generic styles, fonts, colors/CPTs, figure sizes, coordinate formatters,
  save/show/close and display of prepared arrays. Fault, slip, inversion, units,
  projections and scientific state belong to CSI/eqtools or the caller.
- Do not import CSI/eqtools or private scripts. Compatibility exports must share
  the same implementation and registry; do not duplicate defaults or state.
- Keep explicit Matplotlib choices and existing user overrides valid. Check
  rcParams restoration, error behavior, resource lookup and font/save lifecycle
  when affected. Do not silently change plotted data or numerical conventions.
- New public functionality belongs in its existing owning module first. Add a
  module only for a clear independent responsibility; update README ownership
  and usage rather than creating a speculative framework.
- Run focused checks in the configured validation environment, or report the
  fallback. Check affected standalone usage and CSI/eqtools callers; test package
  resources when changing shipped CPTs/styles or packaging.
- For fixes retain a regression case and a normal example. Test optional
  dependencies both absent and present where relevant. Check new style and
  CPT resources in a clean wheel, including untracked or ignored files.
- Assess documentation impact for every change. Update README for user-visible
  behavior and the configured maintainer topics for cross-package contracts.
  Report validation and documentation impact; use `git diff --check`.
- Public files must contain no local absolute paths or private case material.
  Do not automatically synchronize this checkout to a combined ECAT release or
  run cases that overwrite outputs outside the user's authorized scope.
