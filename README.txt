Paper 1: LW radiation and minihalo metallicity pipeline
====================================================

This source-only snapshot collects the shared scientific code used in the
current experiments. See CODE_INDEX.csv for the primary entry points and
support modules, and MANIFEST.json for original paths and SHA-256 hashes.

Pipeline
--------
1. radiation/j21_calculator.py: frozen corrected Pop II/III local radiation.
2. workflow/clean_middle_radiation.py: sample radiation along halo histories.
3. workflow/build_starcube_uid2116_no_extension.py: interpolate and add rates
   on the original safe-save cube grid. The historical filename is retained.
4. workflow/apply_fixed_initial_self_shielding.py plus shielding/: compute
   fixed initial radial H2 shielding, without iterative chemistry updates.
5. workflow/replace_quadratic_background.py and shield_background_all_halos.py:
   assemble the revised background and shielded local/background rates.
6. workflow/full_paper1_radiation.py: companion radiation through the prescribed
   endpoint without extending the original gas cube.
7. external/yt_p2p/yt_p2p/models.py and external/grackle/: model setup and core
   evolution/chemistry source excerpts. These are not complete installations.
8. workflow/run_full_paper1_grid.py: run full-history metallicity grids.
9. workflow/parallel_metallicity_workers.py and submit_quadratic_background_grid.py:
   independent workers, validation and collapse-threshold aggregation.

Optional treatment and forcing layers
------------------------------------
native_on_both_shielded.py restores the archived native LW contribution.
run_square_pulse_grid.py supplies exact event-delimited artificial histories.
hybrid_square_experiment.py is an example experiment wrapper, not core physics.
Other supporting modules may contain historical scenario defaults: they are
included because core code imports functions from them, not as recommended
entry points. Do not execute every file in this collection.

Reproduction limitations
-----------------------
This is NOT a pip-installable or portable end-to-end release. Source files are
copied unchanged and retain site-specific absolute paths. Install compatible
yt_p2p and the modified Grackle build separately; configure data and executable
paths deliberately before running. No jobs are submitted by opening this repo.
ENVIRONMENT.json records available package versions and upstream commit IDs;
file hashes, rather than commit IDs alone, identify these local source copies.

Required external assets (NOT included): safe-save mass/radius cubes; ASLOTH
stellar outputs and FOGGIE trees; Pop II spectral/luminosity tables; the frozen
beta table used for each campaign; background tables where required; the
cloudy_metals_2008_3D.h5 cooling table; endpoint/configuration manifests; compiled
Grackle and its runtime libraries. Preserve their provenance with each run.

Scientific cautions
-------------------
* Preserve original gas grids and per-star reference endpoints. The file
  build_starcube_uid2116_allstar_8000K.py is included for imported interpolation
  utilities, NOT as a recommendation to revive its old gas-extension workflow.
* Fixed shielding uses initial H2 density, temperature and radial columns.
* Native feedback, background shielding and local scaling are separate choices.
* The established beta-based rate convention is retained. This package does
  not independently validate beta times band-averaged J21.
* No-added-metals controls preserve native metal fields unless a particular
  experiment explicitly imposes zero. Do not equate the two automatically.
* Photon exposure, effective dissociation exposure and absorbed photons differ.

Licensing and publication
-------------------------
Upstream licence notices and credits are retained in their respective source
directories and LICENSES/. No new blanket licence is applied to this mixed
collection. Confirm redistribution permissions for local modifications before
making a public release. Hard-coded local paths and contact addresses are
preserved for provenance; review them before publication.

No simulation outputs, credentials, private keys, raw data or binaries are
intentionally included. This repository is separate from the ASLOTH working
tree and does not change its upstream GitLab remote.
