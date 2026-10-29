# Reproducibility index

`source_data_identity.json` binds the current public package with repository-relative paths. It records file SHA-256 values, scientific array-member identities, the 26 final transport runs, ten saved controls, original optimizer roles, source versions and diagnostic pass/failure counts. Run `python validate.py` from the repository root to verify identities and reconstruct fits without a GPU.

`../provenance/FILE_ORIGINS.json` records original archive identifiers separately from portable published hashes. `../provenance/EXCLUDED_LARGE_EVIDENCE.json` states the small package's evidence limits. The saved-data check is not a rerun of numerical experiments or a new certification of the archived optimizers.
