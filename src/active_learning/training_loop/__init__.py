"""The active-learning training loop: start from a trained model, and every cycle
choose new beamlets, obtain their labels and continue training.

- :mod:`.interfaces`: the connection points (candidate source, scorer, label
  provider, stopping rule), their registries and the record types.
- :mod:`.config`: the run configuration, one dataclass per YAML block.
- :mod:`.sources`: reading several record sources into one training loader, and
  the batch mix between old and newly acquired records.
- :mod:`.candidates`, :mod:`.scoring`, :mod:`.labelling`, :mod:`.stopping`: the
  registered implementations.
- :mod:`.ledger`: what was acquired, when, and what it cost.
- :mod:`.run_state`: cycle commits, the run manifest and how a crashed run resumes.
- :mod:`.loop`: the cycle itself.

Entry point: ``scripts/training/al_training_loop.py``; guide:
``scripts/training/README.md``.
"""
