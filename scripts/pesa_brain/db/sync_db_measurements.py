#!/usr/bin/env python3
"""Publish neurovasq stage-6 hemodynamics and stage-7 morphometrics into ``image_measurements``.

Kept for the old path: the command is ``nvitk-neurovasq-sync-measurements``
(:mod:`nvitk.pipes.neurovasq.sync_measurements`), also in the GUI's *Dataset setup*. Example::

    python scripts/pesa_brain/db/sync_db_measurements.py --results-path /data/RESULTS/NeuroVasQ
"""

from nvitk.pipes.neurovasq.sync_measurements import main

if __name__ == "__main__":
    main()
