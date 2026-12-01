#!/usr/bin/env python3
"""Publish qvtpy stage-6 hemodynamics and stage-7 morphometrics into ``image_measurements``.

Kept for the old path: the command is ``nvitk-qvtpy-sync-measurements``
(:mod:`nvitk.pipes.qvtpy.sync_measurements`), also in the GUI's *Dataset setup*. Example::

    python scripts/pesa_brain/db/sync_db_measurements.py --results-path /data/RESULTS/QVTPy
"""

from nvitk.pipes.qvtpy.sync_measurements import main

if __name__ == "__main__":
    main()
