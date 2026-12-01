"""Which pages a build carries.

`STATIC_ONLY = True` is the scanning build: one-click and system static shim,
Teensy upload, results, B0 map and self-check. The linear-encoding research page
and the slice-wise dynamic mode are left out of the window, and the spec leaves
their modules out of the package. Set it to False for the full research build.
"""

STATIC_ONLY = True
