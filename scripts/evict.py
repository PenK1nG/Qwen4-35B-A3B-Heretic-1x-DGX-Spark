#!/usr/bin/env python3
"""Drop the page cache of the files under the given directories (no root needed)."""
import os
import sys

for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            try:
                if os.path.getsize(p) < 1 << 20:
                    continue
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.fdatasync(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
