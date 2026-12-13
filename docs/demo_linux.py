"""chad for a Linux recording of docs/demo.tape (run by docs/demo_linux.sh).

The session is real: the shipped model, the tape's ask, the edits and the test run all
happen. One thing is cosmetic. Off macOS there is no seatbelt, so `--yolo` prints an
UNCONFINED warning a Mac session never shows; the README demo is of the Mac, so this
launcher leaves that line out. Never use it for anything but the recording.
"""
import sys

from chad import seatbelt

seatbelt.yolo_notice = lambda: ""

from chad.cli import main  # noqa: E402  (after the patch, which cli and agent read at call time)

sys.exit(main())
