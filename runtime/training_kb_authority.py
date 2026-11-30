"""Installed, hash-pinned composition of the existing private Core and KB readers.

The private copy is provisioned by the existing Core owner; no grant is embedded.
All KB data comes from the authenticated existing owner socket.
"""
import os
from pathlib import Path
from runtime.training_job import read_job as _read_job
from runtime.training_kb_transport import compose_readers

_folder=Path("/run/ai-core")
_readers=compose_readers(_folder,os.geteuid(),read_job=lambda packet:_read_job(_folder,packet))
read_job=_readers["read_job"]
read_authorized_verified_batch=_readers["read_authorized_verified_batch"]
read_dev_holdout=_readers["read_dev_holdout"]
read_kb_consumption=_readers["read_kb_consumption"]
record_kb_consumption=_readers["record_kb_consumption"]
read_auto_coverage=_readers["read_auto_coverage"]
