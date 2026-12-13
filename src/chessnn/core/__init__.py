# SPDX-License-Identifier: GPL-3.0-or-later
"""Framework-neutral core: encoding, move vocabulary, targets, configs.

NumPy only. Importing torch or jax here is forbidden (ruff TID251 and
tests/test_framework_neutral.py both enforce it).
"""
