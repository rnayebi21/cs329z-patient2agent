"""Exposure policies and blinded patient views (milestone M2).

A PatientView is the only object tools may read (design rule R2). It is immutable, holds
no data after the cutoff, carries no labels, and exposes only salted opaque identifiers
(R3). Implemented in patient.py; subject splits live in evaluation/metrics.py.
"""
