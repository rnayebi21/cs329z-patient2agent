"""Canonical in-memory data model (milestone M1).

Frozen typed subjects, visits, analytes, and measurements. Raw identifiers remain
internal; label stores are separate. Blinded views copy only permitted fields.
Implemented in models.py; never persist participant instances in the repository.
"""
