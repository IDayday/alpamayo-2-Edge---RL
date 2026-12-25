"""Reuse P8 draws. P11c silences only the repair term at the specified B frame."""
from ..p789.slots import materialize as p8_materialize


def materialize(job, book, ts, entries, overlay=None):
    slots = p8_materialize(job, book, ts, entries, overlay)
    for slot in slots:
        mask = (job["stage"] == "P11c" and slot["role"] == "B"
                and slot["sample"] == "repair" and slot["row"] == job["b"] + "@193")
        slot.update(original_active=slot["active"], mask193=str(int(mask)))
        if mask:
            slot["active"] = "0"
    return slots
