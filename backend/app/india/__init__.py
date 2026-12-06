"""India-specific knowledge sources: emergency numbers, CDSCO banned drugs, UIP vaccination schedule.

Static data under backend/data/india/*.json. These modules load it once per
process and expose lookup helpers. The chat pipeline uses them to:
- Refuse to recommend drugs on the CDSCO banned list
- Surface Indian emergency numbers when the user's query has an India context
- Answer vaccination-schedule questions deterministically
"""
