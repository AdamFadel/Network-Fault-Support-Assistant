"""Labels, identity keys, properties, and relationships for the support graph.

Knowledge edges use cautious wording (for example, ``POSSIBLE_CAUSE``) because
the project plan requires sources for network claims and warns against treating
assumed causes as verified facts.
"""

# Each node needs a stable key so setup/import code can use MERGE and avoid
# creating duplicates when the same source material is indexed again.
NODE_KEYS = {
    "Device": "device_id",
    "Event": "event_id",
    "Fault": "fault_id",
    "Cause": "cause_id",
    "Procedure": "procedure_id",
    "Source": "source_id",
}

NODE_PROPERTIES = {
    "Device": ("name", "device_type", "description"),
    "Event": ("name", "description"),
    "Fault": ("name", "description", "severity"),
    "Cause": ("name", "description"),
    "Procedure": ("title", "instructions"),
    # Keep bibliographic fields on the graph so query results can be traced
    # back to the documentation collected by Student 3.
    "Source": ("title", "url", "publisher", "topic", "date_collected"),
}

# These links describe documented possibilities, not guaranteed causation or
# guaranteed fixes. Only create a link when the knowledge import includes a
# supporting Source.
RELATIONSHIPS = (
    ("Event", "MAY_INDICATE", "Fault"),
    ("Device", "MAY_CONTRIBUTE_TO", "Fault"),
    ("Fault", "POSSIBLE_CAUSE", "Cause"),
    ("Fault", "MAY_BE_DIAGNOSED_BY", "Procedure"),
    ("Fault", "MAY_BE_ADDRESSED_BY", "Procedure"),
)

# Created by the loader whenever it stores a source-backed knowledge edge.
# It is kept separate so imports cannot claim support without evidence.
SUPPORT_RELATIONSHIP = "SUPPORTED_BY"
