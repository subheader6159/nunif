# Vendored from pq-yang/MatAnyone2 v1.0.0 (S-Lab License 1.0, Copyright 2023 S-Lab; non-commercial use only),
# matanyone2/inference/object_info.py. Inference only.
class ObjectInfo:
    """
    Store meta information for an object
    """

    def __init__(self, id: int):
        self.id = id
        self.poke_count = 0  # count number of detections missed

    def poke(self) -> None:
        self.poke_count += 1

    def unpoke(self) -> None:
        self.poke_count = 0

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, int):
            return self.id == other
        return self.id == other.id

    def __repr__(self):
        return f"(ID: {self.id})"
