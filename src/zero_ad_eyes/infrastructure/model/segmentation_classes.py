"""The 17 segmentation classes of the engine fork's render pass (``0A.DDataset``).

Class ids are the engine's ``ESegmentationClass`` enum values
(``source/graphics/SegmentationClasses.h``). They are shared by the learned
segmentation adapter (its output channels) and by the offline dataset tooling (the
class id stored in each mask pixel), so they live in one place. Framework-free: this
module must stay importable on the inference path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from zero_ad_eyes.domain.taxonomy import EntityKind

#: class-id → label, in engine enum order.
CLASS_NAMES: dict[int, str] = {
    0: "unlabeled",
    1: "terrain_grass",
    2: "terrain_sand",
    3: "terrain_dirt",
    4: "terrain_rock",
    5: "terrain_snow",
    6: "terrain_road",
    7: "terrain_special",
    8: "water",
    9: "resource_wood",
    10: "resource_stone",
    11: "resource_metal",
    12: "resource_food",
    13: "vegetation",
    14: "fauna",
    15: "building",
    16: "unit",
}

NUM_CLASSES = len(CLASS_NAMES)

#: class-id → coarse ``EntityKind``. Terrain, water, vegetation and the backdrop map
#: to OTHER; they are scene, not entities (see ``ENTITY_CLASS_IDS``).
KIND_BY_CLASS_ID: dict[int, EntityKind] = {
    **{class_id: EntityKind.OTHER for class_id in CLASS_NAMES},
    9: EntityKind.RESOURCE_NODE,
    10: EntityKind.RESOURCE_NODE,
    11: EntityKind.RESOURCE_NODE,
    12: EntityKind.RESOURCE_NODE,
    14: EntityKind.UNIT,
    15: EntityKind.BUILDING,
    16: EntityKind.UNIT,
}

#: Classes that are entities worth detecting (resources, fauna, buildings, units).
ENTITY_CLASS_IDS: frozenset[int] = frozenset({9, 10, 11, 12, 14, 15, 16})


# --------------------------------------------------------------------------- #
# Class schemas: the legacy 17 classes and the dataset-v2 taxonomy (38 groups)   #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ClassSchema:
    """What a segmentation model's output channels mean.

    A checkpoint's class count picks its schema (``schema_for``): ``best.pt`` has the
    legacy 17 classes, a model trained on the dataset-v2 masks the 38 taxonomy groups
    of ``0A.DDataset/source/tools/dataset/segmentation_taxonomy.json`` (version 3).
    """

    name: str
    names: dict[int, str]
    kinds: dict[int, EntityKind]
    entity_ids: frozenset[int]
    #: mask colour → class id, for datasets whose class mask stores colours.
    colors: dict[tuple[int, int, int], int] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.names)


LEGACY17 = ClassSchema(
    name="legacy17", names=CLASS_NAMES, kinds=KIND_BY_CLASS_ID, entity_ids=ENTITY_CLASS_IDS
)

#: The dataset-v2 taxonomy groups, in id order, with their class-mask colours.
TAXONOMY38_GROUPS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("unlabeled", (0, 0, 0)),
    ("grass", (85, 170, 0)),
    ("sand", (255, 255, 170)),
    ("dirt", (170, 85, 0)),
    ("rock", (85, 85, 85)),
    ("snow", (170, 255, 255)),
    ("road", (170, 170, 170)),
    ("special", (255, 85, 0)),
    ("water", (0, 85, 255)),
    ("tree", (0, 85, 0)),
    ("fruit_bush", (170, 0, 85)),
    ("stone", (85, 85, 170)),
    ("metal", (255, 170, 0)),
    ("fish", (0, 170, 255)),
    ("fauna", (170, 85, 85)),
    ("bird", (85, 255, 255)),
    ("decoration", (0, 170, 85)),
    ("field", (170, 170, 0)),
    ("worker", (255, 170, 255)),
    ("support", (255, 85, 255)),
    ("infantry_melee", (255, 0, 0)),
    ("infantry_ranged", (255, 85, 170)),
    ("cavalry_melee", (170, 0, 0)),
    ("cavalry_ranged", (170, 0, 170)),
    ("elephant", (85, 0, 85)),
    ("hero", (255, 255, 0)),
    ("siege", (85, 85, 0)),
    ("ship", (0, 0, 170)),
    ("civic_centre", (0, 255, 255)),
    ("house", (0, 170, 170)),
    ("economic", (85, 170, 170)),
    ("dock", (0, 85, 170)),
    ("military", (85, 0, 170)),
    ("defense", (0, 0, 255)),
    ("special_building", (170, 85, 255)),
    ("cliff", (85, 0, 0)),
    ("wall", (170, 255, 85)),
    ("gate", (255, 170, 170)),
)

_UNIT_GROUPS = frozenset(range(18, 28)) | {14, 15}  # workers … ships, fauna, birds
_BUILDING_GROUPS = frozenset(range(28, 35)) | {17, 36, 37}  # civic … special, field, wall, gate
_RESOURCE_GROUPS = frozenset({9, 10, 11, 12, 13})  # tree, fruit bush, stone, metal, fish

TAXONOMY38 = ClassSchema(
    name="taxonomy38",
    names={i: name for i, (name, _) in enumerate(TAXONOMY38_GROUPS)},
    kinds={
        i: EntityKind.UNIT
        if i in _UNIT_GROUPS
        else EntityKind.BUILDING
        if i in _BUILDING_GROUPS
        else EntityKind.RESOURCE_NODE
        if i in _RESOURCE_GROUPS
        else EntityKind.OTHER
        for i in range(len(TAXONOMY38_GROUPS))
    },
    entity_ids=_UNIT_GROUPS | _BUILDING_GROUPS | _RESOURCE_GROUPS,
    colors={rgb: i for i, (_, rgb) in enumerate(TAXONOMY38_GROUPS)},
)

SCHEMAS: tuple[ClassSchema, ...] = (LEGACY17, TAXONOMY38)


def schema_for(num_classes: int) -> ClassSchema:
    """The schema whose class count a checkpoint's output layer has."""

    for schema in SCHEMAS:
        if schema.num_classes == num_classes:
            return schema
    raise ValueError(
        f"no class schema with {num_classes} classes (known: "
        + ", ".join(f"{s.name}={s.num_classes}" for s in SCHEMAS)
        + ")"
    )
