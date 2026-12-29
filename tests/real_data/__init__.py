"""Supplementary checks against the exact bytes shipped in the checkout."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CSV = {
    "housing": ("housing/boston.csv", 506, 14,
                "ebf8b4a9ceaf375f9591be7b862b3eafc6efc952251e77f09dd6c2df9e216ba0"),
    "bankrupt": ("bankrupt/data.csv", 6819, 96,
                 "67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8"),
}
IMAGES = {
    "large.jpg": (777113, "ca43e04764f4360a02174d4ba51b5300a50b93f8e67bb3a19d1dc52a694d8ebc"),
    "original.jpg": (1002562, "4df3a021bd625375d113dba0b1df536abb9bb106428282daf53641230731cd6d"),
    "small.jpg": (48397, "86e93a99762e607a4bc40bb322a9b27cf6cb902c5063bb94e2ab3169f1612859"),
}
ARCHIVE = DATA / "mnist/archive.zip"
