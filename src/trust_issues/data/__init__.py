"""Dataset loaders.

Every loader returns method-visible inputs (`Example`) and evaluation labels
(`Labels`) as separate objects. Method code (Pass A, Pass B, analysis) takes
`Example` only, so label leakage would show up as a type error.
"""

from trust_issues.data.natconfqa import load_natconfqa
from trust_issues.data.ramdocs import Example, Labels, load_ramdocs, split_dev_test

__all__ = ["Example", "Labels", "load_natconfqa", "load_ramdocs", "split_dev_test"]
