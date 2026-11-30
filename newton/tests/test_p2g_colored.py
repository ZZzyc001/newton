# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for conflict-free 8-color Q1 P2G stencil disjointness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "newton" / "_src" / "solvers" / "implicit_mpm"))
from p2g_colored import compute_cell_color, verify_color_stencil_disjoint_cpu


class TestP2GColoredLocal(unittest.TestCase):
    def test_8color_stencils_strictly_disjoint(self):
        self.assertTrue(verify_color_stencil_disjoint_cpu(8, 7, 9))
        self.assertEqual(len({compute_cell_color(i, j, k) for i in range(2) for j in range(2) for k in range(2)}), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
