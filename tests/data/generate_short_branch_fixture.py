"""Write ``short_branch.root``, a tree with one incomplete branch.

Uproot cannot write such a file, so this script needs ROOT with PyROOT::

    python tests/data/generate_short_branch_fixture.py

The tree ``Events`` has 4 entries. The branch ``x`` holds 1, 2, 3 and 4, but the
branch ``w`` was only filled once, with 7.
"""

import os
from array import array
from pathlib import Path

import ROOT

# ROOT stores the given path in the file, so use the bare name.
os.chdir(Path(__file__).parent)
output = ROOT.TFile("short_branch.root", "RECREATE")
tree = ROOT.TTree("Events", "Tree with an incomplete branch")
x, w = array("d", [0.0]), array("d", [7.0])
x_branch, w_branch = tree.Branch("x", x, "x/D"), tree.Branch("w", w, "w/D")
for value in range(1, 5):
    x[0] = value
    x_branch.Fill()
w_branch.Fill()
tree.SetEntries(4)
tree.Write()
output.Close()
