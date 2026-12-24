<p align="center">
  <img src="https://raw.githubusercontent.com/AlexanderPeschBerrocal/root-explorer/main/src/root_explorer/assets/root-explorer-app-icon-transparent-edges.png"
       alt="ROOT Explorer icon" width="128">
</p>

# ROOT Explorer

[![Tests](https://github.com/AlexanderPeschBerrocal/root-explorer/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/AlexanderPeschBerrocal/root-explorer/actions/workflows/test.yaml?query=branch%3Amain)
[![Latest release](https://img.shields.io/github/v/release/AlexanderPeschBerrocal/root-explorer)](https://github.com/AlexanderPeschBerrocal/root-explorer/releases/latest)
[![Documentation](https://readthedocs.org/projects/root-explorer/badge/?version=stable)](https://root-explorer.readthedocs.io/en/stable/)
[![Licence](https://img.shields.io/github/license/AlexanderPeschBerrocal/root-explorer)](https://github.com/AlexanderPeschBerrocal/root-explorer/blob/main/LICENSE)

**Explore HEP ROOT files directly in your browser.** ROOT Explorer is an interactive Streamlit app for browsing TTrees, RNTuples and stored ROOT objects, making plots, fitting histograms and inspecting individual events.

**[Documentation](https://root-explorer.readthedocs.io/en/stable/)** · **[Source](https://github.com/AlexanderPeschBerrocal/root-explorer)** · **[Issues](https://github.com/AlexanderPeschBerrocal/root-explorer/issues)**

![ROOT Explorer interface, shown with synthetic ROOT data](https://raw.githubusercontent.com/AlexanderPeschBerrocal/root-explorer/main/docs/source/_static/screenshots/overview.png)

## Features

- Browse TTrees, RNTuples, histograms, profiles and graphs.
- Plot branches and jagged particle collections with cuts, weights and derived variables.
- Make histograms, scatter plots and fits; inspect and rank individual events.
- Download figures and standalone Python scripts that reproduce them.

## Quick start

```bash
docker run --rm -p 127.0.0.1:8501:8501 ghcr.io/alexanderpeschberrocal/root-explorer:stable
```

Open <http://localhost:8501> and choose **Upload** to open a ROOT file, then follow [Your first plot](https://root-explorer.readthedocs.io/en/stable/getting-started.html).

To open files without uploading them, for example large ones, make their folder available to the container (read-only):

```bash
docker run --rm -p 127.0.0.1:8501:8501 \
  --mount type=bind,source="/path/to/data",target=/data,readonly \
  ghcr.io/alexanderpeschberrocal/root-explorer:stable
```

Then choose **Path** and enter `/data/your-file.root`.

To install from source with Python 3.12, and for all other options, see [Installation](https://root-explorer.readthedocs.io/en/stable/installation.html).

## Contributing and licence

See [Development and contributing](https://root-explorer.readthedocs.io/en/latest/contributing.html). ROOT Explorer is licensed under the [BSD 3-Clause Licence](https://github.com/AlexanderPeschBerrocal/root-explorer/blob/main/LICENSE); see also the [third-party notices](https://github.com/AlexanderPeschBerrocal/root-explorer/blob/main/THIRD_PARTY_NOTICES.md).
