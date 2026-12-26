# Exporting plots and reproducible code

The **Export** section below each plot offers **Download** buttons. A download
is sent through your browser to your own computer, so it works the same way
whether ROOT Explorer runs locally, in Docker or on a remote host, and needs no
writable directory or volume mount.

The export controls apply to the **last generated plot**, not to widget
changes that have not been followed by **Make plot** (or **Make event plot**).
The **Filename** field sets the name of the downloaded files; ROOT Explorer adds
the file extension and replaces characters that are unsafe in filenames.
Its default follows the latest plot: `root_explorer_plot` in the Plotter,
`root_explorer_event_plot_3` for an event plot of entry 3, and `root_histogram`
or `root_graph` for stored objects. A name you have typed yourself is kept when
you make a new plot.

## Supported formats

Static Matplotlib plots, including stored histograms and graphs, offer
**Download PNG** and **Download PDF**. Interactive Plotly 3D plots offer
**Download HTML**.

PNG exports offer 150, 300 (default) or 600 DPI. The preview uses its own
resolution, so it need not match the exported PNG. If a PNG export is
estimated to exceed **40 million pixels**, **Download PNG** is disabled; reduce
figure size or DPI. **Download PDF** remains available because PDF keeps text
and vector drawing resolution-independent; the DPI setting only affects
rasterised content inside the PDF.

The HTML contains the figure data but loads Plotly JavaScript from a CDN.
It therefore needs network access to that CDN; it is not a fully self-contained
offline export. Interactive 3D plots do not offer standalone Python plot code.

## Standalone Python code

For supported static plots, **Download plot code** produces an editable
standalone Python script reproducing the selected source and plotting
configuration. It includes the chosen variables, labels, entry range,
applicable cuts, binning, histogram flow, normalisation, fitting and KDE
when those operations are enabled.

When run, the script also prints the numbers the app shows for the enabled
features before displaying the figure: the unit-area normalisation, the
histogram flow summary (with manual histogram limits), the threshold and
quantile calculator results, and the fit model, parameters with uncertainties,
chi-squared or sum of squared residuals, degrees of freedom and fitted bins (or
the reason a fit failed). Exports of stored histograms with a fit print the same
fit summary. Plot warnings shown in the app, such as an unavailable KDE, are
printed as `ROOT Explorer warning: …`. The check for
[very large integers](variables-and-collections.md#numeric-precision) is only
included if the exported plot has this warning, so export again after changing the
input or a cut. Characters that the output encoding lacks are printed as escapes such
as `\u221a`. Infinite fit bounds are exported as
`float('inf')`.

Input paths and non-structural styles can be edited in the generated
script. Regenerate it after changing plot type, variable modes, optional
features or logarithmic axis settings; otherwise the script may no
longer describe the current intended configuration. Inspect and execute
downloaded analysis code in an appropriate trusted environment.

Downloaded scripts refer to the original ROOT file path; a relative local path
is written as the corresponding absolute path on the server. A path
inside a container or remote service is **not automatically valid**
on your own computer: update it to a local file accessible to Python.
Reading an `http(s)://` source from the script needs no additional packages;
as in the application, the server must support HTTP range requests and an
unresponsive server times out. A `root://` source requires `fsspec-xrootd`.
For a directory or pattern, the script contains the list of files that were read.
Uploads may appear as temporary paths on the server; keep a copy of the
original ROOT file and replace that path in the script as well.

### Run a downloaded script

Use Python 3.12 and install the scientific packages in a virtual environment.
The script includes its selected helper functions and does not require
ROOT Explorer, Streamlit or PyROOT to be installed:

```bash
python3.12 -m venv .plot-venv
source .plot-venv/bin/activate
python -m pip install numpy awkward "uproot>=5.7.6" hist matplotlib scipy
python root_explorer_plot.py
```

Scripts need NumPy, Awkward Array, uproot, hist and Matplotlib; SciPy is only
used by scripts with a KDE or a fit. uproot must be version 5.7.6 or later, the
same minimum as ROOT Explorer itself: earlier 5.7 versions give wrong values for
ROOT profiles or cannot open them, and versions before 5.7 cannot read RNTuples
and fail with an `AttributeError` about `uproot.behaviors`. The scripts set no
particular minimum for the other packages; pip chooses versions compatible with
Python 3.12 and uproot.

Replace `root_explorer_plot.py` with the downloaded filename and use the
activation command appropriate to your shell. On a desktop, the final
`plt.show()` opens the Matplotlib figure. For a headless run, replace that
call with `plt.savefig("plot.png", dpi=300, bbox_inches="tight")` and run
with Matplotlib's non-interactive `Agg` backend, for example
`MPLBACKEND=Agg python root_explorer_plot.py` on macOS/Linux.
The same approach writes files directly into a directory, which is convenient
when producing many figures.

Keep package versions alongside the script for reproducibility; the command
above installs dependencies but does not lock their versions.

## Reproducible scientific analyses

Use ROOT Explorer for exploratory checks and plot prototyping; keep
final selections, calibrations and publication plots in version-controlled,
reproducible code and retain the input dataset provenance.

The same plot settings and data always produce the same script, also after the
application restarts, so downloaded scripts can be compared with `diff` or
kept under version control without spurious changes. A newer ROOT Explorer
version can produce a different script for the same settings.
