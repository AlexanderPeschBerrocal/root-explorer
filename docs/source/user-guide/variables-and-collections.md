# Variables and particle collections

Event-oriented ROOT data commonly mix **one value per event** and **a varying number of particle values per event**. Choosing the appropriate interpretation is essential for correct plots.

## Event-level scalars

Fields such as `MET_pt`, `nMuon`, and `genWeight` normally have one value per event. A histogram of `MET_pt` represents the selected events (subject to cuts and other transformations).

## Jagged collections

A field such as `Muon_pt` normally contains a list of muon transverse momenta *within each event*. The list length can vary across events, including zero.

If you plot direct jagged branch values in a histogram, ROOT Explorer **flattens** the lists and plots object-level observations. An event with three selected muons can contribute three histogram entries, while an event with none contributes no muon entries. This is not the same as a histogram with exactly one entry per event.

For event-level observables derived from a collection, the Plotter's axis, colour and cut selectors offer:

| Mode | Meaning | Empty collection |
| --- | --- | --- |
| Multiplicity per event | Number of objects | 0 |
| nth object per event | Object at the specified **zero-based** position, in stored order | Missing (`NaN`) |
| Sum per event | Sum of the collection's values | 0 |
| Mean per event | Arithmetic mean | `NaN` |
| Max / Min per event | Largest / smallest value | `-inf` / `+inf` |

Non-finite results are excluded from the plotted sample. Consequently, a sum
histogram can include an empty event at zero while a mean histogram omits it.
`nth` does not sort objects: index 0 is the first stored object, not necessarily
the highest-momentum object. An out-of-range index is missing. For an event-level
scalar, index 0 returns that scalar and later indices are missing. The multiplicity
of an event-level scalar is 1, or missing if the scalar itself is missing.

**Reductions happen before cuts**, on the original collection in the selected
read range. For example, summing `Muon_pt` and then cutting on `MET_pt` selects
events with their original muon sums; it does not first remove low-momentum muons
and sum the survivors. The interface does not provide a chained object-filter,
then event-reduction workflow. Event reductions are not offered in the
single-event plot of **Event inspection**, where a reduction would be one constant
for the displayed event.

Sum, mean, extrema and nth-object reductions require scalars or a single list of
scalars per event. Multiply nested lists are rejected with an explanation;
choose a scalar leaf field instead. Multiplicity counts the outer collection's
objects. Direct numeric nested values can still be flattened for plotting when
their structures align.

## Derived variables

The selectors offer the following derived operations. Inputs must describe
matching observations: combining two object branches requires matching per-event
collection lengths, not merely equal total lengths. Operations pair corresponding
objects; they do not construct all pairs or match particles between collections.
Plot axes likewise need matching structures; a scalar axis is not automatically
repeated for a jagged axis.

| Operation (selector label) | Definition / convention |
| --- | --- |
| Absolute value (`\|A\|`) | $\lvert a\rvert$ |
| 3D magnitude (`sqrt(A² + B² + C²)`) | $\sqrt{x^2+y^2+z^2}$ |
| Transverse radius (`r = sqrt(x² + y²)`) | $\sqrt{x^2+y^2}$ |
| Azimuth from x/y (`phi = atan2(y, x)`) | $\operatorname{atan2}(y,x)$, in radians |
| Pseudorapidity from x/y/z (`eta = asinh(z / sqrt(x²+y²))`) | $\operatorname{asinh}(z/\sqrt{x^2+y^2})$; undefined at zero transverse radius |
| Massless energy (`Energy (massless)`) | $p_T\cosh(\eta)$, or $p_T\cosh(y)$ using rapidity |
| Massive energy (`Energy (with mass)`), longitudinal coordinate `eta (pseudorapidity)` | $\sqrt{m^2+(p_T\cosh(\eta))^2}$ |
| Massive energy (`Energy (with mass)`), longitudinal coordinate `y (rapidity)` | $\sqrt{m^2+p_T^2}\cosh(y)$ |
| Invariant mass from E/px/py/pz (`Invariant mass (single particle)`) | $\sqrt{\max(E^2-p_x^2-p_y^2-p_z^2,0)}$; negative mass squared is clipped to zero |
| Ratio / difference / sum / product (`A / B`, `A - B`, `A + B`, `A * B`) | $a/b$, $a-b$, $a+b$, $ab$; division by zero gives `NaN` |
| Delta phi (`delta phi`) | Wrapped $\phi_1-\phi_2$ in $(-\pi,\pi]$ |
| Delta eta (`delta eta`) | $\eta_1-\eta_2$ |
| Delta R (`delta R`) | $\sqrt{(\Delta\eta)^2+(\Delta\phi)^2}$ using wrapped delta phi |

Use consistent momentum, mass and energy units; no unit conversion is performed.
Angles are in radians. The invariant-mass mode operates on the supplied
four-vector components; it does not add two particles' four-vectors for you.
Variable selectors do not accept arbitrary Python expressions.

## Missing values

RNTuple fields can contain missing (optional) values. ROOT Explorer keeps every
missing value at its position until all participating values are aligned, so a
value is never paired with a value from a different event or object:

- A derived variable, such as `A - B`, is only computed where all its inputs are
  present. If `A` is missing in one event and `B` in another, neither event
  contributes a value.
- When plotting, an event or object is excluded if any plotted variable, weight,
  colour or cut value is missing or non-finite. The number of excluded
  observations is counted before range cuts, once per event or object even if
  several inputs are invalid. It is shown below the summary table; ordinary
  range-cut failures are not included in that count. A clear message appears if
  no values remain. Exported Python scripts apply the same selection and reject
  empty selections with the same explanation.
- Sum, mean, max and min per event skip missing values inside a collection, so the
  mean of `[1, missing]` is 1. A stored `NaN` counts as missing. If no value is left,
  the result is that of an empty collection, for example a sum of 0 but no mean. The
  multiplicity counts all objects, including those with a missing value or `NaN`.
- A missing whole collection gives a missing result, which is excluded, whereas an
  empty collection has a multiplicity and sum of 0.
- Event rankings keep the original event number for every value; events whose
  metric is missing are not listed.

A missing value itself is never replaced by zero.

## Cuts and weights

Set **Number of cuts** (up to 20) to add range cuts. Range cuts are combined with logical **AND**, with inclusive lower and upper
bounds (`minimum <= value <= maximum`). Leave a bound blank for an open end.
A bound that is not a number (for example a typo or `nan`), or a minimum greater
than the maximum, prevents plot generation until corrected; it never silently
becomes an open bound. `inf` and `-inf` are valid and act as open bounds.
If you select a file or tree that does not offer the branch of a cut, the cut is
removed and a message says so; its limits never move to another branch. **Use weights**
is switched off in the same way if the weight branch is missing. If the plot controls
disappear in between, for example after a typo in the path, all their settings are
reset without a message.
Non-finite cut values fail the cut. Event-level cuts, such as `MET_pt` or a
per-event reduction such as `max(Muon_pt)`, are repeated for all plotted objects
in each event, so they keep or reject the objects of an event together. For
example, plotting `Jet_pt` with the cut `max(Muon_pt) >= 50` keeps every jet of
the events whose highest muon `pt` is at least 50. A mean, max, min or nth object
has no value for an event with an empty or too short collection. The same holds if
the nth value, or every value of the collection, is missing. Such events fail the
cut. Object-level cuts must match the plotted collection's per-event structure. A
cut on one particle collection does not implicitly select or match objects in a
different collection.

A common finite-value mask removes observations with non-finite coordinates,
weights, scatter colours or cut values before applying range cuts. Histogram ranges and axis limits are
separate controls, not additional physics selections.

For weighted histograms, an event-level `genWeight` can be broadcast to each selected object in that event; object-level weights can be used when they match the plotted observations. Thus a weighted object histogram sums **object contributions with their associated weights**, which need not equal the number of events.

Negative generator weights can produce signed bin yields. For the interpretation of uncertainties, flow bins and density normalisation, consult [Histogram statistics, normalisation and fitting](histograms-and-fits.md).

For selector structure badges, turn on **Show branch details in selectors**
for a TTree, or **Show field details in selectors** for an RNTuple. Inspect
whether inputs are scalar, fixed-size or jagged before combining them.

For fields with optional/missing values, see [Missing values](#missing-values).

## Numeric precision

ROOT Explorer computes with 64-bit floating-point numbers, because missing
values are represented as NaN. These represent every integer up to
2⁵³ ≈ 9.0 × 10¹⁵ exactly. Larger integers are rounded to the nearest
representable value: near 1.7 × 10¹⁸, for example, representable values are 256
apart, so integers that differ by less than that can become equal. Typical
physics variables are far below this limit. Branches that can exceed it include:

- timestamps in nanoseconds since the epoch (about 1.7 × 10¹⁸);
- bit-packed time words;
- 64-bit packed detector IDs and hash keys.

For such branches, results can be silently wrong:

- a difference such as `A - B` of two nearby timestamps can be off by up to the
  spacing above, for example 0 instead of 1 ns;
- range cuts can keep or reject the wrong entries;
- event rankings can tie entries that differ;
- the plotted values themselves are rounded.

The application warns when a plotted, colour, weight or cut branch, or the
branch of an event ranking, holds integers beyond 2⁵³, and when a typed
integer cut bound cannot be represented exactly. An exported Python script prints
the warnings about branches if they apply to the plot that you export; it does not
repeat the warning about a typed cut bound.

**Workaround:** store values relative to an offset, for example nanoseconds
since the start of the run instead of since the epoch, so that they stay below
2⁵³; store packed IDs as separate fields. Then subtract or recombine as needed.

Continue with [Plotting](plotting.md).
