"""Standalone code generation for persisted ROOT histogram plots."""

from __future__ import annotations

from ..analysis.fitting import FitConfig
from ..io.histograms import read_histogram
from .codegen import allow_any_output_encoding, fit_summary_lines, print_result_section
from .histograms import (
    HistogramPlotSpec,
    draw_persisted_fit,
    fit_persisted_histogram,
    render_histogram_data,
)
from .sourcegen import bundle_python_source, literal_dataclass_types, python_source_literal


def generate_histogram_plot_code(spec: HistogramPlotSpec) -> str:
    """Vendor only selected ROOT histogram I/O and rendering helpers."""
    roots = [HistogramPlotSpec, read_histogram, render_histogram_data]
    if spec.fit_config is not None:
        roots.extend(
            [
                FitConfig,
                fit_persisted_histogram,
                draw_persisted_fit,
                allow_any_output_encoding,
                print_result_section,
                fit_summary_lines,
            ]
        )
    helpers = bundle_python_source(*roots, *literal_dataclass_types(spec)).rstrip()
    return (
        '"""Standalone ROOT histogram exported by ROOT Explorer."""\n\n'
        f"{helpers}\n\n"
        f"PLOT = {python_source_literal(spec)}\n\n\n"
        "def main() -> None:\n"
        "    data = read_histogram(PLOT.root_path, PLOT.object_path)\n"
        + (
            "    allow_any_output_encoding()\n"
            "    result = fit_persisted_histogram(data, PLOT.fit_config, per_unit=PLOT.fit_per_unit)\n"
            "    warnings = []\n"
            "    figure = render_histogram_data(\n"
            "        data, PLOT.style, PLOT.labels, per_unit=PLOT.fit_per_unit, warnings=warnings\n"
            "    )\n"
            "    draw_persisted_fit(figure, data, result, per_unit=PLOT.fit_per_unit)\n"
            "    for warning in warnings:\n"
            "        print(f'ROOT Explorer warning: {warning}')\n"
            "    print_result_section('Histogram fit', fit_summary_lines(result))\n"
            if spec.fit_config is not None
            else "    render_histogram_data(data, PLOT.style, PLOT.labels)\n"
        )
        + "    plt.show()\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
