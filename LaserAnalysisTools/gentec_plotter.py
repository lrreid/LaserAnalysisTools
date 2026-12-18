"""
Functions to read and plot data from gentec power and energy meters
"""

from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt

from LaserAnalysisTools.plt_tools.plot_limits import plt_limits
from LaserAnalysisTools.core.unit_conversions import magnitude_conversion, get_order_letter
from LaserAnalysisTools.core.statistics import w_std


def _unit_from_text(text, allow_trailing=False):
    """Extract a trailing unit from a header name or value."""
    if not text:
        return None

    match = re.search(r"[\[(]([^)\]]+)[)\]]\s*$", str(text))
    if match:
        return match.group(1).strip()

    if allow_trailing:
        match = re.search(r"\b([A-Za-z]+(?:/[A-Za-z]+)?|\u00b0[CFA])\s*$", str(text).strip())
        if match:
            return match.group(1).strip()
    return None


def _header_unit(headers, quantity):
    """Find a time or measurement unit in Gentec metadata headers."""
    quantity = quantity.lower()
    for name, value in headers.items():
        name_lower = name.lower()
        if quantity in name_lower and "unit" in name_lower:
            unit = _unit_from_text(value, allow_trailing=True)
            if unit:
                return unit

    for name in ("Time Unit", "Measurement Unit", "Units"):
        if name in headers:
            unit = _unit_from_text(headers[name], allow_trailing=True)
            if unit:
                return unit

    return None


def extract_gentec_headers_and_data(txt_file):
    """
    Extract the metadata headers and measurement data from a Gentec text file.

    Parameters
    ----------
    txt_file : str or os.PathLike
        Path to a Gentec laser power or energy meter acquisition file.

    Returns
    -------
    headers : dict
        Metadata before the Gentec separator, with header names as keys and
        their text values as strings.
    data : dict
        Measurement columns as NumPy arrays. The Index column is an integer
        array, while time and Measurement are floating-point arrays.

    Raises
    ------
    FileNotFoundError
        If ``txt_file`` does not exist.
    ValueError
        If no column header or valid measurement rows can be found.
    """
    path = Path(txt_file)
    if not path.is_file():
        raise FileNotFoundError("Gentec data file not found: %s" % path)

    headers = {}
    data_header = None
    data_lines = []
    seen_separator = False

    with path.open("r", encoding="utf-8-sig") as txt:
        for line in txt:
            line = line.rstrip("\r\n")

            if not seen_separator:
                if line and set(line) == {"_"}:
                    seen_separator = True
                    continue

                if ":" in line:
                    name, value = line.split(":", 1)
                    headers[name.strip()] = value.strip()
                continue

            if not line:
                continue

            if data_header is None:
                data_header = line.split("\t")
                if len(data_header) == 1:
                    data_header = line.split()
                continue

            data_lines.append(line)

    if data_header is None:
        raise ValueError("No measurement column header found in %s" % path)

    column_names = [name.strip() for name in data_header]
    for column_name in column_names:
        column_lower = column_name.lower()
        unit = _unit_from_text(column_name)
        if unit and column_lower.startswith("time"):
            headers.setdefault("Time Unit", unit)
        elif unit and (column_lower.startswith("measurement") or column_lower.startswith("energy")):
            headers.setdefault("Measurement Unit", unit)

    index = []
    time = []
    measurement = []

    for line in data_lines:
        fields = line.split("\t")
        if len(fields) == 1:
            fields = line.split()

        if len(fields) != len(column_names):
            continue

        try:
            row = {name: value.strip() for name, value in zip(column_names, fields)}
            index.append(int(float(row["Index"])))
            time.append(float(row["time"]))
            measurement.append(float(row["Measurement"]))
        except (KeyError, ValueError):
            continue

    if not index:
        raise ValueError("No valid measurement rows found in %s" % path)

    data = {
        "Index": np.asarray(index, dtype=int),
        "time": np.asarray(time, dtype=float),
        "Measurement": np.asarray(measurement, dtype=float),
    }
    return headers, data


def read_gentec_file(txt_file):
    """
    Read metadata and measurement data from a Gentec acquisition file.

    This is a descriptive alias for
    :func:`extract_gentec_headers_and_data`.
    """
    return extract_gentec_headers_and_data(txt_file)


def plot_gentec_file(txt_file, x_axis="time", M_unit: str = "milli", measurement_round=1, plt_title: str = None, Save_Plots: bool = False, save_path=None, dpi=150, fsize=12):
    """
    Plot measurement data from a Gentec acquisition file.

    TODO: modify txt_file and save_path to accept the same way I handle paths in other functions. Current method works well for testing purposes.

    Parameters
    ----------
    txt_file : str or os.PathLike
        Path to a Gentec laser power or energy meter acquisition file.
    x_axis : {"time", "index"}, optional
        Column to use for the horizontal axis.
    M_unit : str, optional
        Order of magnitude prefix for the measurement axis, by default
        ``"milli"``.
    measurement_round : float, optional
        Step used to round the measurement axis limits, by default 5 in the
        selected measurement units.
    plt_title : str, optional
        Custom plot title. If ``None``, use the input filename without its
        extension.
    Save_Plots : bool, optional
        Whether to save the plot as an image file.
    save_path : str or os.PathLike, optional
        Output image path. If omitted, the plot is displayed interactively.
    dpi : int, optional
        Resolution for a saved plot.
    fsize : int, optional
        Base font size for the plot title and axis labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created Matplotlib figure.
    ax : matplotlib.axes.Axes
        The Matplotlib axes containing the plotted data.

    Raises
    ------
    ValueError
        If ``x_axis`` is not "time" or "index".
    """
    if Save_Plots is True:
        from matplotlib import use
        use("Agg")

    x_axis = x_axis.lower()                             # Ensure x_axis is lowercase so Time or Index can be used as input
    if x_axis not in ("time", "index"):
        raise ValueError("x_axis must be either 'time' or 'index'")

    headers, data = read_gentec_file(txt_file)          # Get data from file

    x_values = data["time"] if x_axis == "time" else data["Index"]
    time_unit = _header_unit(headers, "time")
    if time_unit is None:
        time_unit = "s"
    x_label = "Time (%s)" % time_unit if x_axis == "time" else "Index"

    measurement_values = magnitude_conversion(data["Measurement"], "", M_unit)
    measurement_prefix = get_order_letter(M_unit, return_mu=True)

    measurement_unit = _header_unit(headers, "measurement")
    if measurement_unit is None:
        measurement_unit = _header_unit(headers, "energy")
    if measurement_unit is None:
        mode = headers.get("Mode", "").lower()
        measurement_unit = "W" if mode == "power" else "J" if mode == "energy" else None
    
    average_measurement, standard_deviation = w_std(measurement_values, None)
    stability             = (standard_deviation/average_measurement)*100
    measurement_unit_full = "%s%s" % (measurement_prefix, measurement_unit)

    measurement_label = headers.get("Mode", "Measurement")
    if measurement_unit:
        measurement_label = "%s (%s%s)" % (measurement_label, measurement_prefix, measurement_unit)

    if plt_title is None:                   # if a plot title is not defined, choose the name of the text file
        plt_title = Path(txt_file).stem

    # Get plot limits for x and y axes
    plt_min, plt_max = plt_limits(x_values, 1)
    measurement_min, measurement_max = plt_limits(measurement_values, measurement_round)

    # Do plotting
    fig, ax = plt.subplots(dpi=dpi)
    plt.plot(x_values, measurement_values, ".", color="dodgerblue", label="Measurement")
    plt.plot([np.min(x_values), np.max(x_values)], [average_measurement, average_measurement],
             "-", linewidth=2, color="firebrick", label="Mean: %0.3f %s\nStd dev: %0.2f%%" % (
                 np.round(average_measurement, 3), measurement_unit_full, np.round(stability, 2)))
    ax.set_title(plt_title, fontsize=fsize)
    ax.set_xlabel(x_label, fontsize=fsize)
    ax.set_ylabel(measurement_label, fontsize=fsize)
    ax.tick_params(labelsize=fsize - 2)
    ax.grid(True)
    plt.axis([plt_min, plt_max, measurement_min, measurement_max])
    ax.legend(loc="best", prop={"size": fsize - 4})
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    elif Save_Plots is True:
        default_save_path = Path(txt_file).with_name(Path(txt_file).stem + "_Analysed_LAT.png")
        fig.savefig(default_save_path, dpi=dpi)
    else:
        plt.show()

    return fig, ax
