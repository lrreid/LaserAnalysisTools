"""
Functions for analysing camera images.

WARNING: Functions are under development and testing. They may be inconsistent with each other. 
"""


import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter

from LaserAnalysisTools.core.statistics import D4S_centroid
from LaserAnalysisTools.core.distributions import superGauss_beam_conversions_FWHM
from LaserAnalysisTools.core.rounding import find_nearest

def SuperGauss(x_data, Amp, x0, FWHM, order):		# Define function for Guassian distribution
	"""Evaluate a one-dimensional super-Gaussian intensity profile.

	Parameters
	----------
	x_data : array_like
		Positions at which to evaluate the profile.
	Amp : float
		Peak intensity.
	x0 : float
		Centre position.
	FWHM : float
		Full width at half maximum.
	order : float
		Super-Gaussian order.

	Returns
	-------
	array_like
		Super-Gaussian distribution for the given parameters.
	"""
	return Amp * np.exp(-np.log(2)*( ((4*((x_data-x0)**2)) / (FWHM**2))  )**order )

def SuperGauss_lst_sq(x_data, y_data, guess_vals, low_bound = None, high_bound = None):
    """Fit a super-Gaussian profile to one-dimensional data.

    Parameters
    ----------
    x_data : array_like
        Positions of the data samples.
    y_data : array_like
        Intensity values to fit.
    guess_vals : array_like
        Initial guesses [amplitude, centroid, FWHM, order].
    low_bound : array_like, optional
        Lower bounds for fit coefficients. Defaults are
        ``[0, min(x_data), x_data[1] - x_data[0], 1]``.
    high_bound : array_like, optional
        Upper bounds for fit coefficients. Defaults are
        ``[inf, max(x_data), 0.9 * (max(x_data) - min(x_data)), 10]``.

    Returns
    -------
    fit_line : array_like
        Fitted super-Gaussian profile evaluated at ``x_data``.
    Coeff : ndarray
        Fit coefficients [amplitude, centroid, FWHM, order].
    """

    # Define upper and lower bounds for the fit parameters. Assumes fitted function fits within the range of the data.
    if low_bound is None:
        low_bound = [0, np.min(x_data), x_data[1]-x_data[0], 1] # lower bounds for [amplitude, centroid, FWHM, order]
    if high_bound is None:
        high_bound = [np.inf, np.max(x_data), (np.max(x_data)-np.min(x_data))*0.9, 10] # upper bounds for [amplitude, centroid, FWHM, order]

    Coeff, _ = curve_fit(SuperGauss, x_data, y_data, p0=guess_vals, bounds=(low_bound, high_bound))
    fit_line = SuperGauss(x_data=x_data, Amp=Coeff[0], x0=Coeff[1], FWHM=Coeff[2], order=Coeff[3])
    
    return fit_line, Coeff


def get_with_thres(int_data, x_data, target_counts):
    """
    Find the width of a distribution by finding the points at which is crosses a defined intensity threshold.
    The data is spit either side of the peak and the threshold is found on each side. The width is then
    calculated as the difference between the two crossing points.
    This is similar to central_wavelength_thres in Spectrum_Analysis.py.


    Parameters
    ----------
    int_data : array_like
        array of intensity values
    x_data : array_like
        array of positions
    target_counts : float
        intensity of int_data at which to find the width of the distribution

    Returns
    -------
    width : float
        The width of the distribution at the specified threshold.
    x1 : float
        The position of the first crossing point.
    x2 : float
        The position of the second crossing point.
    """

    index_peak = np.where(int_data == np.max(int_data))[0][0]
    
    left_max = int_data[0:index_peak]
    right_max  = int_data[index_peak:-1]
    
    thes_ind_left  = find_nearest(left_max, target_counts)[0]
    thes_ind_right = find_nearest(right_max,  target_counts)[0] + index_peak

    width = x_data[thes_ind_right]-x_data[thes_ind_left]
    
    return width, x_data[thes_ind_left], x_data[thes_ind_right]


def SuperGauss_fit_line(lineout, init_vals = None, low_bound = None, high_bound = None, calibration: float = 1):
    """
    Apply a supergaussian fit to data with the option for a calibration from pixels to distance.
    This function is agnostic to what the calibration is.

    Parameters
    ----------
    lineout : array_like
        1D array of intensity values to fit.
    init_vals : list, optional
        List of initial (guess) values for the fit parameters [amplitude, centroid, FWHM, order], by default None.
        If None, a built-in guess will be used.
    low_bound : list, optional
        List of lower bounds for the fit parameters [amplitude, centroid, FWHM, order], by default None.
        If None, the assumed default value from SuperGauss_lst_sq will be used.
    high_bound : list, optional
        List of upper bounds for the fit parameters [amplitude, centroid, FWHM, order], by default None.
        If None, the assumed default value from SuperGauss_lst_sq will be used.
    calibration : float, optional
        Factor to convert pixel values to physical units, by default 1

    Returns
    -------
    fit : array_like
        Fitted super-Gaussian profile evaluated at pixel positions.
    Coeff : list
        List of fit coefficients [amplitude, centroid, FWHM, order].
    line_cal : array_like  
        Pixel positions converted to physical units using the calibration factor.
    sizes : list
        List containing the calculated distribution width converted from the FWHM.
        [rms_radius, d63_radius, e2_radius, one_pc_contour, clear_aperture]
    """

    pixels = np.arange(0, len(lineout), 1)

    if init_vals is None:                                                                       # If guess values for fit not provided, use automatic guesses.
        init_vals = [0.75*max(lineout), len(lineout)//2, len(lineout)//3, 4]                    # initial (guess) values for [amplitude, centroid, FWHM, order]

    fit, Coeff = SuperGauss_lst_sq(x_data=pixels, y_data=lineout, guess_vals=init_vals, low_bound=low_bound, high_bound=high_bound)
    # Coeff = [amplitude, centroid, FWHM, order]
    
    sizes = superGauss_beam_conversions_FWHM(order = Coeff[3], FWHM = Coeff[2]/calibration)

    pixels_norm = np.arange(0, len(lineout), 1) - Coeff[1]
    line_cal    = pixels_norm/calibration

    return fit, Coeff, line_cal, sizes


def SuperGauss_fit_image(image, smooth_data: bool = False, smooth_sigma: int = 5, Lineout_Bandwidth: bool = False, Lineout_depth: int = 2, init_vals_x = None, init_vals_y = None, calibration: float = 1, target_counts: int = 2, counts_rounding: int = 0):
    """
    This needs testing and updated due to updates to functions above.

    I want to update how the lineout bandwidths work so you define the total width not either side of the centroid.
    """
    
    if smooth_data is True:
        image = gaussian_filter( image, sigma = smooth_sigma) # will this cause problems? Do I want to use .copy() to copy image for smoothing but not reference it

    centroid = D4S_centroid(image)

    if Lineout_Bandwidth is True:
        x_lineout = np.sum(image[int(round(centroid[1],0)) - Lineout_depth : int(round(centroid[1],0)) + Lineout_depth+1 ,:], axis=0) / ((2*Lineout_depth)+1) # Divide normalises data back to single pixel intensity values
        y_lineout = np.sum(image[:, int(round(centroid[0],0)) - Lineout_depth : int(round(centroid[0],0)) + Lineout_depth+1], axis=1) / ((2*Lineout_depth)+1)
    else:    
        x_lineout = image[int(round(centroid[1],0)),:]
        y_lineout = image[:,int(round(centroid[0],0))]

    fit_x, x_mm, sizes_x = SuperGauss_fit_line(x_lineout, init_vals = init_vals_x, calibration = calibration)
    fit_y, y_mm, sizes_y = SuperGauss_fit_line(y_lineout, init_vals = init_vals_y, calibration = calibration)

    thres_width_x, x_low_bound, x_high_bound = get_size_from_px_intensity(int_data = x_lineout, x_data = x_mm, target_counts = target_counts, counts_rounding = counts_rounding)
    thres_width_y, y_low_bound, y_high_bound = get_size_from_px_intensity(int_data = y_lineout, x_data = y_mm, target_counts = target_counts, counts_rounding = counts_rounding)

    return fit_x, fit_y, [x_mm, y_mm], sizes_x, sizes_y, [thres_width_x, x_low_bound, x_high_bound], [thres_width_y, y_low_bound, y_high_bound]



def plot_near_field(txt_dir: str, Loop_files: bool = False, file_no=0, Save_Plots: bool = False, DPI = 150, fsize = 12):
     """
     TO DO: Write this function to analyse images and produce plots
     """

     return None