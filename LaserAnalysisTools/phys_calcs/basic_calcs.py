"""
Basic geometric calculations.
"""

import numpy as np
from scipy.constants import pi
from LaserAnalysisTools.core.unit_conversions import magnitude_conversion, magnitude_conversion_area


def area_circle(diameter, dia_unit: str = "milli", area_unit: str = "centi"):
    """
    Calculate the area of a circle.

    Parameters
    ----------
    diameter : float
        Diameter of the circle.
    dia_unit : str, optional
        Order of magnitude of the diameter unit, by default "milli".
    area_unit : str, optional
        Order of magnitude of the area unit, by default "centi".

    Returns
    -------
    float
        Area of the circle in the requested area unit.
    """
    diameter_SI = magnitude_conversion(diameter, dia_unit, "", reciprocal_units = False)

    area = pi * (diameter_SI*0.5)**2
    return magnitude_conversion_area(area, "", area_unit, reciprocal_units = False)



def area_circle_projection(diameter, angle_deg, dia_unit: str = "milli", area_unit: str = "centi"):
    """
    Calculate the projected area of a circle viewed at an angle.

    Parameters
    ----------
    diameter : float
        Diameter of the circle.
    angle_deg : float
        Angle of projection from the normal in degrees.
    dia_unit : str, optional
        Order of magnitude of the diameter unit, by default "milli".
    area_unit : str, optional
        Order of magnitude of the area unit, by default "centi".

    Returns
    -------
    float
        Projected area in the requested area unit.
    """
    diameter_SI = magnitude_conversion(diameter, dia_unit, "", reciprocal_units = False)
    
    angle_rad   = angle_deg * (pi/180)
    dia_project = diameter_SI / np.cos(angle_rad)
    area        = pi * (diameter_SI*0.5) * (dia_project*0.5)
    
    return magnitude_conversion_area(area, "", area_unit, reciprocal_units = False)



def draw_elipse(centre_x, centre_y, radius_x, radius_y, n_points):
    """
    Generate Cartesian coordinates for an ellipse.

    Parameters
    ----------
    centre_x : float
        Horizontal coordinate of the ellipse centre.
    centre_y : float
        Vertical coordinate of the ellipse centre.
    radius_x : float
        Horizontal radius of the ellipse.
    radius_y : float
        Vertical radius of the ellipse.
    n_points : int
        Number of points used to draw the ellipse.

    Returns
    -------
    points_x : numpy.ndarray
        Horizontal coordinates of the ellipse points.
    points_y : numpy.ndarray
        Vertical coordinates of the ellipse points.
    """
    theta    = np.linspace( 0 , 2 * np.pi , n_points )
    points_x = centre_x + (radius_x * np.cos( theta ))
    points_y = centre_y + (radius_y * np.sin( theta ))

    return points_x, points_y