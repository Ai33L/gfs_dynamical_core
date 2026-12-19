import numpy as np


class GFSError(Exception):
    pass


def get_valid_properties(gfs_properties, prognostic_properties, property_type):
    return_dict = {}
    for name, properties in prognostic_properties.items():
        if name not in gfs_properties:
            return_dict[name] = properties
        elif "dims" in prognostic_properties.keys():
            extra_dims = set(prognostic_properties["dims"]).difference(
                ["*"] + list(gfs_properties[name]["dims"])
            )
            if len(extra_dims) != 0:
                raise GFSError(
                    "Cannot handle TendencyComponent with {} {} "
                    "that has extra dimensions {} not used by GFS".format(
                        property_type, name, extra_dims
                    )
                )
    return return_dict


def top_of_model_pressure(a_coord, b_coord):
    """The model top's pressure, read from the vertical grid.

    The top interface (the last one: levels run upward, as in climt) has
    ``b = 0``, so its pressure is its ``a`` coordinate. That is the value
    the grid was built with (``climt.get_grid(p_toa_in_Pa=...)``).
    """
    a_top = np.asarray(a_coord)[-1]
    b_top = np.asarray(b_coord)[-1]
    if np.any(b_top != 0):
        raise GFSError(
            "The top interface's b coordinate is {}, not 0: the grid has no "
            "fixed model-top pressure".format(b_top))
    a_top = np.unique(a_top)
    if a_top.size != 1:
        raise GFSError("The model top's pressure varies across columns: {}".format(a_top))
    return float(a_top[0])
