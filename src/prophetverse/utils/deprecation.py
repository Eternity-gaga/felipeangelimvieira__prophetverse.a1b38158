"""Utilities to handle deprecation."""

import warnings


def deprecation_warning(obj_name, current_version, extra_message=''):
    """
    Generate a deprecation warning for an object.

    Parameters
    ----------
        obj_name (str): The name of the object to be deprecated.
        current_version (str): The current version in the format 'major.minor.patch'.

    Returns
    -------
        str: A deprecation warning message.
    """
    message = f"{obj_name} is deprecated as of version {current_version}."
    if extra_message:
        message += f" {extra_message}"
    return message
