import os
from collections.abc import Iterable
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
dark_pallete = {
    "blue": (0.0, 0.10980392156862745, 0.4980392156862745),
    "orange": (0.6941176470588235, 0.25098039215686274, 0.050980392156862744),
    "green": (0.07058823529411765, 0.44313725490196076, 0.10980392156862745),
    "red": (0.5490196078431373, 0.03137254901960784, 0.0),
    "magenta": (218 / 255, 12 / 255, 147 / 255),
}

def deep_get(obj: Dict[str, Any] | List[Any] | Any, keys: str, default: Any = None):
    """
    Function that searches an (nested) python object and extract the item at the end of
    the key chain. Keys are provided as one string and seperated by ".".

    Args:
        obj (Dict[str,Any]|List[Any]|Any): Object from which the (nested) keys
        are extracted
        keys (str): Keys to extract. Chain of keys should be seperated by ".". Integers
        to get list items will be converted from string.
        default (dict, optional): Default return if key is not found. Defaults to {}.

    Returns:
        d (Any): Element that is extracted
    """
    if default is None:
        default = {}
    d = obj
    for key in keys.split("."):
        if isinstance(d, dict):
            d = d.get(key, default)
        elif isinstance(d, (list, np.ndarray, tuple)):
            d = d[int(key)]
        elif isinstance(d, object):
            d = getattr(d, key, default)
        else:
            raise KeyError(f"Subtype is not implemented for extraction: '{type(d)}'")

        if not isinstance(d, np.ndarray) and d == default:
            print(f"\nKey: '{key}' not found! Return default!\n")

    return d


def plot_data(
    datas: List[List[List]],
    labels: List[str] = [],
    colors: List[str] = [],
    sns_context: str = "poster",
    save_path: str = "",
    label_size: int = 24,
    data_kwargs: List[Dict[str, Any]] = [],
    fig_kwargs: Dict[str, Any] = {},
    set_kwargs: Dict[str, Any] = {},
    ax_kwargs: Dict[str, Any] = {},
    legend_kwargs: Dict[str, Any] = {},
):
    """
    Plot data function.

    This function plots data using matplotlib and seaborn libraries.

    Parameters:
    - datas (List[List[List]]): A list of data to be plotted. Each element in the list represents a separate dataset. Each dataset is a list of two or four elements.
                                If the dataset has two elements, it represents x and y values. If the dataset has four elements, it represents x, y, x error, and y error values.
                                If the dataset has two elemenets and the y value contains sublists, it represents x, y_upper, y_lower
    - labels (List[str], optional): A list of labels for each dataset. Default is an empty list.
    - colors (List[str], optional): A list of colors for each dataset. Default is an empty list.
    - sns_context (str, optional): The seaborn plot context. Default is "poster".
    - save_path (str, optional): The path to save the plot. Default is an empty string.
    - label_size (int, optional): The font size of the labels. Default is 24.
    - data_kwargs (List[Dict[str,Any]], optional): A list of dictionaries containing additional keyword arguments for each dataset. Default is an empty list.
    - fig_kwargs (Dict[str,Any], optional): A dictionary containing additional keyword arguments for the figure. Default is an empty dictionary.
    - set_kwargs (Dict[str,Any], optional): A dictionary containing additional keyword arguments for setting properties of the axes. Default is an empty dictionary.
    - ax_kwargs (Dict[str,Any], optional): A dictionary containing additional keyword arguments for the axes. Default is an empty dictionary.
    - legend_kwargs (Dict[str,Any], optional): A dictionary containing additional keyword arguments for the legend. Default is an empty dictionary.

    Returns:
    None
    """

    # Set seaborn plot contect
    sns.set_context(sns_context)

    # Define inital figure kwargs
    if not fig_kwargs:
        fig_kwargs = {"figsize": (6.6, 4.6)}

    # Define initial legend kwargs
    if not legend_kwargs:
        legend_kwargs = {"fontsize": 12}

    # Provide inital colors
    if not colors:
        colors = sns.color_palette("tab10", n_colors=len(datas))

    # Predefine labels
    if not labels:
        labels = ["" for _ in datas]

    # If no data kwars are presented
    if not data_kwargs:
        data_kwargs = [{} for _ in datas]

    if not len(labels) == len(colors) == len(data_kwargs) == len(datas):
        if len(labels) != len(datas):
            raise TypeError("Provided labels do not have the same lenght as the data!")
        elif len(colors) != len(datas):
            raise TypeError("Provided colors do not have the same lenght as the data!")
        else:
            raise TypeError(
                "Provided data kwargs do not have the same lenght as the data!"
            )

    # Create figure and ax object
    fig, ax = plt.subplots(**fig_kwargs)

    # Add label size to set kwargs and apply them
    for key, item in set_kwargs.items():
        if isinstance(item, dict):
            deep_get(ax, f"set_{key}", lambda x: None)(**item)
        elif key in ["xlabel", "ylabel", "title"]:
            deep_get(ax, f"set_{key}", lambda x: None)(
                **{key: item, "fontsize": label_size}
            )
        else:
            deep_get(ax, f"set_{key}", lambda x: None)(item)

    # Apple direct ax kwargs
    for key, value in ax_kwargs.items():
        if isinstance(value, dict):
            deep_get(ax, key, lambda x: None)(**value)
        else:
            deep_get(ax, key, lambda x: None)(value)

    for data, label, color, kwargs in zip(datas, labels, colors, data_kwargs):
        error = True if len(data) == 4 else False
        # Fill is used when the y data has a np.array/list with two dimensions
        fill = (isinstance(data[1], np.ndarray) and data[1].ndim == 2) or (
            isinstance(data[1], list)
            and all(isinstance(sublist, Iterable) for sublist in data[1])
        )

        if fill:
            d_kwargs = {"facecolor": color, "alpha": 0.3, "label": label, **kwargs}
            ax.fill_between(data[0], data[1][0], data[1][1], **d_kwargs)

        elif error:
            d_kwargs = {
                "elinewidth": mpl.rcParams["lines.linewidth"] * 0.7
                if "linewidth" not in kwargs.keys()
                else kwargs["linewidth"] * 0.7,
                "capsize": mpl.rcParams["lines.linewidth"] * 0.7
                if "linewidth" not in kwargs.keys()
                else kwargs["linewidth"] * 0.7,
                "label": label,
                "color": color,
                **kwargs,
            }

            ax.errorbar(data[0], data[1], xerr=data[2], yerr=data[3], **d_kwargs)

        else:
            d_kwargs = {"label": label, "color": color, **kwargs}

            ax.plot(data[0], data[1], **d_kwargs)

    # Plot legend if any label provided
    if any(labels):
        ax.legend(**legend_kwargs)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
    plt.show()
    plt.close()

    return


"""
############################################


############################################

SAMIRS FANCY PLOTTING FUNS

############################################


############################################
"""

def plot_modelMF(modelMF,X_data,y_data,X_data_test,y_data_test,save=True,savepath=""):
    #a_test, b_test = gn.predict(X_data_test)
    #a_test = np.squeeze(a_test)
    
    X_dataC = X_data
    y_dataC,b = modelMF.predict(X_data)
    a_test,b_test = modelMF.predict(X_data_test)
    
    y_data = np.squeeze(y_dataC)
    y_data_test = np.squeeze(y_data_test)
    a_test_exp = np.exp(a_test)
    y_data_test_exp = np.exp(y_data_test)
    
    pred_error = np.mean(np.abs(a_test - y_data_test) / np.abs(y_data_test)) * 100
    pred_error_exp = (
        np.mean(np.abs(a_test_exp - y_data_test_exp) / np.abs(y_data_test_exp)) * 100
    )
    
    # x is temperature, composition, fidelity
    # y is log(viscosity)
    idx_sim = X_dataC[:, -1] == 0.0
    idx_exp = X_dataC[:, -1] == 1.0
    
    x_sim = X_dataC[idx_sim]
    x_exp = X_dataC[idx_exp]
    y_sim = y_data[idx_sim]
    y_exp = y_data[idx_exp]
    
    
    set_kwargs = {
        "xlabel": r"x$_\mathrm{water}$",
        "ylabel": r"ln ($\mathrm{\eta}$ / mPa.s)",
        "xticks": [0.0, 0.25, 0.5, 0.75, 1.0],
        "xticklabels": ["0", "0.25", "0.5", "0.75", "1"],
        "xlim": [-0.01, 1.01],
    }
    
    
    ax_kwargs = {
        "tick_params": {
            "which": "both",
            "right": True,
            "direction": "in",
            "width": 2,
            "length": 6,
            "pad": 8,
            "labelsize": 16,
        },
    }
    
    datas = [
        [x_exp[:, 1], y_exp],  # training experimental
        [x_sim[:, 1], y_sim],  # training simulation
    ]
    labels = ["Training (experimental)", "Training (simulation)"]
    colors = [dark_pallete["magenta"], dark_pallete["blue"]]
    
    data_kwargs = [
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.5},
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.5},
    ]

    if save:
        saver = savepath + "eyringMF_log_train.pdf"   
    else:
        saver = ""          
    plot_data(
        datas=datas,
        colors=colors,
        labels=labels,
        sns_context="poster",
        save_path=saver,
        data_kwargs=data_kwargs,
        set_kwargs=set_kwargs,
        ax_kwargs=ax_kwargs,
        fig_kwargs={"figsize": (6.6, 4.6)},
        legend_kwargs={"fontsize": 14, "frameon": False, "loc": "lower left"},
        label_size=18,
    )
    
    
    datas = [
        [X_data_test[:, 1], y_data_test],  # test data experimental
        [X_data_test[:, 1], a_test],  # prediction on test data
    ]
    
    colors = [(0.4, 0.4, 0.4)] + [dark_pallete["magenta"]]
    
    labels = ["Test (experimental)", "Prediction"]
    
    data_kwargs = [
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.3},
        {"linestyle": "none", "marker": "x", "linewidth": 2, "markersize": 8},
    ]

    if save:
        saver = savepath + "eyringMF_log_pred.pdf"   
    else:
        saver = ""             
    plot_data(
        datas=datas,
        colors=colors,
        labels=labels,
        sns_context="poster",
        save_path=saver,
        data_kwargs=data_kwargs,
        set_kwargs=set_kwargs,
        ax_kwargs=ax_kwargs,
        fig_kwargs={"figsize": (6.6, 4.6)},
        legend_kwargs={"fontsize": 14, "frameon": False, "loc": "lower left"},
        label_size=18,
    )
    
    print(f"pred error in real space (not logartihm): {pred_error_exp:.2f}%")


    X_dataC = X_data
    y_dataC,b = modelMF.predict_subspace(X_data)
    a_test,b_test = modelMF.predict_subspace(X_data_test)
    
    y_data = np.squeeze(y_dataC)
    y_data_test = np.squeeze(y_data_test)
    a_test = np.squeeze(a_test)
    y_data_test = modelMF.transform_to_subspace(X_data_test,y_data_test)
    
    # x is temperature, composition, fidelity
    # y is log(viscosity)
    idx_sim = X_dataC[:, -1] == 0.0
    idx_exp = X_dataC[:, -1] == 1.0
    
    x_sim = X_dataC[idx_sim]
    x_exp = X_dataC[idx_exp]
    y_sim = y_data[idx_sim]
    y_exp = y_data[idx_exp]

    try:
        modelMF.dGmax
        ylabel = r"$G_{\mathrm{E,res}}^\ddagger$ / kJ mol$^{-1}$"
    except:
        ylabel = r"$G_{\mathrm{E}}^\ddagger$ / kJ mol$^{-1}$"
    
    set_kwargs = {
        "xlabel": r"x$_\mathrm{water}$",
        "ylabel": ylabel,
        "xticks": [0.0, 0.25, 0.5, 0.75, 1.0],
        "xticklabels": ["0", "0.25", "0.5", "0.75", "1"],
        "xlim": [-0.01, 1.01],
    }
    
    ax_kwargs = {
        "tick_params": {
            "which": "both",
            "right": True,
            "direction": "in",
            "width": 2,
            "length": 6,
            "pad": 8,
            "labelsize": 16,
        },
    }

    datas = [
        [x_exp[:, 1], y_exp/1000],  # training experimental
        [x_sim[:, 1], y_sim/1000],  # training simulation
    ]
    labels = ["Training (experimental)", "Training (simulation)"]
    colors = [dark_pallete["magenta"], dark_pallete["blue"]]
    
    data_kwargs = [
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.5},
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.5},
    ]

    if save:
        saver = savepath + "eyringMF_sub_train.pdf"   
    else:
        saver = ""        
    plot_data(
        datas=datas,
        colors=colors,
        labels=labels,
        sns_context="poster",
        save_path=saver,
        data_kwargs=data_kwargs,
        set_kwargs=set_kwargs,
        ax_kwargs=ax_kwargs,
        fig_kwargs={"figsize": (6.6, 4.6)},
        legend_kwargs={"fontsize": 14, "frameon": False, "loc": "lower center"},
        # legend_kwargs={"fontsize": 14, "frameon": False, "loc": "upper left"},
        label_size=18,
    )
    
    
    datas = [
        [X_data_test[:, 1], y_data_test/1000],  # test data experimental
        [X_data_test[:, 1], a_test/1000],  # prediction on test data
    ]
    
    colors = [(0.4, 0.4, 0.4)] + [dark_pallete["magenta"]]
    
    labels = ["Test (experimental)", "Prediction"]
    
    data_kwargs = [
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.3},
        {"linestyle": "none", "marker": "x", "linewidth": 2, "markersize": 8},
    ]

    if save:
        saver = savepath + "eyringMF_sub_pred.pdf"   
    else:
        saver = ""
    plot_data(
        datas=datas,
        colors=colors,
        labels=labels,
        sns_context="poster",
        save_path=saver,
        data_kwargs=data_kwargs,
        set_kwargs=set_kwargs,
        ax_kwargs=ax_kwargs,
        fig_kwargs={"figsize": (6.6, 4.6)},
        legend_kwargs={"fontsize": 14, "frameon": False, "loc": "lower center"},
        # legend_kwargs={"fontsize": 14, "frameon": False, "loc": "upper left"},
        label_size=18,
    )
    
    return 1

def plot_modelGN(modelGN,X_data,y_data,save=True,savepath="",what=""):
   
    msize=8 
    mwidth = 2
    fsize=16
    alpha=0.7
    lsize = 2    
    framewidth = 3

    ylim = [ np.min( y_data )-1.25, np.max( y_data )+0.25 ]
    #ylim = [ round(x,0) for x in ylim ]
    xlim = [-0.05,1.05]
    
    a,b = modelGN.predict(X_data)

    a = np.squeeze(a)
    y_data = np.squeeze(y_data)

    a_exp = np.exp(a)
    y_data_exp = np.exp(y_data)

    pred_error_exp = np.mean( np.abs( a_exp - y_data_exp )/ np.abs(y_data_exp) )*100

    print(f"pred error in real space (not logartihm): {pred_error_exp:.2f}%")

    ####################

    set_kwargs = {
        "xlabel": r"x$_\mathrm{water}$",
        "ylabel": r"ln ($\mathrm{\eta}$ / mPa.s)",
        "xticks": [0.0, 0.25, 0.5, 0.75, 1.0],
        "xticklabels": ["0", "0.25", "0.5", "0.75", "1"],
        "xlim": [-0.01, 1.01],
    }
    
    
    ax_kwargs = {
        "tick_params": {
            "which": "both",
            "right": True,
            "direction": "in",
            "width": 2,
            "length": 6,
            "pad": 8,
            "labelsize": 16,
        },
    }
    
    datas = [
        [X_data[:,1], y_data],  # training experimental
        [X_data[:,1], a],  # training simulation
    ]

    colors = [(0.4, 0.4, 0.4)] + [dark_pallete["magenta"]]

    lab0_add = what.replace(" ","").title()
    labels = [lab0_add+" (experimental)", "Prediction"]
    
    data_kwargs = [
        {"linestyle": "none", "marker": "o", "markersize": 8, "alpha": 0.3},
        {"linestyle": "none", "marker": "x", "linewidth": 2, "markersize": 8},
    ]
    
    if save:
        saver = savepath + "modelGN_log.pdf"   
    else:
        saver = ""
    plot_data(
        datas=datas,
        colors=colors,
        labels=labels,
        sns_context="poster",
        save_path=saver,
        data_kwargs=data_kwargs,
        set_kwargs=set_kwargs,
        ax_kwargs=ax_kwargs,
        fig_kwargs={"figsize": (6.6, 4.6)},
        legend_kwargs={"fontsize": 14, "frameon": False, "loc": "lower left"},
        label_size=18,
    )
    
    ###################
    return 1  
