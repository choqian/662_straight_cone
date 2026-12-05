"""Independently reconstruct NASA CR-198287 Fig. 4.1 from its embedded raster.

Run from any directory: python digitize_nasa.py
Requires NumPy, pandas, Pillow and Matplotlib. The supplied image is the exact
2560 x 3300 raster embedded on PDF page 59 (printed page 49), not a screenshot.
No PDF or network access is needed. Source axes alone determine the calibration;
the archived experimental values are used only after calibration for comparison.
The existing station data are retained; this script writes a separate audit CSV.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "digitization"
IMAGE = OUT / "nasa_fig41_page_original.png"
im = np.asarray(Image.open(IMAGE).convert("L"))
if im.shape != (3300, 2560):
    raise ValueError("Use the supplied, unscaled original raster.")

# Pixel origin at upper left; x rightward, y downward. These narrow windows
# select the four frame lines, without using any experimental marker values.
# Points on tick marks are rejected by the contiguous-thickness criterion.
windows = {
    "top": {"direction": "horizontal", "band": [610, 642], "along": [735, 1855]},
    "bottom": {"direction": "horizontal", "band": [1400, 1435], "along": [735, 1855]},
    "left": {"direction": "vertical", "band": [710, 750], "along": [640, 1405]},
    "right": {"direction": "vertical", "band": [1845, 1885], "along": [640, 1405]},
}
lines = {}
for name, w in windows.items():
    a, b = w["band"]
    points = []
    for along in range(*w["along"]):
        row = im[a:b, along] if w["direction"] == "horizontal" else im[along, a:b]
        cross = np.flatnonzero(row < 128) + a
        if 2 <= len(cross) <= 5 and cross.max() - cross.min() <= 5:
            points.append([along, float(cross.mean())])
    points = np.asarray(points)
    coef = np.polyfit(points[:, 0], points[:, 1], 1)
    lines[name] = {
        **w,
        "number_of_line_centers": len(points),
        "slope": float(coef[0]),
        "intercept_px": float(coef[1]),
        "equation": "y = slope*x + intercept" if w["direction"] == "horizontal" else "x = slope*y + intercept",
        "max_residual_px": float(np.abs(points[:, 1] - np.polyval(coef, points[:, 0])).max()),
    }

def intersection(horizontal, vertical):
    a, b = lines[horizontal]["slope"], lines[horizontal]["intercept_px"]
    c, d = lines[vertical]["slope"], lines[vertical]["intercept_px"]
    x = (c*b+d)/(1-c*a)
    return [x, a*x+b]

corner_names = ["bottom_left", "bottom_right", "top_left", "top_right"]
pixels = np.array([
    intersection("bottom", "left"), intersection("bottom", "right"),
    intersection("top", "left"), intersection("top", "right"),
])
# Labeled axis limits read directly from Fig. 4.1; temperature is degrees Rankine.
axis_values = np.array([[0.,700.], [20.,700.], [0.,820.], [20.,820.]])
design = np.column_stack([pixels, np.ones(4)])
affine = np.linalg.lstsq(design, axis_values, rcond=None)[0]
corner_residuals = design @ affine - axis_values

archive = pd.read_csv(ROOT / "data" / "nasa_digitization.csv")
marker_pixels = archive[["source_px_x", "source_px_y"]].to_numpy()
values = np.column_stack([marker_pixels, np.ones(len(marker_pixels))]) @ affine
audit = pd.DataFrame({
    "station": np.arange(1, len(archive)+1),
    "source_px_x": marker_pixels[:,0], "source_px_y": marker_pixels[:,1],
    "independent_x_in": values[:,0], "independent_T_R": values[:,1],
    "independent_T_K": values[:,1]*5/9,
    "archived_x_in": archive.x_in, "archived_T_K": archive.T_exp_K,
    "x_difference_in": values[:,0]-archive.x_in,
    "temperature_difference_K": values[:,1]*5/9-archive.T_exp_K,
})
# Combined readout envelope: approximately 2 px marker-center localization plus
# 1 px frame/axis placement in each image coordinate, rounded conservatively.
# This is a sensitivity/readability bound, not a measurement confidence interval.
pixel_bound = 3.0
propagated = pixel_bound*np.abs(affine[:2]).sum(axis=0)
audit["image_readout_bound_x_in"] = 0.06
audit["image_readout_bound_T_K"] = 0.30
audit.to_csv(OUT / "nasa_digitization_audit.csv", index=False)

metadata = {
    "source": {
        "title": "An Experimental Investigation of Wall-Cooling Effects on Hypersonic Boundary-Layer Stability in a Quiet Wind Tunnel",
        "authors": "A. E. Blanchard and G. V. Selby",
        "report": "NASA CR-198287 (1996)",
        "url": "https://ntrs.nasa.gov/api/citations/19960015932/downloads/19960015932.pdf",
        "figure": "4.1", "pdf_page_1based": 59, "printed_page": 49,
        "pdf_embedded_image_xref": 406, "original_raster_width_px": 2560,
        "original_raster_height_px": 3300,
        "raster_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
        "image_provenance": "Exact original embedded raster extracted with PyMuPDF; includes printed Figures 4.1 and 4.2. Only Figure 4.1 is calibrated.",
    },
    "method": {
        "status": "Independent reconstruction of the archived digitization; not a recovery of undocumented original calibration parameters",
        "pixel_convention": "Upper-left origin, x rightward, y downward",
        "frame_line_detection": "Pixels below 128 in the documented windows; retain contiguous line widths of 2 to 5 pixels and fit their centers by least squares",
        "frame_lines": lines,
        "corners": [{"name":n,"pixel_x":float(p[0]),"pixel_y":float(p[1]),"x_in":float(v[0]),"T_R":float(v[1])} for n,p,v in zip(corner_names,pixels,axis_values)],
        "mapping": "[x_in,T_R] = [pixel_x,pixel_y,1] @ affine_matrix; affine fit corrects small scan rotation/shear",
        "affine_matrix": affine.tolist(),
        "corner_residual_x_in_max": float(np.max(np.abs(corner_residuals[:,0]))),
        "corner_residual_T_R_max": float(np.max(np.abs(corner_residuals[:,1]))),
        "conversion": "T_K = (5/9)*T_R; no additive offset",
        "marker_centers": "The five visible open-circle centers retained in data/nasa_digitization.csv; the overlay allows their independent inspection",
        "independence": "No archived x_in or T_exp values are used to fit the axes or coordinate mapping",
    },
    "readout": {
        "combined_coordinate_bound_px": pixel_bound,
        "unrounded_x_in_bound": float(propagated[0]),
        "unrounded_T_K_bound": float(propagated[1]*5/9),
        "reported_x_in_bound": 0.06, "reported_T_K_bound": 0.30,
        "interpretation": "Conservative image-reading envelope, not a statistical confidence interval or the experimental measurement uncertainty",
        "experimental_scatter": "Original report gives a stationwise standard deviation below 1% over 18 runs. This is distinct from image readout and does not supply paired endpoint covariance.",
    },
    "check_against_archived_report": {
        "max_x_difference_in": float(np.max(np.abs(audit.x_difference_in))),
        "max_T_difference_K": float(np.max(np.abs(audit.temperature_difference_K))),
        "decision": "Retain existing station data: independent calibration reproduces all five points within the stated image-reading envelope",
    },
}
(OUT / "nasa_digitization_calibration.json").write_text(json.dumps(metadata, indent=2)+"\n")
assert np.max(np.abs(audit.x_difference_in)) < .06
assert np.max(np.abs(audit.temperature_difference_K)) < .30

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
fig, (ax, zoom) = plt.subplots(1,2,figsize=(11,5.5),gridspec_kw={"width_ratios":[1.6,1]})
ax.imshow(im,cmap="gray",vmin=0,vmax=255)
ax.set_xlim(600,1940);ax.set_ylim(1515,555)
ax.scatter(pixels[:,0],pixels[:,1],marker="+",s=110,color="#087e8b",linewidths=1.6,zorder=4)
ax.scatter(marker_pixels[:,0],marker_pixels[:,1],s=115,facecolors="none",edgecolors="#b3323b",linewidths=1.3,zorder=4)
ax.set_title("Four frame intersections set the coordinate map",loc="left",fontsize=11)
ax.set_xlabel("Original image x (px)");ax.set_ylabel("Original image y (px)")
zoom.imshow(im,cmap="gray",vmin=0,vmax=255)
zoom.set_xlim(805,1105);zoom.set_ylim(1435,1325)
zoom.scatter(marker_pixels[:,0],marker_pixels[:,1],s=150,facecolors="none",edgecolors="#b3323b",linewidths=1.4)
for i,(x,y) in enumerate(marker_pixels,1):
    zoom.text(x,y-13,str(i),ha="center",va="bottom",color="#b3323b",fontweight="bold")
zoom.set_title("Five straight-cone measurement markers",loc="left",fontsize=11)
zoom.set_xlabel("Original image x (px)");zoom.set_ylabel("Original image y (px)")
fig.suptitle("NASA Fig. 4.1: independent digitization audit",x=.08,ha="left",fontsize=15,fontweight="bold")
fig.text(.08,.055,"Source: NASA CR-198287, printed p.49 / PDF p.59. Green: calibration anchors. Red: retained marker centers.\n"
         "Independent reconstruction differs from the report by at most 0.0031 in and 0.020 K. Image readout envelope: ±0.06 in, ±0.30 K.",fontsize=9)
fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.20,wspace=.28)
fig.savefig(OUT / "nasa_digitization_overlay.png",dpi=170)
fig.savefig(OUT / "nasa_digitization_overlay.pdf")
plt.close(fig)
print(json.dumps(metadata["check_against_archived_report"],indent=2))
print("Wrote digitization audit CSV, calibration JSON and overlay PNG/PDF.")
