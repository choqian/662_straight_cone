# NASA Fig. 4.1 coordinate calibration

Run `python digitize_nasa.py` from the repository root to regenerate the audit CSV,
calibration JSON and annotated figure. The script reads the supplied original
image and the five marker centers in `../nasa_digitization.csv`.

The image is the unscaled 2560 × 3300 raster embedded on PDF page 59 (printed
page 49) of NASA CR-198287. It contains Figures 4.1 and 4.2; only the upper
temperature plot is used. Frame-line centers are fitted in the recorded pixel
windows. The four intersections are assigned the labeled limits of 0 and 20 in,
and 700 and 820 °R. A two-dimensional affine map removes the small scan tilt;
temperature is then converted using K = (5/9) °R.

This is an independent reconstruction of the archived digitization. The archived
experimental values are compared only after the axes have been fitted, and do
not determine the calibration. All five reconstructed temperatures agree within
0.020 K and all positions within 0.0031 in, so the archived data retain their original
values. The image-reading envelope is approximately ±0.06 in and ±0.30 K,
based on a combined three-pixel coordinate-placement bound. This envelope is
separate from the experiment's across-run scatter or instrument uncertainty.

`nasa_digitization_calibration.json` records source information, image hash,
frame-fit windows and residuals, corner coordinates, the affine matrix and
reading bounds. `nasa_digitization_audit.csv` gives both readings and their
differences. `nasa_digitization_overlay.pdf` and `.png` display the axis anchors
and the five selected circles.

Source: A. E. Blanchard and G. V. Selby (1996), NASA CR-198287, Fig. 4.1.
https://ntrs.nasa.gov/citations/19960015932
