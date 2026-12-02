Plot gallery
============

Choose a configuration, open a plot, and add up to four plots from any
configuration to the comparison. Copy images as PNG or download them.

In a 3D analysis, search for **magnitude and phase** to see the accepted
and rejected Gaussian fits and the measured bead response compared with
the model before and after scaling. At :math:`q<0.30`, the T2 Gaussian examples use
comparable measured reflection levels. The accepted and rejected frequencies
are 20.860 and 20.940 GHz with the gate off, and 20.785 and 20.955 GHz with
the gate on.

In Section 8, **Scale factor applied to the boost | Magnitude and phase**
shows the magnitude of the fitted
scale factor and its phase in degrees across the full frequency range.
**Scale factor applied to the boost | Real and imaginary parts** shows the
signed components of the same coefficient on matching vertical scales.

Use **Geometry** to choose ``var`` (fit disks and threads), ``tFix``
(fit disks), ``dFix`` (fit thread endpoints), or ``seq`` (fit thread endpoints
with nominal disks, then fit the disks with those endpoints fixed).

Search for **fitted geometry: predicted reflection change** to compare the
scaled and unscaled maps of :math:`|\Delta\Gamma|`. Each colour bar spans its
four thread planes. The unscaled map uses :math:`c_\nu=1` and its title shows
the fitted multiplier :math:`|c_\nu|` for comparison.

With **Scale** set to **After geometry**, search for **background-subtracted
reflection** to see the same T0–T3 measurements with both model overlays.
The **unscaled model** uses the fitted geometry with :math:`c_\nu=1`.
Both profiles use 20.800 GHz. Among the frequencies accepted with both gate
settings, this bin has the lowest mean unscaled relative residual across
the six original :math:`q<0.30` scale-after fits (``var``, ``tFix``, ``dFix``).
The T3 scale-effect plots use the same frequency.
Search for **residuals before scaling** to see the mismatch across all four
threads and for each thread individually. The dashed line at 100% marks
the residual for a model that predicts zero bead response. Open **Combined
residual at nominal geometry** for the same four-thread comparison with the
disks and thread endpoints at their nominal positions and :math:`c_\nu=1`.
Open **Nominal and fitted geometry** to see both unscaled residual curves on
the same axes across 20–22 GHz.

For either scale policy, open **Nominal geometry before scaling and fitted
geometry after scaling** in Section 8. This plot compares the nominal model
at :math:`c_\nu=1` and the fitted model with its fitted complex :math:`c_\nu`
against the same T0–T3 measurements.

In any current :math:`q<0.30` configuration, search for **nominal geometry RMS**.
Open **comparison across fits** for the nominal and fitted RMS in all sixteen
geometry fits. The dashed line in each row marks its nominal-geometry RMS.
The two columns show measurements without and with time gating.
Rows show whether disks and thread endpoints were fixed or fitted and when the
scale factor entered the fit. Open **disk fits before and after scaling** for
the ``var``, ``tFix`` and ``seq`` rows. In **Scale factor after fit**, each
point uses the complex :math:`c_\nu` fitted at its own geometry. The
**no scaling** section evaluates the same nominal and fitted geometries with
:math:`c_\nu=1`.
Open **residual by frequency** to see the nominal model at each selected
frequency with the scale fixed at one and with the scale fitted.

With **Time gate** set to **On**, search for **total reflection** to see
the delay response, the complex frequency spectrum, and the four thread
profiles of :math:`\Gamma` before and after gating.

.. raw:: html

   <div id="plot-gallery" aria-busy="true">
     <p class="pg-loading" role="status">Loading saved notebook plots…</p>
   </div>
   <noscript>This gallery requires JavaScript. The saved notebook plots remain available in the notebooks.</noscript>

The figures are the rendered outputs already saved in the notebooks. Building
this page reads those images and runs no analysis. Clipboard copying requires
HTTPS or a localhost address, including access through an SSH tunnel.
