3D analysis
===========

**Measured complex chords + independent beam measurement → geometry fit →
receive-coupled boost → conditional uncertainty.**

For each trial geometry, a scalar wave model supplies the local inward and
outward electric fields at every bead's current :math:`(x,y,z)` position.

Select a saved analysis
-----------------------

The sixteen current notebooks in ``notebooks/3d_analysis/`` use q < 0.30 by
default and cover time gate, scale policy and geometry combinations. Earlier q < 0.20 reports are
in ``historical/``. The configuration is set in the first code cell:

.. code-block:: python

   GEOMETRY_MODE = "var"       # "var", "tFix", "dFix" or "seq"
   SCALE_MODE = "during"       # "during" or "after"
   TIME_GATE = False          # True or False
   QUALITY_THRESHOLD = 0.30    # default

In ``var``, the geometry fit has 17 free parameters: three disk positions,
six disk tilt components and eight thread endpoint heights. In ``tFix``,
all endpoint shifts are fixed exactly to zero, leaving nine free disk
parameters. In ``dFix``, all three disks retain their nominal positions and
rigid tilts, together with their measured surface shapes. Only the eight
thread endpoint positions along :math:`z` vary. In ``seq``, the disk fit starts
from the matching ``dFix`` result and holds its thread endpoints fixed. All four cases use the same
measurement inputs, backgrounds, incident beam and clearance constraints.
For ``dFix`` the unscaled boost spectrum is common to all four fits. Moving
a thread changes where the bead samples the field, which can change the
fitted complex scale and hence the scaled boost.

The command-line option is ``--geometry-mode`` followed by ``var``,
``tFix``, ``dFix`` or ``seq``. Each mode writes to a separate result folder.

Rerun the notebook after changing them. Each combination loads its own
measurement preprocessing, frequency selection, fitted geometry, boost and
field exports. Figures are saved in separate gate/quality subfolders.
An unfinished combination raises an explicit error; another fit is never
substituted. The raw acquisition plots remain raw for every selection, and
the independently measured incident beam is shared.

1. Select the measurement band
------------------------------

Let :math:`\Gamma_{ji}(\nu)` denote the measured complex reflection at point
i on thread j. The geometry fit and final spectra use frequencies in

.. math::

   \mathcal F=\{\nu:20\leq\nu/\mathrm{GHz}\leq22\}.

Without time gating, select this band before further preprocessing. With
optional time gating, retain the full acquired sweep until the gate has
been applied, then select the same analysis band.

2. Subtract the measurement baseline
-------------------------------------

For each thread j and frequency :math:`\nu`, collect the measured complex
reflection samples into :math:`\Gamma_{j\nu}` and sort them by bead position.
Write :math:`\Gamma_{j\nu}^{\mathrm{end}}` for the first five and last five
samples. The design matrix :math:`X_j` contains only the corresponding ten
position rows. Fit a complex affine baseline to these off-beam measurements:

.. math::

   X_j=[\mathbf 1,\mathbf s_j^{\mathrm{end}}]\in\mathbb R^{10\times2},\qquad
   b_{j\nu}=\begin{pmatrix}b_{0,j\nu}\\b_{1,j\nu}\end{pmatrix}.

Minimize the sum of squared complex residuals over these ten samples:

.. math::

   b_{j\nu}=\underset{b\in\mathbb C^2}{\arg\min}\,
      \left\|X_jb-\Gamma_{j\nu}^{\mathrm{end}}\right\|^2
      =X_j^+\Gamma_{j\nu}^{\mathrm{end}}.

Here :math:`s_{ji}` is the bead position relative to the recorded scan
midpoint, :math:`\mathbf s_j` collects these positions, and + denotes
the pseudoinverse. The superscript :math:`\mathrm{end}` means that only the
first and last five entries are included. The two complex coefficients are
an offset and a slope. Evaluate the fitted line at every measured point and
subtract it:

.. math::

   \Gamma_{\mathrm{bg},j\nu}=b_{0,j\nu}\mathbf 1+b_{1,j\nu}\mathbf s_j,\qquad
   \Delta\Gamma_{j\nu}=\Gamma_{j\nu}-\Gamma_{\mathrm{bg},j\nu}.

Keep this baseline fixed during the geometry fit. Its estimate uses only the
endpoint measurements; subtraction retains their residual measurement noise.

2.1. Optional first-return time gate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Apply the same delay window to the measured complex reflection
:math:`\Gamma=S_{22}` at every bead position and thread, before
subtracting the endpoint baseline. The gated reflection is

.. math::

   \Gamma^{\mathrm{gate}}_{ji}(\nu)
      =\mathcal F\!\left[h(\tau)
          \mathcal F^{-1}\{\Gamma_{ji}\}(\tau)\right](\nu).

Here :math:`\tau` is delay relative to the measurement reference. The current
raw sweep covers 12–22 GHz at 5 MHz spacing, giving a delay interval of
200 ns and approximately 0.1 ns sampling. The proposed first-return gate is

.. math::

   h(\tau)=\begin{cases}
      0,&\tau\leq20\,\mathrm{ns},\\
      \frac12\left[1-\cos\frac{\pi(\tau-20\,\mathrm{ns})}{2\,\mathrm{ns}}\right],
          &20\,\mathrm{ns}<\tau<22\,\mathrm{ns},\\
      1,&22\,\mathrm{ns}\leq\tau\leq43\,\mathrm{ns},\\
      \frac12\left[1+\cos\frac{\pi(\tau-43\,\mathrm{ns})}{2\,\mathrm{ns}}\right],
          &43\,\mathrm{ns}<\tau<45\,\mathrm{ns},\\
      0,&\tau\geq45\,\mathrm{ns}.
   \end{cases}

After gating the full sweep, retain 20–22 GHz and fit the endpoint baseline
to :math:`\Gamma^{\mathrm{gate}}` at each retained frequency. The bead response is

.. math::

   \Delta\Gamma^{\mathrm{gate}}_{ji}
      =\Gamma^{\mathrm{gate}}_{ji}-\Gamma^{\mathrm{gate}}_{\mathrm{bg},ji}.

Fitting the same endpoints is linear across bead positions, and the common
gate is linear across frequency. The operations therefore commute on the full
sweep. Repeating frequency selection on :math:`\Gamma^{\mathrm{gate}}`
can change which frequencies enter the geometry fit.
The `total-reflection plots <plot_gallery.html#config=sbp_3d_scale_during_gated_var&search=total+reflection>`_
show the measured delay response, frequency spectrum and thread profiles
before and after gating.

This option defines a first-return de-embedding comparison with the
intrinsic booster model. The model prediction itself is unchanged: the
comparison assumes that the gate retains its complete intrinsic response
while removing external returns. A gate that clips intrinsic resonator
ringdown violates that assumption. Keep an ungated reference and vary the
gate boundaries when assessing geometry and boost.

3. Select geometry-fit frequencies
-----------------------------------

For frequency selection, use the prepared reflection :math:`\Gamma`
(raw unless time gating is enabled), rather than
the baseline-subtracted :math:`\Delta\Gamma`. Fit each thread profile with
the complex Gaussian diagnostic

.. math::

   \Gamma(s,\nu)\approx q_0+q_1s+
       A\exp\{[-2/w^2+i\eta](s-s_c)^2\}.

For each trial centre :math:`s_c`, width :math:`w` and phase curvature
:math:`\eta`, solve the complex offset :math:`q_0`, slope :math:`q_1` and
Gaussian amplitude :math:`A` by least squares. These diagnostic coefficients
are used only to select frequencies; the baseline from Section 2 remains
the one used in the physical geometry fit.

Use bounds :math:`s_c\in[-110,110]\,\mathrm{mm}`,
:math:`w\in[20,220]\,\mathrm{mm}` and
:math:`\eta\in[-800,800]\,\mathrm{m}^{-2}`. Accept a converged profile fit
if the residual RMS divided by :math:`|A|` is below the dataset's cutoff
:math:`q_{\max}` and each parameter
stays at least 0.1 mm from its bounds for the centre and width, or
:math:`0.1\,\mathrm{m}^{-2}` for the phase curvature.

Let :math:`\mathcal F_{\mathrm{fit}}` contain the frequencies accepted on
all three interior threads **T1–T3**. T0 quality does not select frequencies,
but measurements from **all four threads** enter the geometry fit at every
selected frequency. The cutoff is saved with each dataset. With all 330 recorded
samples retained and no time gate, :math:`q_{\max}=0.20` selects 23 frequencies
and :math:`q_{\max}=0.30` selects 44. The current default is :math:`q_{\max}=0.30`;
:math:`q_{\max}=0.20` results remain in the historical folder. The selected count is recomputed for
gated data and shown in each report: 30 frequencies for q < 0.20 and 37 for
q < 0.30 with the stated gate. Convergence and parameter-bound checks
apply for either cutoff.

4. Supply the independent incident beam
---------------------------------------

Fit the independent transmission-beam measurement in the single scan plane
:math:`z_{\mathrm{scan}}=100\,\mathrm{mm}`. At each acquired frequency in
:math:`\mathcal F`, minimize the squared magnitude residuals of a round
Gaussian over the measured transverse grid:

.. math::

   |S_{31}|(x,y;\nu,100\,\mathrm{mm})\approx A(\nu)
       \exp\!\left[-\frac{[x-x_0(\nu)]^2+[y-y_0(\nu)]^2}{w(\nu)^2}\right].

Here :math:`A` is the peak magnitude, :math:`w` the :math:`1/e`
field-amplitude radius and :math:`(x_0,y_0)` the fitted centre. Interpolate
these fitted parameters linearly from the acquired 10 MHz frequency grid
to the analysis frequencies. No other scan planes enter the incident beam.

The scan origin is not registered to the booster. Recentre this Gaussian on
the common disk axis, :math:`(x_0,y_0)\to(0,0)`, and prescribe it at the
outer reference face without axial transport:

.. math::

   g(x,y;\nu)=A(\nu)\exp\!\left[-\frac{x^2+y^2}{w(\nu)^2}\right],\qquad
   N^2=\iint_{\mathbb R^2}g^2\,\mathrm dx\,\mathrm dy
      =\frac{\pi A^2 w^2}{2}.

Normalize the whole-plane incident power to :math:`P_{\mathrm{in}}=1\,\mathrm W`:

.. math::

   E_{\mathrm{in}}(x,y;\nu)=\sqrt{2Z_0P_{\mathrm{in}}}\,\frac{g(x,y;\nu)}{N}
      =\sqrt{\frac{4Z_0P_{\mathrm{in}}}{\pi w(\nu)^2}}\,
        \exp\!\left[-\frac{x^2+y^2}{w(\nu)^2}\right].

Here :math:`Z_0=\sqrt{\mu_0/\epsilon_0}\simeq376.7303\,\Omega` is the
vacuum wave impedance. The fitted amplitude cancels in this normalization;
the 150 mm disk aperture does not renormalize the power. Assume flat phase
and hold the beam width and alignment fixed during the geometry fit.

5. Include measured disk shapes and parameterize the geometry
-------------------------------------------------------------

Use transverse coordinates :math:`x,y` and axial coordinate :math:`z`, with
:math:`z=0` at the mirror and positive toward the antenna. Index :math:`d`
labels the three disks, :math:`j` the four threads and :math:`i` a scan point.

.. math::

   z_{d,\mathrm{near}}(x,y)
      =z_{d0}+\Delta z_d+s_{dx}x+s_{dy}y+h_{d,\mathrm{near}}(x,y),

.. math::

   z_{d,\mathrm{far}}(x,y)
      =z_{d0}+\Delta z_d+1\,\mathrm{mm}
       +s_{dx}x+s_{dy}y+h_{d,\mathrm{far}}(x,y).

Here :math:`z_{d0}` is the nominal near-face reference-plane position,
:math:`\Delta z_d` its fitted axial shift, and :math:`s_{dx},s_{dy}` the
dimensionless rigid slopes along x and y (approximately the tilt angles in
radians). Near/far denote the faces closer to/farther from the mirror.

The fixed height functions :math:`h_{d,\mathrm{near}},h_{d,\mathrm{far}}`
are bilinear interpolations of the measured surfaces in the same x/y frame.
For D1–D3 counted from the mirror, use measured disks 2, 3, 1 respectively.
Face A faces the mirror and face B the antenna; with measured heights
:math:`A_d,B_d`, the signed departures are
:math:`h_{d,\mathrm{near}}=-A_d` and :math:`h_{d,\mathrm{far}}=B_d`.
The measurements have 2.5 mm spacing; their heights are converted from
millimetres to metres. Their offsets and shapes are retained. Thus the local
thickness is :math:`1\,\mathrm{mm}+A_d(x,y)+B_d(x,y)`.
Measured shapes stay fixed during the fit. Together with the rigid slopes,
they determine each region’s transverse thickness variation.

.. math::

   v_i=\frac{s_i-s_{\min}}{s_{\max}-s_{\min}},\qquad
   z_{ji}=(1-v_i)(z_{j0}+\Delta z_{jA})+
                    v_i(z_{j0}+\Delta z_{jB}).

The signed distance :math:`s_i` runs along each thread's scan, with retained
limits :math:`s_{\min},s_{\max}`; :math:`v_i` is its fractional position
from endpoint A (0) to B (1). The nominal thread height is :math:`z_{j0}`,
and :math:`\Delta z_{jA},\Delta z_{jB}` are its independently fitted endpoint
shifts, giving the bead's axial position :math:`z_{ji}`.

Recorded x/y stay fixed. A/B are the retained scan endpoints, not mechanical
supports; paths are straight, without sag. In ``var`` there are **17** shared
parameters: three disk shifts, six disk slopes and eight endpoint shifts.
In ``tFix``, both endpoint shifts are exactly zero for every thread, leaving
**9** fitted disk parameters. In ``dFix``, the **8** endpoint shifts vary
with the disk positions and tilts fixed. In ``seq``, first fit those eight
endpoint shifts with nominal disks. Hold their fitted values fixed while
fitting the three disk positions and six tilts.

**Region propagation and interface matching.** Label the mirror, six disk
faces and the horizontal incident-field reference plane in increasing
:math:`z` order. Let :math:`H_b(x,y)` be each boundary's departure from its
central reference plane, including the rigid slope and measured shape;
:math:`H_0=H_7=0`. Region :math:`r` has central thickness :math:`d_r`,
refractive index :math:`n_r=\sqrt{\epsilon_r}` and variation
:math:`\Delta H_r=H_r-H_{r-1}`. Its endpoint phase is

.. math::

   D_r(x,y)=\exp[-i k_r\Delta H_r(x,y)],\qquad k_r=2\pi\nu n_r/c.

For an air gap, first propagate the aperture-limited field, then apply this
single phase screen, and finally project onto the retained modes:

.. math::

   (P_r)_{mn}=\left\langle u_m,\,
       D_r\,\mathcal F^{-1}\!\left[
           e^{-i\sqrt{k_r^2-k_x^2-k_y^2}\,d_r}
           \mathcal F(A_Ru_n)\right]\right\rangle .

Here :math:`u_m` are the circular transverse modes, :math:`A_R` is one
inside the disk radius and zero outside, and :math:`\mathcal F` is the
transverse Fourier transform. The inner product is the conjugated mode overlap,
:math:`\langle u_m,f\rangle=\sum_{x,y}u_m^*(x,y)f(x,y)`, with modes normalized
over these transverse samples. The square-root branch
makes evanescent waves decay. In a dielectric, apply the axial modal phase
on the left of the phase-screen overlap:

.. math::

   (P_r)_{mn}=e^{-i\sqrt{k_r^2-k_{t,m}^2}\,d_r}
                   \langle u_m,D_ru_n\rangle .

Here :math:`k_{t,m}` is mode :math:`m`’s transverse wave number.
At the interface preceding region :math:`r`, use

.. math::

   G_r=\frac{1}{2n_{r-1}}
       \begin{pmatrix}
          (n_{r-1}+n_r)I &(n_{r-1}-n_r)I\\
          (n_{r-1}-n_r)I &(n_{r-1}+n_r)I
       \end{pmatrix},\qquad
   T_r=G_r\begin{pmatrix}P_r&0\\0&P_r^{-1}\end{pmatrix}.

The axion source is the uniform transverse source multiplied by
:math:`(\epsilon_{r-1}^{-1}-\epsilon_r^{-1})/2`; no separate displaced-face
source phase is added. This is the single-endpoint phase-screen
approximation, rather than independent phase operators on both ends.
For a bead at its fitted :math:`z_{ji}`, apply the same partial-gap operators
to its horizontal observation plane. The upper partial gap has height
difference :math:`H_{\mathrm{right}}`, the lower one
:math:`-H_{\mathrm{left}}`. Each bead thus has its own propagation distances
along :math:`z`; it need not lie in a common transverse plane.

6. Predict the bead response at every measured point
----------------------------------------------------

The bead-response formula is Eq. (5.6) of
`Egge et al., JCAP 04 (2024) 005 <https://arxiv.org/pdf/2311.13359#page=12>`_.
In the paper's notation, the full equation is

.. math::

   \frac{4P_{\mathrm{in}}\Delta\Gamma}{i\omega\alpha_0}
      =\delta_e^+\left(E_+^2e^{-2ikz}+E_-^2e^{+2ikz}\right)
       +2\delta_c^+E_+E_-.

Use :math:`E_{\mathrm{out}}` and :math:`E_{\mathrm{in}}` for the local
outgoing and incoming fields supplied by the 3D model, including propagation
phases. In the paper's Mie-factor phasor convention the replacements are

.. math::

   E_+e^{-ikz}\longrightarrow E_{\mathrm{out}}^*,\qquad
   E_-e^{+ikz}\longrightarrow E_{\mathrm{in}}^*.

Write :math:`\delta_e,\delta_c` for :math:`\delta_e^+,\delta_c^+` from the
paper's Appendix B. Substituting the fields and converting to the recorded
reflection phasor convention gives the direct SI expression

.. math::

   \boxed{\Delta\Gamma^{\mathrm{sim}}
      =-\frac{i\epsilon_0\omega\alpha_0}{4P_{\mathrm{in}}}
       \left[\delta_e^*\left(E_{\mathrm{out}}^2+E_{\mathrm{in}}^2\right)
           +2\delta_c^*E_{\mathrm{out}}E_{\mathrm{in}}\right]},
   \qquad
   \alpha_0=4\pi r_b^3\frac{\epsilon_b-1}{\epsilon_b+2}.

Here :math:`\omega=2\pi\nu`, :math:`r_b=1.465\,\mathrm{mm}`,
:math:`\epsilon_b=9.23` and :math:`P_{\mathrm{in}}=1\,\mathrm W`.
The minus sign and conjugated bead factors account for the field, Mie and
recorded-reflection phasor conventions. The factor :math:`\epsilon_0` is
explicit because this definition of :math:`\alpha_0` has units of volume
and the electric fields are in V/m. These fixed conventions do not change
the quadratic dependence on :math:`E_{\mathrm{in}}` and
:math:`E_{\mathrm{out}}`.

Section 7 writes :math:`t=\Delta\Gamma^{\mathrm{sim}}`, fits the common
complex scale and adds the fixed baseline from Section 2 to compare with
measured reflection.

Evaluate this response at every retained bead position, including
:math:`x_{ji}^2+y_{ji}^2>R^2`. The field at the bead is the propagated
transverse field before its projection onto destination modes. In an
interior air gap, define

.. math::

   \mathcal U(d,h)f=e^{-ikh(x,y)}\,
       \mathcal F^{-1}\!\left[e^{-i\sqrt{k^2-k_x^2-k_y^2}\,d}
                                  \mathcal F(A_R f)\right].

Apply :math:`\mathcal U` to the incoming and outgoing boundary fields,
using each bead's differences in :math:`z` from the two reference planes
and the surface departures from Section 5. Evaluate the Fourier propagation
at these distances for every trial geometry, without interpolation between
reference :math:`z` positions. Sample the resulting fields at
:math:`(x_{ji},y_{ji})` directly, without projecting them back onto
aperture-limited modes. For T0, continue
the prescribed incident beam and reflected field directly to each bead's
current :math:`z` by the angular spectrum method. The same finite-bead formula
applies to all four threads.

The finite disk radius remains in source generation and stack propagation.
Diffraction can produce fields outside that radius; it does not impose a
zero bead response there. All retained measured points enter the objective,
and only the ten designated endpoint samples enter the fixed baseline
estimate.

Horizontal electric-field and predicted-reflection maps cover the sampled
transverse region in air, including outside the disk edge. Actual disk
material is excluded. The finite bead must also clear the physical disks
and mirror; this clearance restriction does not apply to the electric field
without the bead. Evaluating the bead-response formula where the bead
would touch material is only a formal continuation. Transverse integrals
over radius :math:`R` retain that integration domain without restricting
where the field or bead response is evaluated.

7. Choose how the common scale enters the geometry fit
-------------------------------------------------------

Use the baseline-subtracted measurements :math:`\Delta\Gamma_{j\nu}` from
Section 2 and simulated bead responses :math:`t_{j\nu}(g)` from Section 6.
Here :math:`g` contains the free geometry parameters in the current fit.
Each complex vector has
one entry per measured point on thread :math:`j`. All sums over :math:`j`
include **T0–T3**.

Both options define the same nominal geometry as the search reference, use
the same selected frequencies and impose the same bounds and clearance constraints.
The loss is nonconvex. In addition to fitting from nominal geometry, sample
permitted gap changes, disk tilts and thread endpoints. At fixed disks, a
thread's simulated trace depends only on its two endpoints, so traces from
different threads can be combined. Score these combinations with the chosen
loss, including its shared scale only for scale during. Refine candidates
from distinct gap configurations and from the boundary of the permitted
region. For fixed disks, refine the best combination from a grid of endpoint
pairs. Let :math:`g^{(k)}` be the lowest-loss feasible geometry evaluated in
each converged local search. Select

.. math::

   \widehat g=g^{(k_*)},\qquad k_*=\underset{k}{\operatorname{argmin}}\,
       \mathcal L(g^{(k)}).

Use the objective of the chosen scale policy for both candidate ranking and
final selection. The boost is calculated after this selection.

For ``seq``, write :math:`d` for the nine disk coordinates and :math:`h`
for the eight thread endpoint shifts. With nominal disk coordinates
:math:`d_0`, the two fits are

.. math::

   \widehat h = \underset{h}{\operatorname{argmin}}\,\mathcal L(d_0,h),
   \qquad
   \widehat d = \underset{d}{\operatorname{argmin}}\,\mathcal L(d,\widehat h).

Both stages use the same gate, selected frequencies and scale policy. The
reported geometry is :math:`(\widehat d,\widehat h)`.

**Scale after geometry.** Hold :math:`c_\nu=1` throughout geometry fitting.
Minimize the normalized residual:

.. math::

   r_{\nu,g}^2=\frac{\sum_j\|t_{j\nu}(g)-\Delta\Gamma_{j\nu}\|^2}
                        {\sum_j\|\Delta\Gamma_{j\nu}\|^2},\qquad
   \widehat g=\underset{g}{\operatorname{argmin}}\,
   \mathcal L(g),\qquad
   \mathcal L(g)=\frac1{|\mathcal F_{\mathrm{fit}}|}
                  \sum_{\nu\in\mathcal F_{\mathrm{fit}}}r_{\nu,g}^2.

Frequencies have equal normalized weight; samples within a frequency have
equal absolute weight. In this option no amplitude or phase scale is fitted
during geometry optimization.

Minimize :math:`\mathcal L` subject to the following bounds and clearance
constraints. Reference-plane gap changes are bounded by ±2 mm, rigid slope
components by ±5 mrad and endpoint shifts by ±2 mm. Continuous-path
constraints require one bead radius of clearance from the measured curved
faces and the mirror. A bilinear face restricted to a straight chord is
quadratic within each measurement cell. Bounds on its three quadratic
Bernstein coefficients and on the surface gradient guarantee clearance
throughout that cell, including between scan points. Apply these conservative
constraints to the chord clipped to radius :math:`R+r_b`, where
:math:`R=150\,\mathrm{mm}` is the disk radius and
:math:`r_b=1.465\,\mathrm{mm}` the bead radius. The finite rim is conservatively
extended for this check.

At any fixed geometry, the least-squares common scale minimizes

.. math::

   S_\nu(c_\nu;g)=\sum_j\|\Delta\Gamma_{j\nu}-c_\nu t_{j\nu}(g)\|^2.

At the least-squares minimum the residual is orthogonal to the template.
The resulting normal equation gives

.. math::

   \sum_j t_{j\nu}^{\dagger}
      (\Delta\Gamma_{j\nu}-c_\nu t_{j\nu})=0,\qquad
   c_\nu=\frac{\sum_j t_{j\nu}^{\dagger}\Delta\Gamma_{j\nu}}
                  {\sum_j\|t_{j\nu}\|^2}.

Here :math:`\dagger` is the conjugate transpose. Write the solution as
:math:`\widehat c_\nu(g)`.

**Scale during geometry.** At every trial geometry use this analytic solution
and minimize

.. math::

   \mathcal L_{\mathrm{profiled}}(g)=
   \frac1{|\mathcal F_{\mathrm{fit}}|}\sum_{\nu\in\mathcal F_{\mathrm{fit}}}
   \frac{\sum_j\|\widehat c_\nu(g)t_{j\nu}(g)-\Delta\Gamma_{j\nu}\|^2}
        {\sum_j\|\Delta\Gamma_{j\nu}\|^2}.

The two objectives generally select different geometries. Orthogonality of
the least-squares residual gives the exact identity

.. math::

   r_{\nu,g}^2=r_{\nu,\mathrm{profiled}}^2+
   |1-\widehat c_\nu(g)|^2
   \frac{\sum_j\|t_{j\nu}(g)\|^2}{\sum_j\|\Delta\Gamma_{j\nu}\|^2}.

Holding the scale at one therefore adds an amplitude-and-phase constraint.
This constraint requires a trustworthy absolute model/data reference.
Profiling the scale removes that constraint, while retaining spatial shapes
and relative amplitudes between threads; geometry changes equivalent to a
common complex multiplier become less identifiable.

For either option, after fixing its final geometry :math:`\widehat g`, evaluate
:math:`c_\nu=\widehat c_\nu(\widehat g)` at every frequency, including those
outside the geometry-fit selection. At identical geometry and inputs the two
options give identical scales and boosts. Only the after-geometry option
prevents this scale from influencing geometry selection.

The final prediction and its diagnostic residual are

.. math::

   \widehat\Gamma_{j\nu}=\Gamma_{\mathrm{bg},j\nu}+c_\nu t_{j\nu},\qquad
   r_\nu=\sqrt{\frac{\sum_j\|c_\nu t_{j\nu}-\Delta\Gamma_{j\nu}\|^2}
                         {\sum_j\|\Delta\Gamma_{j\nu}\|^2}}
         =\sqrt{\frac{\sum_j\|\widehat\Gamma_{j\nu}-\Gamma_{j\nu}\|^2}
                         {\sum_j\|\Gamma_{j\nu}-\Gamma_{\mathrm{bg},j\nu}\|^2}}.

Setting :math:`c_\nu=1` in this expression gives the residual before scaling.
A model that predicts zero bead response has a relative residual of 100%.
Values above 100% mean that the model has a larger complex error than predicting zero.

8. Calculate boost and diagnostic fields
----------------------------------------

The 3D booster model computes the receive-coupled geometry response
:math:`\beta^2_{\mathrm{recv},g}` for the fixed 1-W beam. Under the common
field-rescaling assumption stated in Section 9, the fitted response scale
gives

.. math::

   \boxed{\beta^2(\nu)=|c_{\nu}|\,\beta^2_{\mathrm{recv},g}(\nu)},\qquad
   |E|=\sqrt{|c_{\nu}|}\,|E_{\mathrm{in}}+E_{\mathrm{out}}|.

The corresponding finite-bead effective-field magnitude follows directly
from the scaled simulated response:

.. math::

   \sqrt{\frac{4P_{\mathrm{in}}}{\epsilon_0\omega|\alpha_0|}
               \left|c_\nu\Delta\Gamma^{\mathrm{sim}}\right|}.


9. Derive the boost scaling from the response scale
---------------------------------------------------

Use the same incoming and outgoing fields as in Section 6. Fix frequency,
geometry, bead properties and input-power reference. The subscript
:math:`g` denotes the unscaled geometry prediction.

**Step 1: start with the fitted response correction.**

.. math::

   \Delta\Gamma^{\mathrm{sim}}_{\mathrm{scaled}}
      =c_\nu\Delta\Gamma^{\mathrm{sim}}_g.

**Step 2: assume a common correction to the incoming and outgoing fields.**
Choose the same complex square root throughout the conversion volume:

.. math::

   E_{\mathrm{out,scaled}}=\sqrt{c_\nu}\,E_{\mathrm{out},g},\qquad
   E_{\mathrm{in,scaled}}=\sqrt{c_\nu}\,E_{\mathrm{in},g}.

This is the additional reconstruction assumption; the response fit alone
does not uniquely determine these fields.

**Step 3: substitute directly into the bead-response formula.** Its three
field products become

.. math::

   \begin{aligned}
   E_{\mathrm{out,scaled}}^2&=c_\nu E_{\mathrm{out},g}^2,\\
   E_{\mathrm{in,scaled}}^2&=c_\nu E_{\mathrm{in},g}^2,\\
   E_{\mathrm{out,scaled}}E_{\mathrm{in,scaled}}
      &=c_\nu E_{\mathrm{out},g}E_{\mathrm{in},g}.
   \end{aligned}

Every term therefore has the same factor :math:`c_\nu`. The bead factors
and the complete prefactor stay fixed, so this reproduces Step 1:

.. math::

   \Delta\Gamma^{\mathrm{sim}}_{\mathrm{scaled}}
      =c_\nu\Delta\Gamma^{\mathrm{sim}}_g.

**Step 4: carry the factor into the total field and reciprocity integral.**
The total receive field is the sum of the incoming and outgoing fields:

.. math::

   E_{\mathrm{in,scaled}}+E_{\mathrm{out,scaled}}
      =\sqrt{c_\nu}\left(E_{\mathrm{in},g}+E_{\mathrm{out},g}\right).

Let :math:`J_a` be the axion-current component along the modelled
polarization. With that source fixed, the coherent field integral obeys

.. math::

   \int_V\left(E_{\mathrm{in,scaled}}+E_{\mathrm{out,scaled}}\right)
             J_a\,\mathrm dV
      =\sqrt{c_\nu}\int_V\left(E_{\mathrm{in},g}+E_{\mathrm{out},g}\right)
             J_a\,\mathrm dV.

**Step 5: take the squared magnitude to obtain power boost.** With the
input-power reference :math:`P_{\mathrm{in}}` and ideal-mirror reference
power :math:`P_0` fixed, reciprocity gives

.. math::

   \begin{aligned}
   \beta^2_{\mathrm{scaled}}
      &=\frac{1}{16P_{\mathrm{in}}P_0}
        \left|\int_V\left(E_{\mathrm{in,scaled}}+E_{\mathrm{out,scaled}}\right)
                      J_a\,\mathrm dV\right|^2\\
      &=\frac{1}{16P_{\mathrm{in}}P_0}
        \left|\sqrt{c_\nu}\int_V\left(E_{\mathrm{in},g}+E_{\mathrm{out},g}\right)
                      J_a\,\mathrm dV\right|^2\\
      &=|\sqrt{c_\nu}|^2\beta^2_g
       =\boxed{|c_\nu|\,\beta^2_g}.
   \end{aligned}

Thus field magnitudes acquire :math:`\sqrt{|c_\nu|}` and power boost acquires
:math:`|c_\nu|`. Either sign of the complex square root gives the same power.
The input-power reference remains fixed; this corrects the field per unit
excitation rather than increasing the source power.

**Scope of the result.** Step 2 supplies the common-field assumption;
Steps 3–5 then follow. The measured response does not uniquely determine
both directional fields or the field away from the threads. The boost
scaling is exact for the chosen field correction; its physical validity
requires that correction to describe the field throughout the conversion
volume.

10. Form conditional uncertainty bands
--------------------------------------

Hold geometry, measured surface shapes, beam, materials and calibration fixed.
Demean the complex residuals per thread/frequency and resample circular blocks
of eight adjacent chord samples. Use the same sampled indices across
frequencies. For each of 1,000 draws, re-estimate the background using only the
same first/last-five reference points, then update the common response scale.

Equivalently, for resampled residual :math:`e_j^{(b)}`, remove the baseline
perturbation inferred exclusively from its ten endpoint entries
:math:`e_j^{(b),\mathrm{end}}`, using the same :math:`X_j` as in Section 2:

.. math::

   \begin{pmatrix}\delta b_{0,j}^{(b)}\\\delta b_{1,j}^{(b)}\end{pmatrix}
      =X_j^+e_j^{(b),\mathrm{end}},\qquad
   \delta d_j^{(b)}=e_j^{(b)}
      -\delta b_{0,j}^{(b)}\mathbf 1-\delta b_{1,j}^{(b)}\mathbf s_j.

.. math::

   c_\nu^{(b)}=c_\nu+
      \frac{\sum_j t_{j\nu}^{\dagger}\delta d_{j\nu}^{(b)}}
           {\sum_j\|t_{j\nu}\|^2},\qquad
   \beta^{2(b)}_\nu=|c_\nu^{(b)}|\,\beta^2_{\mathrm{recv},g,\nu}.

Take pointwise quantiles of :math:`\beta^{2(b)}_\nu`; the reported interval is
16–84%. These conditional intervals include residual-induced variation of the
endpoint background and response scale. They exclude uncertainty in geometry,
measured surface shapes, beam, materials, absolute calibration and model assumptions.
