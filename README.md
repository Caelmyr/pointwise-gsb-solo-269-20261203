# EmissionAtlas

EmissionAtlas measures inert fluorescent samples from recorded camera originals. It retains the unsigned 16-bit detector pixels, independent camera support images, camera ticks, pump readings, and original file digests. Each analysis derives a measured wavelength mask and links the result to the exact archived acquisitions.

## Start

```bash
./start.sh
curl --fail http://127.0.0.1:20672/health
```

Open `http://127.0.0.1:20672` and choose **Open training acquisition**. The sample is a program-generated set of paper fluorescence, standards and optical cassettes. It supplies camera originals and reference settings for every operation.

The offline build uses the pinned Python 3.11 image and bundled dependency wheels. The named data volume is `emissionatlas-272-measurements`. Set `EMISSION_HOST_PORT` and `EMISSION_VOLUME` before launch for a second isolated instance.

```bash
EMISSION_HOST_PORT=21672 EMISSION_VOLUME=emissionatlas-check ./start.sh
```

## Work with original detector data

Choose **Add acquisition** to import a native acquisition ZIP or assemble one from separate camera and support files. Provide an unmodified 16-bit gray PNG or unsigned 16-bit grayscale TIFF per camera entry. A separate support PNG uses values of 0 for unobserved sites and 255 for observed ones. A manifest without a separate mask declares full observed support.

A ZIP contains `manifest.json` at its root and the declared relative file members. The original archive and each original image are available for download. The manifest uses `emission-atlas-native/1` and includes detector dimensions as `[width,height]`, the optionally recorded per-column `spectral_axis_nm`, and an optional native signal window `[left,top,right,bottom]` with exclusive right and bottom. Name physical exposures with separate IDs and device ticks. The entries include `id`, `path`, optional `support`, `role`, `recorded_exposure` in seconds, `independent_pump_monitor`, `sampled_camera_tick`, `stage`, `optical_path`, `filter_id`, and the actual `excitation_nm` when applicable. A calibration may carry a certified `calibration_flat_known` reference level or receive explicit certified levels in the detector recipe.

The program accepts the capped dark, illuminated flat, line calibration, sample, independent held, empty holder, physical transmission, pure emission, higher-order and irradiance original roles. Select the recorded physical references from the acquisition. The selector lists camera originals by measured setup and source role.

| Operation | User action and observable output |
| --- | --- |
| Original detector | Inspect an original and click a detector pixel to read its exact camera value and separate observed support. |
| Dark and flat | Select physical calibration originals. Inspect usable sensor area, gain and saturation. An independent radiometry check accepts separate capped and known-light recordings. |
| Wavelength marks | Mark actual lamp peaks with certified wavelengths and independent held peaks. Inspect fitted support, held residual and the slit registration over native rows. |
| Emission spectrum | Select original exposures, the measured row window and physical band. Read native radiance, band integrals, supported wavelength intervals and measured peak widths. |
| Excitation–emission map | Select several physically recorded excitation settings, including independent repeats when available. Inspect matrix cells, a band excitation curve and the native originals behind a cell. |
| Pump and holder blank | Select the live specimen and independently obtained empty holder. Inspect the remaining measured emission and the quarantined elastic footprint. |
| Diffraction orders | Supply independent calibrated first-order and higher-order standards for each cassette. Inspect bounded component estimates, physical rank and held cassette or native trace residuals. |
| Slit readout sheet | Fix one signed sampling-weight sheet over both cassettes' lamp-defined native cells so plane A unit emission reads one and the other three bases read zero. Inspect the plane A readout, B and higher-order components, the two-sigma half width, the cells that make a masked sheet undeliverable, and the independent three-head pump absorption return. |
| Optical path transmission | Use separate occupied and empty paths or documented fit and held path observations. Inspect native transmissivity, inner-filter correction and the measured independent path disagreement. |
| Independent source signatures | Assign separately captured pure excitation–emission maps. Compare measured mixture, closure and held departures from the source interpretation. |
| Repeat verification | Compare independent originals by measured common wavelength intervals. The receipt records accepted, rejected or held bands and links the actual camera inputs. |

Use **Measure** to compute, **Remember controls** to keep an editable selection, and **Save measurement** to preserve the exact recipe and result. An evidence ZIP includes the immutable measurement, numeric arrays, CSV where applicable, and exact original acquisition ZIPs. **Verify evidence** reproduces the archived calculation and confirms numeric and source digests. An operator may reopen a separately imported camera acquisition for independent repeat verification.

## Measurement limits

- The original ZIP limit is 72 MB, the expanded source limit is 96 MB, and one file is limited to 8 MB. A batch accepts up to 96 frames, 340,000 sites per frame and 7,000,000 total sensor sites.
- Original saturation and insufficient support prevent quantitative use. Results distinguish supported measured intervals, physical wavelength fit bounds and unavailable data. Native charts use contrast scaling for display.
- The product models independently measured dark and flat response, a polynomial physical wavelength axis, measured wavelength-bin integrals, passive transmission and selected static linear optical mixtures. Qualification depends on the actual original standards, geometry, fitting freedom and held evidence. A model can remain ambiguous when different physical sources contribute to the same camera sites.
- Excitation and emission use relative calibrated radiance unless the recording provides an absolute certificate. Local optical calculations rely on independent captured references and do not imply real-world performance for the synthetic training inputs.
- Compose serves a local, single-workstation work area on loopback. Saved results are immutable, and workspace updates use revision checks to detect simultaneous edits.
