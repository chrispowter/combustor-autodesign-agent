# How larger primary holes change the air split in an annular combustor

[简体中文](README.md) · **English** · [Project overview](../../README.en.md) · [Results as JSON](results.json)

This case asks how air redistributes among four flow paths when the primary holes in the inner and outer liners are enlarged by 5% in diameter. The agent used the revised design parameters to generate new CAD, a mesh and measurement surfaces. Two independent cold-flow CFD runs provide the baseline and modified results at the same inlet condition.

## Geometry and operating point

The model covers a 15° periodic sector of an annular combustor. It includes inner and outer air supply passages, a two-stage swirler, primary and dilution holes, and angled cooling holes. The rendering shows the fluid-contact walls of the modified geometry, with the periodic faces open to expose the passages.

![Fluid-contact walls of the modified 15-degree sector, showing the inner and outer walls and the swirler passages](geometry.png)

Both runs used steady, incompressible, isothermal laminar flow. The inlet velocity was 0.001 m/s, the kinematic viscosity was 1.5 × 10⁻⁵ m²/s and the density was 1.2 kg/m³. The flow paths and pressure differences determined the split among the four groups. OpenFOAM’s `simpleFoam` solver ran on four MPI ranks.

## From hole diameter to passage flow balance

| Stage | What the agent ran and checked |
| --- | --- |
| **A1–A2 · Isolate the design change** | One parameter sets the primary-hole diameter on both liners. It increased from 10.175 mm to 10.68375 mm. The other 38 design outputs, the operating condition and the acceptance criteria stayed fixed. |
| **A3–A4 · Rebuild the geometry and mesh** | The baseline mesh contained 3,829,724 cells and the modified mesh contained 3,866,744. Both passed the native mesh checks, periodic arbitrary mesh interface (AMI) coverage checks and passage geometry checks. |
| **A5 · Solve and save the flow field** | Residuals, flux conservation and stability of the monitored quantities over the evaluation window met the combined stopping criteria on three consecutive checks. Both runs stopped and saved their fields at SIMPLE outer iteration 2,670. |
| **A6 · Check all four flow paths** | The post-processor used conservative face fluxes from the saved fields. All 18 passages in each geometry passed the flow-balance checks, both for the whole passage and for its supply-side and combustor-side halves. |

The maximum mesh non-orthogonality was 75.42° for the baseline and 73.66° for the modified geometry. Both exceeded the 65° target. The recorded approval for this cold-flow trial retained that warning.

![Locations of the swirler, primary, dilution and cooling openings in the modified CAD model](passage-layout.png)

## Baseline and modified results

Each flow share is the mean signed net flow through a group divided by the mean inlet flow over the same final 30 iterations. The swirler group includes both swirler stages. The outlet speed coefficient of variation (CoV) uses area weights and the magnitude of the outlet velocity.

| Metric | Baseline | Primary-hole diameter +5% | Change |
| --- | ---: | ---: | ---: |
| Swirler share of inlet flow | 9.04036% | 8.63790% | −0.40245 percentage points |
| Primary share of inlet flow | 44.46798% | 47.82314% | +3.35516 percentage points |
| Dilution share of inlet flow | 46.44198% | 43.49223% | −2.94975 percentage points |
| Cooling share of inlet flow | 0.04968% | 0.04672% | −0.00296 percentage points |
| Inlet minus outlet area-averaged static pressure | 0.001071580 Pa | 0.001023417 Pa | −4.49% |
| Outlet speed CoV | 0.554714 | 0.538990 | −2.83% |

![Baseline and modified results for the four flow shares, static pressure difference and outlet speed CoV](comparison.png)

The Harness rechecked both solver histories against the original convergence criteria and checked the flow split against the passage balances from the saved fields. The values matched the archived results. They describe the response at this low-speed, isothermal operating point using one mesh per geometry.

[View the solver monitoring plots for the modified geometry](convergence.png)
