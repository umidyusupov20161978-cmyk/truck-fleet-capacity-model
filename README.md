# Truck fleet capacity model

Input tables and program for the paper "Scenario Modelling of Truck Fleet Capacity for Annual Open Pit Mine Planning under Haul Distance Uncertainty".

| File | Content |
|---|---|
| `inputs.json` | Tables 1, 2 and 4 of the paper, norms of the signed plan, delivery schedule for 2024. Averages only, no truck, driver or route identifiers |
| `fleet_model.py` | Capacity model, correction variants, hindcast, simulated year (Algorithm 1), trigger distance, regret |
| `run_all.py` | Prints all results of Sections 2.1, 2.4 and 3 (Tables 3-7) |
| `results.txt` | Output of `run_all.py` |
| `grid_results.csv` | Capacity, chance of meeting the plan and number of trucks on a grid of 0.01 km (Figures 1-2) |

## Run

    pip install -r requirements.txt
    python run_all.py > results.txt

The generator is PCG64 with seed 2026 and 20 000 simulated years per case. The same draws are used at every distance.

## Definitions

- The source converts January-August 2023 to a year of 8784 h (366 days). The same basis is used here.
- The density of rock in place is haulage work / distance / volume, 2.5468 t/m3. It is not rounded in the program.
- Correction variants: 1 none, 2 class III to 2.515 km, 3 all classes minus 0.1775 km, 4 all distances times 0.9226.
- Simulated year: for each month one observed month gives availability and distance ratios, another independent draw gives the hindcast residual. Three factors (speed, cycle time, working time) are drawn once per year. The terminal time is calibrated again after the speed factor.
- Additional class III trucks work from March, 10 of 12 months.
- Trigger distance: the distance at which the chance of meeting the plan is 80%, found by bisection.
- Regret: loss minus the smallest loss at the same distance, on a grid of 0.01 km from 2.1 to 3.0 km, 0 to 40 additional trucks.

The standard deviations of the three yearly factors are assumptions. The volume of 3093 thousand m3 is repeated in January, May and July in the source. The model has not been tested on 2024 data.
