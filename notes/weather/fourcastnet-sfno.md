# FourCastNet (AFNO) and Spherical Fourier Neural Operators (SFNO)

## One-sentence summary

FourCastNet can produce a week-long global forecast on a 0.25° grid in under two seconds, with short-range skill comparable to ECMWF’s Integrated Forecasting System (IFS) for several variables, though it substantially underestimates the heaviest precipitation.

## Problem and motivation

A model can get the large-scale circulation right and still tell us very little about the strongest winds along a stretch of coastline. Earlier data-driven weather models often ran on grids too coarse to resolve much of that structure. Moving to 0.25° brings the number of grid points in a single global field to just over a million. How do we retain the influence of distant weather systems at that resolution without making the calculation prohibitively expensive?

The payoff is particularly appealing for ensemble forecasting. Given a fixed computing budget, how much forecast skill could we gain by running the model a hundred times from slightly different initial conditions?

## Method

FourCastNet borrows the patch-based architecture of a vision transformer. It divides the 720 × 1,440 grid into 8 × 8 patches, giving 16,200 tokens per atmospheric state. The key departure from a conventional transformer is how those tokens exchange information.

In place of self-attention, the Adaptive Fourier Neural Operator (AFNO) takes a two-dimensional Fourier transform across the patch grid. A small neural network with shared weights modifies the Fourier coefficients, and a soft threshold suppresses weak coefficients. An inverse transform then returns the result to physical space. Each Fourier mode spans the domain, so information can travel across the globe in a single layer without computing an attention weight for every pair of patches (Figure 2, Table 3).

The model advances 20 atmospheric fields by six hours and feeds its predictions back in to produce the next forecast. A separate network estimates six-hour precipitation accumulations from the predicted atmospheric state. Those estimates never feed back into the forecast, so an error in diagnosed rainfall cannot propagate directly into the next wind or pressure field.

## Data and training

The authors sampled ERA5 every six hours, using 1979–2015 for training and 2016–2017 for validation. They reserved 2018 onward for testing. The main comparison with IFS uses forecasts from the TIGGE archive initialized at matching times in 2018.

The training sequence is worth remembering. After 80 epochs of learning to predict the next atmospheric state, the model spent another 50 epochs predicting two steps ahead. For the second step, it had to work with its own six-hour forecast. Errors at both six and twelve hours contributed to the loss. This gave the model some exposure to the errors it would encounter during a longer forecast.

Training the precipitation network took a further 25 epochs. The full procedure took about 16 hours on 64 NVIDIA A100 GPUs (§§2.2–2.3).

## Results and evaluation

The authors verified both models against ERA5 using latitude-weighted anomaly correlation (ACC) and root mean square error (RMSE). Over roughly the first 48 hours, FourCastNet sometimes outperformed IFS on one or both measures for wind, temperature and precipitation. The advantage varied with the field and lead time (Figure 6).

The result that gives me pause is the precipitation comparison. Figure 9 asks how well each model reproduces the upper tail of the global distribution. Negative relative quantile error means the forecast underestimates the corresponding ERA5 values.

| Upper-tail relative quantile error | FourCastNet | IFS |
| --- | ---: | ---: |
| Six-hour precipitation | ≈ −35% | ≈ −15% |
| Zonal wind at 10 m | A few percent below ERA5 | A few percent below ERA5 |

The distinction matters. A forecast can place a rainband fairly well and still spread the rainfall over too wide an area. The spatial pattern may look convincing even as the local maxima weaken. The smoother rainfall fields in Figure 3 are consistent with that interpretation.

Averaging 100 perturbed forecasts improved on the unperturbed FourCastNet run. The gain became particularly clear after about 70 hours for 10 m zonal wind and 100 hours for 500 hPa geopotential (Figure 7). Generating the first 24 hours of all 100 forecasts took seven seconds on a single node with four A100 GPUs. That timing applies to the roughly 30 km model. The 18 km figures in Table 2 are estimates.

## Strengths

What I find most persuasive is that the authors put the computational savings to a practical test. Figure 7 shows when the extra ensemble members begin to improve the forecast, and how that timing differs between a near-surface wind component and a large-scale circulation field.

I’d also keep Figure 9 alongside the conventional skill scores. It makes a useful distinction between the spacing of the output grid and the intensity of the features the model actually resolves.

## Limitations / open questions

The main IFS comparison covers a single year, with only 36 initializations for 500 hPa geopotential (Table 4). FourCastNet also starts from ERA5, the same reanalysis used for verification. How much of its early advantage would survive a comparison against independent observations?

The ensemble experiment leaves a separate question open. A more accurate ensemble mean tells us little about whether the ensemble assigns credible probabilities to rare events. I’d like to see how often observed winds exceed a high threshold on occasions when the ensemble gives that outcome a 10% chance.

